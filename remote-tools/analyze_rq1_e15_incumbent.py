#!/usr/bin/env python3
"""Reproduce E15 endpoint and document checks and generate the report."""
import argparse
from pathlib import Path
from statistics import mean, median
from analyze_rq1_e14_gradient_audit import code_changes, digest, read, validate_samples

LABELS = {"static": "Warm Static", "dynamic": "Warm Dynamic", "reference": "Strong Dynamic",
          "budget512": "B512", "budget1024": "B1024", "budget2048": "B2048",
          "incumbent": "共同 SDC 起点", "cold_dynamic": "Cold Dynamic",
          "free_sdc": "Free SDC", "removal_sdc": "Removal SDC", "e11_full_pool": "E11 全池 Oracle"}
ARMS = ("static", "dynamic", "reference")
CAPS = ("budget512", "budget1024", "budget2048")


def check(paths, run, cohort):
    f = paths / "frozen_decisions.json"
    d, a = read(f), read(paths / "analysis.json")
    if (a["status"] != "complete" or a["decisions_sha256"] != digest(f)
            or d["script_sha256"] != digest(run / "cegsp_rq1_e15_incumbent.py")
            or d["plan_sha256"] != digest(run / "EXPERIMENT_PLAN_E15.md")
            or (paths / "exit_code").read_text().strip() != "0"):
        raise ValueError("E15 provenance or completion mismatch")
    tasks = ("piqa", "arc_easy") + (("hellaswag", "winogrande") if cohort == "new" else ())
    rates = validate_samples(paths, a, tasks)
    expected = {"0", "17", "33"} if cohort == "original" else {"49", "65", "81"}
    assert set(d["fits"]) == expected
    for fit in d["fits"].values():
        methods = fit["methods"]
        start = methods["incumbent"]
        prior = {"budget512": "reference", "budget1024": "budget512", "budget2048": "budget1024"}
        for key in (*ARMS, *CAPS):
            r = methods[key]
            initial = methods[prior[key]] if key in prior else start
            assert r["start"] == initial["tag"]
            assert r["fit_calls"] == 13 and r["selection_calls"] == 24
            active = initial["tag"]
            eps = [initial]
            total = rev = 0
            for turn in r["trajectory"]:
                assert turn["anchor"] == active and len(turn["trials"]) == 4
                old = code_changes(d["states"][active])
                for t in turn["trials"]:
                    new = code_changes(d["states"][t["tag"]])
                    assert len(new) == t["edits"] <= r["budget"]
                    assert len(new.keys() - old.keys()) == t["added"]
                    assert len(old.keys() - new.keys()) == t["dropped"]
                    if key in ARMS:
                        assert len(new) == initial["edits"]
                chosen = min(turn["trials"], key=lambda t: (t["fit_nll"], t["nll"], t["edits"]))
                assert turn["accepted"] == (chosen if chosen["fit_nll"] < turn["fit_before"] - 1e-7 else None)
                if turn["accepted"]:
                    active = chosen["tag"]
                    eps.append(chosen)
                    rev += chosen["dropped"]
                    total += chosen["added"] + chosen["dropped"]
            assert len(r["trajectory"]) == 3
            assert min(eps, key=lambda t: (t["nll"], t["edits"]))["tag"] == r["tag"]
            assert r["cumulative_edits"] == total and r["cumulative_reversals"] == rev
    for panel, taskset in (("direct", tasks[:2]), ("extra_tasks_direct", tasks[2:])):
        for pair, record in a["cohort"][panel].items():
            x, y = pair.split("_vs_")
            for t in taskset:
                pp = 100 * mean(rates[f["methods"][x]["tag"]][t] - rates[f["methods"][y]["tag"]][t]
                                for f in d["fits"].values())
                assert abs(pp - record["per_task_delta_pp"][t]) < 1e-9
    return d, a["cohort"]


def ci(r):
    lo, hi = r["macro_ci_pp"]
    return f"{r['macro_delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("report", type=Path)
    args = p.parse_args()
    lines = ["# E15 基于强 SDC 端点的离散优化", "",
             "测试固定符号、自由容量和层均衡组合。每轮按拟合文本接受，用独立 WikiText-2 验证集选最终端点。", ""]
    names = [g for g in ("original", "new") if (args.run / g / "analysis.json").exists()]
    if not names:
        raise ValueError("no completed cohorts")
    for cohort in names:
        d, a = check(args.run / cohort, args.run, cohort)
        lines += [f"## {'原' if cohort == 'original' else '新'}拟合窗口", "",
                  "| 方法 | 选择 NLL | W2 ΔNLL | C4 ΔNLL | PIQA/ARC Δpp [95% CI] | 逐窗口终态编辑 | 最大候选 / 最大接受 | 累计修改 / 撤销 | 优化秒数中位数 |",
                  "|---|---:|---:|---:|---:|---|---|---|---:|"]
        for k,r in a["methods"].items():
            rs = [f["methods"][k] for f in d["fits"].values()]
            h = r["holdout_delta_vs_q0"]
            sizes = "/".join(str(x["edits"]) for x in rs)
            maxs = (" / ".join("/".join(str(x[field]) for x in rs)
                                for field in ("max_proposed_edits", "max_accepted_edits"))
                    if k in (*ARMS,*CAPS) else "—")
            work = (f"{sum(x['cumulative_edits'] for x in rs)} / {sum(x['cumulative_reversals'] for x in rs)}"
                    if k in (*ARMS,*CAPS) else "—")
            cost = f"{median(x['seconds'] for x in rs):.2f}" if k in (*ARMS,*CAPS) else "—"
            lines.append(f"| {LABELS[k]} | {r['selection_nll']:.6f} | {h['w2']:+.6f} | {h['c4']:+.6f} | "
                         f"{ci(r['downstream_vs_q0'])} | {sizes} | {maxs} | {work} | {cost} |")
        lines += ["", "上述 Δ 相对 Q0。", "",
                  "| 方法 | 平均交付拟合 NLL | 梯度快照（逐窗，含 G0） | 真实拟合 / 选模前向（每窗） |",
                  "|---|---:|---|---|"]
        for k in (*ARMS,*CAPS):
            rs = [f["methods"][k] for f in d["fits"].values()]
            grads = "/".join(str(len(x["gradient_profiles"])) for x in rs)
            lines.append(f"| {LABELS[k]} | {mean(x['fit_nll'] for x in rs):.6f} | {grads} | 13 / 24 |")
        lines += ["", "每档耗时按单独运行口径计入 G0 与所用刷新，扩容轨迹本身复用 G0。", "", "| 直接配对 | PIQA/ARC Δpp [95% CI] | HellaSwag/WinoGrande Δpp [95% CI] |",
                  "|---|---:|---:|"]
        for pair,r in a["direct"].items():
            x,y = pair.split("_vs_")
            extra = a["extra_tasks_direct"].get(pair)
            lines.append(f"| {LABELS[x]} − {LABELS[y]} | {ci(r)} | {ci(extra) if extra else '—'} |")
        lines += ["", f"[冻结搜索与逐例结果](../../results/remote-runs/{args.run.name}/{cohort}/analysis.json)", ""]
    if len(names) != 2:
        lines += ["新拟合窗口待完成。", ""]
    lines += ["每个配对区间基于 5,000 次文档 bootstrap。拟合窗口固定。HellaSwag 使用冻结的 1,024 例。", ""]
    args.report.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
