#!/usr/bin/env python3
"""Verify E14-C sample and archive lineage, then tabulate actual code transitions."""
import argparse
import math
from pathlib import Path
from statistics import mean, median

from analyze_rq1_e14_gradient_audit import ci, code_changes, digest, read, validate_samples


LABEL = {"fixed": "组内容量守恒", "free": "自由容量、固定符号", "full": "完整三值"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    root = args.root
    result = read(root / "analysis.json")
    decisions = read(root / "frozen_decisions.json")
    if ((root / "exit_code").read_text().strip() != "0" or result["status"] != "complete"
            or result["decision_sha256"] != digest(root / "frozen_decisions.json")
            or decisions["code_sha256"] != digest(root / "cegsp_rq1_e14_space_reference.py")
            or set(decisions["fits"]) != {"0", "17", "33"}):
        raise ValueError("E14-C lineage mismatch")
    rates = validate_samples(root, result, ("piqa", "arc_easy"))
    fits = list(decisions["fits"].values())
    full_tags = set(f["methods"]["full"]["tag"] for f in fits)
    if set(result["compact_archive_readback"]) != full_tags:
        raise ValueError("incomplete archived ternary readback")
    for tag, row in result["compact_archive_readback"].items():
        groups = {(*a[:3], a[3] // 128) for a in decisions["states"][tag]}
        if row["groups"] != len(groups) or digest(root / row["file"]) != row["sha256"]:
            raise ValueError("compact archive verification failed")

    for fit in fits:
        match = fit["validation_trials"]
        if match != min(2 * (len(p["trials"]) // 2) for p in fit["paths"].values()):
            raise ValueError("C validation calls do not match")
        for mode, endpoint in fit["methods"].items():
            arm = fit["paths"][mode]
            expected = min((r for r in arm["selection"] if r["trial"] <= match),
                           key=lambda r: (r["nll"], r["edits"]))
            if endpoint != expected or len(decisions["states"][endpoint["tag"]]) != endpoint["edits"]:
                raise ValueError("C endpoint differs from the independent selection minimum")
            for t in arm["trials"]:
                old, new = (code_changes(decisions["states"][t[key]]) for key in ("anchor", "proposal"))
                changes = sum(old.get(k) != new.get(k) for k in old.keys() | new.keys())
                if len(new) > 256 or changes != t["distance"] or changes > t["radius"]:
                    raise ValueError("C local or final Hamming budget exceeded")
    for pair, row in result["direct"].items():
        a, b = pair.split("_vs_")
        pp = mean(100 * (rates[f["methods"][a]["tag"]][task] - rates[f["methods"][b]["tag"]][task])
                  for f in fits for task in ("piqa", "arc_easy"))
        if not math.isclose(pp, row["macro_delta_pp"], abs_tol=1e-9):
            raise ValueError("C paired difference cannot be reproduced")

    lines = ["# E14-C 三值码字搜索空间", "",
             "Llama-2-7B/PT²。原拟合窗口 0、17、33。各窗口对齐实际拟合和独立选模前向次数。", "",
             "| 空间 | 平均选择 NLL | W2 ΔNLL | C4 ΔNLL | PIQA/ARC macro Δpp [95% CI] | "
             "实际编辑数（逐窗口） | 耗时中位数（秒） |",
             "|---|---:|---:|---:|---:|---|---:|"]
    base_holdout = result["states"][result["q0"]]["holdout_nll"]
    for mode in LABEL:
        rows = [f["methods"][mode] for f in fits]
        hold = {k: mean(result["states"][r["tag"]]["holdout_nll"][k] - base_holdout[k] for r in rows)
                for k in ("w2", "c4")}
        times = [f["paths"][mode]["trials"][f["validation_trials"]-1]["optimization_seconds"]
                 for f in fits if f["validation_trials"]]
        edits = "/".join(str(r["edits"]) for r in rows)
        cost = f"{median(times):.2f}" if times else "—"
        lines.append(f"| {LABEL[mode]} | {mean(r['nll'] for r in rows):.6f} | {hold['w2']:+.6f} | "
                     f"{hold['c4']:+.6f} | {ci(result['against_q0'][mode])} | {edits} | {cost} |")
    lines += ["", "| 配对比较 | PIQA/ARC macro Δpp [95% CI] |", "|---|---:|"]
    for pair, row in result["direct"].items():
        a, b = pair.split("_vs_")
        lines.append(f"| {LABEL[a]} − {LABEL[b]} | {ci(row)} |")
    lines += ["", "| Fit | 每臂真实拟合验证 | 完整三值胜出的边态翻转 | 反向边态新增 |",
              "|---:|---:|---:|---:|"]
    for i, fit in decisions["fits"].items():
        t = fit["realized_transitions"]["full"]
        lines.append(f"| {i} | {fit['validation_trials']} | {t.get('edge_flip', 0)} | "
                     f"{t.get('opposite_edge_addition', 0)} |")
    lines += ["", "完整三值端点的受影响量化组已用有符号码字存档并回读。解码值与实际用于前向的 FP16 权重逐元素一致。"
              "区间为 5,000 次逐文档配对 bootstrap。比较基于同一 PT² 初始化、三个拟合窗口、有限候选生成器和 256 处预算。", "",
              f"[原始搜索与逐例评价](../../results/remote-runs/{root.name}/analysis.json)", ""]
    args.report.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
