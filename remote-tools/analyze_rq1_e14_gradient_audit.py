#!/usr/bin/env python3
"""Validate E14 artifacts and build the frozen progression decision."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from statistics import median


METHODS = ("static", "dynamic2", "dynamic4", "dynamic8")
LABELS = dict(zip(METHODS, ("Strong Static", "Dynamic-2", "Dynamic-4", "Dynamic-8")))
LABELS.update(free_sdc="Free SDC（E10-C 协议）", removal_sdc="Removal SDC", e11_full_pool="E11 全池")
COUNTS = {"piqa": 1838, "arc_easy": 2376, "hellaswag": 1024, "winogrande": 1267}


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def code_changes(actions):
    return {tuple(a[:4]): a[5] for a in actions}


def validate_decisions(decisions):
    for fit_id, fit in decisions["fits"].items():
        match = fit["matched_fit_trials"]
        for method in METHODS:
            arm = fit["methods"][method]
            if (arm["fit_forward_calls"], arm["selection_forward_calls"]) != (match, match):
                raise ValueError(f"forward matching failed at {fit_id}/{method}")
            if (len(arm["gradient_profiles"]) > (1 if method == "static" else int(method[-1]))
                    or arm["edits"] != len(decisions["states"][arm["tag"]]) or arm["edits"] > 256):
                raise ValueError(f"budget mismatch at {fit_id}/{method}")
            for trial in arm["trials"]:
                before = code_changes(decisions["states"][trial["anchor"]])
                after = code_changes(decisions["states"][trial["proposal"]])
                distance = sum(before.get(key) != after.get(key) for key in before.keys() | after.keys())
                if distance != trial["distance"] or distance > trial["radius"] or len(after) > 256:
                    raise ValueError(f"Hamming witness failed at {fit_id}/{method}")
                if trial["accepted"] != (trial["actual_fit_gain"] > 1e-7):
                    raise ValueError(f"fit acceptance mismatch at {fit_id}/{method}")
                if not math.isclose(trial["rho"], trial["actual_fit_gain"] / trial["predicted_fit_gain"]):
                    raise ValueError(f"rho mismatch at {fit_id}/{method}")
            points = [p for p in arm["selection"] if p["trial"] <= match]
            expected = min(points, key=lambda p: (p["nll"], p["edits"]))
            if arm["tag"] != expected["tag"] or arm["nll"] != expected["nll"]:
                raise ValueError(f"independent selection mismatch at {fit_id}/{method}")


def validate_samples(path, analysis, tasks):
    expected = {}
    rates = {}
    for tag, row in analysis["states"].items():
        target = path / row["samples_file"]
        if digest(target) != row["samples_sha256"]:
            raise ValueError(f"sample hash mismatch at {tag}")
        seen = {t: set() for t in tasks}
        correct = dict.fromkeys(tasks, 0)
        with gzip.open(target, "rt") as stream:
            for line in stream:
                task, key, score = json.loads(line)
                if key in seen[task] or score not in (0, 1):
                    raise ValueError(f"invalid document at {tag}/{task}/{key}")
                seen[task].add(key)
                correct[task] += score
        rates[tag] = {task: correct[task] / COUNTS[task] for task in tasks}
        for task, docs in seen.items():
            if len(docs) != COUNTS[task]:
                raise ValueError(f"unexpected task count at {tag}/{task}")
        if not expected:
            expected = seen
        elif expected != seen:
            raise ValueError(f"unaligned tasks at {tag}")
    return rates


def verify_point_estimates(decisions, analysis, rates):
    cohorts = analysis["cohort"]
    expected = cohorts["direct"]
    task_sets = [(expected, ("piqa", "arc_easy"))]
    if cohorts.get("extra_tasks_direct"):
        task_sets.append((cohorts["extra_tasks_direct"], ("hellaswag", "winogrande")))
    for table, tasks in task_sets:
        for pair, result in table.items():
            left, right = pair.split("_vs_")
            values = []
            for task in tasks:
                diffs = [rates[f["methods"][left]["tag"]][task] - rates[f["methods"][right]["tag"]][task]
                         for f in decisions["fits"].values()]
                pp = 100 * sum(diffs) / len(diffs)
                if abs(pp - result["per_task_delta_pp"][task]) > 1e-9:
                    raise ValueError(f"sample point estimate mismatch at {pair}/{task}")
                values.append(pp)
            if abs(sum(values) / len(values) - result["macro_delta_pp"]) > 1e-9:
                raise ValueError(f"sample macro mismatch at {pair}")


def prepare(root, group):
    path = root / group
    analysis = read(path / "analysis.json")
    decisions = read(path / "frozen_decisions.json")
    if ((path / "exit_code").read_text().strip() != "0" or analysis["status"] != "complete"
            or not decisions["complete"] or analysis["decisions_sha256"] != digest(path / "frozen_decisions.json")):
        raise ValueError(f"incomplete cohort {group}")
    runner = root / "cegsp_rq1_e14_gradient_audit.py"
    new_runner = root / "runner_for_new_cohort.py"
    if group == "new" and new_runner.exists():
        runner = new_runner
    if digest(runner) != decisions["code_sha256"]["cegsp_rq1_e14_gradient_audit.py"]:
        raise ValueError(f"runner provenance mismatch in {group}")
    validate_decisions(decisions)
    rates = validate_samples(path, analysis, tuple(COUNTS) if group == "new" else ("piqa", "arc_easy"))
    verify_point_estimates(decisions, analysis, rates)
    expected = {0, 17, 33} if group == "original" else {49, 65, 81}
    if set(map(int, decisions["fits"])) != expected:
        raise ValueError(f"wrong frozen fits for {group}")
    return decisions, analysis["cohort"], analysis["q0_accuracy"]


def delta(cohort, method, metric):
    rows = cohort["methods"]
    return rows[method]["holdout_delta_vs_q0"][metric] - rows["static"]["holdout_delta_vs_q0"][metric]


def gate(groups):
    output = {}
    for method in METHODS[1:]:
        trials = {}
        for group, (d, a, _) in groups.items():
            pair = a["direct"][f"{method}_vs_static"]
            trials[group] = {
                "selection_win_windows": sum(f["methods"][method]["nll"] < f["methods"]["static"]["nll"]
                                             for f in d["fits"].values()),
                "w2_delta": delta(a, method, "w2"), "c4_delta": delta(a, method, "c4"),
                "macro_delta_pp": pair["macro_delta_pp"], "macro_ci_pp": pair["macro_ci_pp"],
            }
        criteria = {
            "selection_and_holdout": all(x["selection_win_windows"] >= 2 and x["w2_delta"] < 0
                                         and x["c4_delta"] < 0 for x in trials.values()),
            "downstream": all(x["macro_delta_pp"] > 0 for x in trials.values())
                          and any(x["macro_ci_pp"][0] > 0 for x in trials.values()),
        }
        output[method] = {"groups": trials, "criteria": criteria, "pass": all(criteria.values())}
    return {"methods": output, "advance": any(x["pass"] for x in output.values())}


def ci(row):
    lo, hi = row["macro_ci_pp"]
    return f"{row['macro_delta_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def report(groups, decision, warm):
    lines = [("# E14-A 补充对照：Removal SDC 热启动" if warm else "# E14-A 强离散优化参考"), "",
             "Llama-2-7B/PT² ATQ+SSR。Q/K 模块保留固定码本和原边态符号，终态相对 Q0 至多改 256 处。"
             "拟合文本决定接受和半径，独立 WikiText-2 验证集决定交付状态。", ""]
    for group, (decisions, analysis, q0) in groups.items():
        section = "原拟合窗口" if group == "original" else "新拟合窗口"
        lines += [f"## {section}", "", f"窗口为 {', '.join(decisions['fits'])}。"
                  f"Q0 的 PIQA/ARC-Easy 准确率为 {100*q0['piqa']:.2f}% / {100*q0['arc_easy']:.2f}%。", "",
                  "| 方法 | 平均选择 NLL | W2 ΔNLL | C4 ΔNLL | PIQA/ARC macro Δpp [95% CI] | "
                  "实际编辑数（逐窗口） | 梯度次数（逐窗口） | 优化耗时中位数（秒） |",
                  "|---|---:|---:|---:|---:|---|---|---:|"]
        for method, row in analysis["methods"].items():
            fit = [v["methods"][method] for v in decisions["fits"].values()]
            edits = "/".join(str(f["edits"]) for f in fit)
            grades = "/".join(str(f["matched_gradient_snapshots"]) for f in fit) if method in METHODS else "1"
            costs = [f["matched_seconds"] for f in fit] if method in METHODS else []
            cost = f"{median(costs):.2f}" if costs else "—"
            hold = row["holdout_delta_vs_q0"]
            lines.append(f"| {LABELS[method]} | {row['selection_nll']:.6f} | {hold['w2']:+.6f} | "
                         f"{hold['c4']:+.6f} | {ci(row['downstream_vs_q0'])} | {edits} | {grades} | {cost} |")
        points = {m: (median(f["methods"][m]["matched_seconds"] for f in decisions["fits"].values()),
                      analysis["methods"][m]["downstream_vs_q0"]["macro_delta_pp"]) for m in METHODS}
        frontier = [m for m, (cost, pp) in points.items() if not any(
            t <= cost and acc >= pp and (t < cost or acc > pp) for t, acc in points.values()
        )]
        lines += ["", "表中 ΔNLL 和 Δpp 均相对 Q0。最右列含梯度准备与匹配前缀内的验证成本。",
                  "按实测优化耗时和两任务 macro 点估计绘制的帕累托前沿包含 "
                  + "、".join(LABELS[m] for m in frontier) + "。", "",
                  "| 直接配对差 | PIQA/ARC macro Δpp [95% CI] | HellaSwag (1,024)/WinoGrande macro Δpp [95% CI] |",
                  "|---|---:|---:|"]
        for contrast, row in analysis["direct"].items():
            a, b = contrast.split("_vs_")
            extra = analysis["extra_tasks_direct"].get(contrast)
            lines.append(f"| {LABELS[a]} − {LABELS[b]} | {ci(row)} | {ci(extra) if extra else '—'} |")
        lines += ["", "| Fit | 每臂实际拟合候选验证 | 每臂独立选择验证 | 动态臂匹配前缀内撤销数（2/4/8） | "
                  "动态臂端点池外编辑数（2/4/8） | 峰值 CUDA 已分配 GiB |",
                  "|---:|---:|---:|---|---|---:|"]
        for i, fit in decisions["fits"].items():
            steps = fit["matched_fit_trials"]
            arms = [fit["methods"][m] for m in METHODS[1:]]
            reversals = "/".join(str(sum(len(t["reversals"]) for t in arm["trials"][:steps] if t["accepted"]))
                                 for arm in arms)
            novel = "/".join(str(arm["outside_g0_top64"]) for arm in arms)
            lines.append(f"| {i} | {steps} | {steps//2} | {reversals} | {novel} | {fit['peak_allocated_gib']:.2f} |")
        lines.append("")
        refresh_rows = []
        for f in decisions["fits"].values():
            for m in METHODS[1:]:
                a = f["methods"][m]
                refresh_rows.extend(p["drift"] for p in a["gradient_profiles"][1:a["matched_gradient_snapshots"]])
        if refresh_rows:
            overlap = median(r["mean_top64_overlap"] for r in refresh_rows)
            spearman = median(r["initial_candidates_spearman"] for r in refresh_rows
                              if r["initial_candidates_spearman"] is not None)
            lines += [f"各次刷新平均每层保留原 top-64 的中位数为 {overlap:.1f} / 64。"
                      f"原候选未被编辑子集的分值 Spearman 中位数为 {spearman:.3f}。", ""]
        lines += ["| 方法 | 匹配前缀内接受 / 验证 | rho 中位数 | 到达 256 的窗口数 |",
                  "|---|---:|---:|---:|"]
        for m in METHODS:
            fits = list(decisions["fits"].values())
            trials = [t for f in fits for t in f["methods"][m]["trials"][:f["matched_fit_trials"]]]
            saturated = sum(any(t["accepted"] and t["new_edits"] == 256
                                for t in f["methods"][m]["trials"][:f["matched_fit_trials"]]) for f in fits)
            lines.append(f"| {LABELS[m]} | {sum(t['accepted'] for t in trials)} / {len(trials)} "
                         f"| {median(t['rho'] for t in trials) if trials else float('nan'):+.3f} | {saturated} / {len(fits)} |")
        lines.append("")
    if warm:
        lines += ["## 对照解释", "",
                  "各臂从该拟合窗相同的 Removal SDC 出发。表中两任务与额外任务均用逐文档配对区间。"
                  "热启动是补充对照，扩展预算采用 A 主实验的预注册门槛。", ""]
        return "\n".join(lines)
    bound = max(len(d["states"][t["anchor"]]) + t["radius"] for d, _, _ in groups.values()
                for f in d["fits"].values() for m in METHODS for t in f["methods"][m]["trials"])
    lines += ["## 扩展门槛", "", f"所有已验证局部步的起点编辑数加半径，最大为 {bound}。"
              "这给出从 Q0 起步时每个提案可达到的编辑数上界。", ""]
    for method, row in decision["methods"].items():
        cells = []
        for group, values in row["groups"].items():
            name = "原窗口" if group == "original" else "新窗口"
            cells.append(f"{name}选择 NLL 改善 {values['selection_win_windows']}/3，"
                         f"W2 {values['w2_delta']:+.6f}，C4 {values['c4_delta']:+.6f}")
        lines.append(f"- {LABELS[method]} 相对 Strong Static。{'。'.join(cells)}。")
    lines += ["", ("E14-A 达到扩展门槛。" if decision["advance"] else
                   "E14-A 未达到预注册的扩展门槛，E14-B/C 保持待定。"), "",
              "区间为 5,000 次逐文档配对 bootstrap。它描述固定校准窗口下的数据集抽样误差。"
              "各动态臂的梯度次数是上限，表中列出在匹配预算内实际使用的次数。"
              "结果适用于这个 PT² 初始化、有限候选生成器和编辑预算。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    groups = {g: prepare(args.root, g) for g in ("original", "new")}
    if groups["original"][0]["q0"] != groups["new"][0]["q0"]:
        raise ValueError("cohorts use a different Q0")
    if groups["original"][0]["plan_sha256"] != groups["new"][0]["plan_sha256"]:
        raise ValueError("cohorts did not run the same core protocol")
    fit_hashes = [tuple(hashes) for group in groups.values() for hashes in group[0]["fit_hashes"].values()]
    if len(fit_hashes) != 6 or len(set(fit_hashes)) != 6:
        raise ValueError("duplicated calibration windows")
    warm = all("warm_source_sha256" in group[0] for group in groups.values())
    result = {} if warm else gate(groups)
    if not warm:
        (args.root / "advancement_gate.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    text = report(groups, result, warm)
    text += ("\n## 数据与复现\n\n"
             "新窗口指首次用于本轮搜索的 PT² 校准索引。HellaSwag 按评价补充约定取前 1,024 例，"
             "PIQA、ARC-Easy 和 WinoGrande 使用全量验证。"
             "Free SDC 指 E10-C 的四块 Free 对照。E11 全池以 E11 冻结结果为准。\n\n")
    for group in groups:
        relative = Path("../../results/remote-runs") / args.root.name / group
        text += f"- {group}：[搜索决定]({relative}/frozen_decisions.json) · [评价与区间]({relative}/analysis.json)\n"
    args.report.write_text(text)


if __name__ == "__main__":
    main()
