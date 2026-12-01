#!/usr/bin/env python3
"""Analyze the E06 energy interventions and matched historical diagnostics."""

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import analyze_rq1_e05_budget_curves_opt350m as e05
from analyze_rq1_qdr_opt350m import paired_contrast

METHODS = ("group", "layer", "free", "relative", "absolute")
FITS = (0, 17, 33)
BUDGETS = (8, 32, 64)
LABELS = {"group": "Group-conserved", "layer": "Layer-conserved", "free": "Free",
          "relative": "Relative drift", "absolute": "Absolute drift"}
METRICS = ("net", "abs_local", "relative_drift", "absolute_drift", "norm_sq", "concentration")
OUTCOMES = ("fit_residual", "selection_residual", "macro_delta_pp")


def read(path):
    return json.loads(path.read_text())


def corr(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.size < 3 or np.std(a) <= 1e-12 or np.std(b) <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def stratify(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[(row["fit"], row["budget"])].append(i)
    return groups


def partial(rows, x, y, controls=("predicted_gain",)):
    groups = stratify(rows)
    fields = (x, y, *controls)
    matrix = np.asarray([[r[name] for name in fields] for r in rows], dtype=float)
    for ids in groups.values():
        matrix[ids] -= matrix[ids].mean(axis=0)
    design = matrix[:, 2:]
    fitted = np.linalg.lstsq(design, matrix[:, :2], rcond=None)[0]
    residuals = matrix[:, :2] - design @ fitted
    return corr(residuals[:, 0], residuals[:, 1])


def close_gain_matches(rows):
    matches = []
    for ids in stratify(rows).values():
        scale = max(abs(rows[i]["predicted_gain"]) for i in ids)
        for i, j in itertools.combinations(ids, 2):
            a, b = rows[i], rows[j]
            if abs(a["predicted_gain"] - b["predicted_gain"]) <= .25 * scale:
                matches.append((a, b))
    return matches


def analyze_a(root, upstream):
    rows = read(root / "historical.json")
    manifest = read(root / "manifest.json")
    r = read(upstream / "analysis" / "analysis.json")
    gate = r["aggregate_crosscheck"]
    if (r["status"] != "complete" or not gate["all_sample_means_match_harness"] or
            r["q0_state_sha256"] != manifest["q0"] or len(gate["rows"]) != 130*4):
        raise RuntimeError("E05 frozen aggregate audit failed")
    if e05.sha256_file(upstream / "manifest.json") != manifest["inputs"]["e05"]:
        raise RuntimeError("E05 manifest input mismatch")
    if len(rows) != 129:
        raise RuntimeError("expected 129 historical rows")
    scores = {(row["endpoint"], row["task"]): row["sample_mean"] for row in gate["rows"]}
    q0 = {t: scores[("fit0_baseline", t)] for t in e05.TASKS}
    for row in rows:
        row["task_delta_pp"] = {t: 100 * (scores[row["endpoint"], t] - q0[t]) for t in e05.TASKS}
        row["macro_delta_pp"] = float(np.mean(list(row["task_delta_pp"].values())))
    edits = [r for r in rows if r["budget"]]
    guided = [r for r in edits if not r["method"].startswith("random_")]
    analysis = {}
    for name, subset in (("guided", guided), ("all_edits", edits)):
        matches = close_gain_matches(subset)
        analysis[name] = {
            "n": len(subset), "blocks": len(stratify(subset)), "near_gain_pairs": len(matches),
            "partial_r": {y: {x: partial(subset, x, y) for x in METRICS} for y in OUTCOMES},
            "leave_one_fit_out_r": {str(held): {y: {x: partial([r for r in subset if r["fit"] != held], x, y)
                                                    for x in METRICS} for y in OUTCOMES} for held in FITS},
            "paired_r": {y: {x: corr([a[x] - b[x] for a, b in matches],
                                     [a[y] - b[y] for a, b in matches]) for x in METRICS} for y in OUTCOMES},
            "exploratory_drift_r_control_net_norm": {
                y: {x: partial(subset, x, y, ("predicted_gain", "net", "norm_sq"))
                    for x in ("relative_drift", "absolute_drift")} for y in OUTCOMES},
        }
    identities = {"abs_local_plus_concentration_equals_twice_edits":
                  all(r["abs_local"] + r["concentration"] == 2*r["changed"] for r in edits)}
    hist_macro = {method: {str(b): float(np.mean([r["macro_delta_pp"] for r in edits
                                                 if r["method"] == method and r["budget"] == b]))
                           for b in BUDGETS} for method in sorted({r["method"] for r in edits})}
    return {"rows": rows, "associations": analysis, "identities": identities,
            "historical_macro_delta_pp": hist_macro}


def state_scores(root, key):
    d = root / "states" / key
    result = read(d / "lm_eval_result.json")
    samples = d / "lm_eval_samples.jsonl.gz"
    if result["status"] != "complete" or e05.sha256_file(samples) != result["samples_sha256"]:
        raise RuntimeError(f"sample checksum failed for {key}")
    if key != "bf16_reference" and result["state_info"]["state_sha256"] != key:
        raise RuntimeError(f"downstream state mismatch {key}")
    protocol = result["protocol"]
    version = protocol.get("version", protocol.get("evaluator_version"))
    if (version != "0.4.9" or protocol["num_fewshot"] != 0 or
            protocol["batch_size"] != 8 or protocol["max_length"] != 2048 or
            not protocol["full_split"] or set(protocol["tasks"]) != set(e05.TASKS)):
        raise RuntimeError(f"downstream protocol mismatch {key}")
    scores = e05.load_samples(samples, result["endpoint"])
    for task in e05.TASKS:
        mean = np.mean(list(scores[task].values()))
        if abs(mean - e05.aggregate(result, task)) > 1e-8:
            raise RuntimeError(f"incorrect downstream aggregate {key}/{task}")
    return scores


def analyze_b(root):
    m = read(root / "manifest.json")
    rows = read(root / "interventions.json")
    if (m["status"] != "complete" or len(rows) != 45 or m["a_count"] != 129 or m["b_count"] != 45
            or m["b_patch_sha256"] != e05.sha256_file(root / "intervention_patches.json")
            or any(t["backward_calls"] != 1 for t in m["timings"])):
        raise RuntimeError("E06 completion or integrity gate failed")
    grid = {(r["fit"], r["method"], r["budget"]): r for r in rows}
    if set(grid) != set(itertools.product(FITS, METHODS, BUDGETS)):
        raise RuntimeError("E06 intervention grid mismatch")
    stats = {}
    fields = ("fit_delta", "selection_delta", "fit_residual", "selection_residual",
              "net", "abs_local", "relative_drift", "absolute_drift", "norm_sq", "concentration",
              "predicted_gain", "penalty", "solve_seconds")
    for b in BUDGETS:
        stats[str(b)] = {}
        for method in METHODS:
            fits = [grid[f, method, b] for f in FITS]
            stats[str(b)][method] = {k: float(np.mean([r[k] for r in fits])) for k in fields}
    b = m["downstream_budget"]
    keys = {grid[fit, method, b]["state_sha256"] for fit in FITS for method in METHODS}
    if keys != set(m["evaluations"]) - {m["q0"], "bf16_reference"}:
        raise RuntimeError("missing downstream intervention state")
    states = {key: state_scores(root, key) for key in m["evaluations"]}
    q0 = states[m["q0"]]
    fp = states["bf16_reference"]
    method_scores = {method: [states[grid[f, method, b]["state_sha256"]] for f in FITS] for method in METHODS}
    for scores in states.values():
        if any(scores[t].keys() != q0[t].keys() for t in e05.TASKS):
            raise RuntimeError("sample IDs differ from Q0")
    def contrast(left, right):
        # Identical frozen contrasts receive identical document resamples.
        return paired_contrast(left, right, e05.TASKS, np.random.default_rng(20261126))

    anchors = contrast([fp] * 3, [q0] * 3)
    method_results = {}
    for method in METHODS:
        vs_q0 = contrast(method_scores[method], [q0] * 3)
        per_fit = [m["evaluations"][grid[f, method, b]["state_sha256"]] for f in FITS]
        method_results[method] = {
            **vs_q0, **{field: float(np.mean([r[field] for r in per_fit]))
                         for field in ("w2_delta", "c4_delta")},
            "bf16_gap_recovery_pct": 100 * vs_q0["macro_delta_pp"] / anchors["macro_delta_pp"],
            "per_fit_retention": per_fit,
        }
    contrasts = {}
    for left, right in (("layer", "group"), ("free", "group"), ("relative", "group"),
                        ("relative", "free"), ("absolute", "group"), ("absolute", "free"),
                        ("absolute", "relative")):
        contrasts[f"{left}-{right}"] = contrast(method_scores[left], method_scores[right])
    return {"rows": rows, "stats_by_budget": stats, "downstream_budget": b, "downstream": method_results,
            "contrasts": contrasts, "bf16_minus_q0": anchors, "samples_per_task": {t: len(q0[t]) for t in q0},
            "q0_accuracy": {t: float(np.mean(list(q0[t].values()))) for t in q0}, "manifest": m}


def fmt(r):
    return "—" if r is None else f"{r:+.3f}"


def ci(row):
    lo, hi = row["macro_ci_pp"]
    return f"{row['macro_delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def report(a, b):
    guided = a["associations"]["guided"]
    both = a["associations"]["all_edits"]
    lines = ["# E06 局部能量与编辑收益", "", "## E06-A 历史匹配诊断", "",
             f"重建 129 个 E01/E05 端点，其中 126 个有编辑。主分析包含 {guided['n']} 个梯度端点，"
             f"落在 {guided['blocks']} 个拟合窗口与预算组合。控制组内预测收益后报告 Pearson partial r。"
             f"另有 {guided['near_gain_pairs']} 个近收益配对，用于方向对照。配对重复使用端点。", "",
             "| 指标 | 拟合残差 | 选择残差 | 四任务宏平均 | 近收益配对：拟合残差 | 近收益配对：选择残差 |",
             "|---|---:|---:|---:|---:|---:|"]
    for metric in METRICS:
        r = [guided["partial_r"][y][metric] for y in OUTCOMES]
        r += [guided["paired_r"][y][metric] for y in OUTCOMES[:2]]
        lines.append(f"| {metric} | " + " | ".join(map(fmt, r)) + " |")
    lines += ["", f"全编辑敏感性分析包含 {both['n']} 个端点、{both['near_gain_pairs']} 个近收益配对。"
              "包含随机对照及逐一留出每个拟合窗口的完整数值见 analysis_a.json。"]
    if a["identities"]["abs_local_plus_concentration_equals_twice_edits"]:
        lines += ["", "E01 的历史设计中，绝对局部占用变化加集中度恒等于实际改动数的两倍。"
                  "匹配预算后，两者完全共线，相关性无法区分其作用。"]
    lines += ["", "## E06-B 固定预算干预", "",
              "| 改动/层 | 方法 | Fit ΔNLL | Selection ΔNLL | Fit 残差 | Selection 残差 | 净边态 | 相对漂移 | 绝对漂移 | 权重扰动² |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for budget, methods in b["stats_by_budget"].items():
        for method, s in methods.items():
            lines.append(f"| {budget} | {LABELS[method]} | {s['fit_delta']:+.4f} | {s['selection_delta']:+.4f} | "
                         f"{s['fit_residual']:+.4f} | {s['selection_residual']:+.4f} | {s['net']:.1f} | "
                         f"{s['relative_drift']:.4f} | {s['absolute_drift']:.4g} | {s['norm_sq']:.4f} |")
    lines += ["", f"### 预设下游预算 B={b['downstream_budget']}", "",
              "等权四任务宏平均，区间为按任务重采样相同文档的配对 bootstrap，条件于三个拟合窗口。", "",
              "| 方法 | 宏平均 Δacc [95% CI]（pp） | HellaSwag | PIQA | ARC-Easy | WinoGrande | BF16 gap 恢复 | W2 ΔNLL | C4 ΔNLL |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for method, r in b["downstream"].items():
        task_effects = " | ".join(f"{r['per_task_delta_pp'][t]:+.2f}" for t in e05.TASKS)
        lines.append(f"| {LABELS[method]} | {ci(r)} | {task_effects} | {r['bf16_gap_recovery_pct']:.1f}% | "
                     f"{r['w2_delta']:+.5f} | {r['c4_delta']:+.5f} |")
    lines += ["", f"BF16 相对 Q0 四任务宏平均差 {b['bf16_minus_q0']['macro_delta_pp']:+.2f} pp。", "",
              "| 直接对比 | 宏平均差 [95% CI]（pp） | 逐窗口差值（0 / 17 / 33） |",
              "|---|---:|---:|"]
    for key, row in b["contrasts"].items():
        left, right = key.split("-")
        fits = " / ".join(f"{x:+.2f}" for x in row["per_fit_macro_delta_pp"])
        lines.append(f"| {LABELS[left]} − {LABELS[right]} | {ci(row)} | {fits} |")
    timings = b["manifest"]["timings"]
    new = sum(v["source"] == "e06" for v in b["manifest"]["evaluations"].values())
    reuse = len(b["manifest"]["evaluations"]) - new
    lines += ["", "## 运行成本", "",
              f"新评分 {new} 个状态，复用 {reuse} 个状态（含 Q0/BF16）。每窗口一次反传。"]
    if all(t["gradient_seconds"] is not None for t in timings):
        lines += [f"平均梯度 {np.mean([t['gradient_seconds'] for t in timings]):.2f} 秒，"
                  f"共享候选生成 {np.mean([t['pool_seconds'] for t in timings]):.2f} 秒。"
                  f"梯度与候选阶段峰值已分配 CUDA 显存 {max(t['peak_allocated'] for t in timings)/2**30:.2f} GiB。"]
    else:
        lines += ["首次运行的梯度与候选缓存成功写盘，修复求解器后沿用这三份缓存。"
                  "首次阶段的独立计时与峰值显存未写盘，无法比较完整优化成本。"]
    lines += ["",
              "| 每个方法分别解三个预算 | 平均求解秒/窗口 |", "|---|---:|"]
    for method in METHODS:
        seconds = sum(b["stats_by_budget"][str(budget)][method]["solve_seconds"] for budget in BUDGETS)
        lines.append(f"| {LABELS[method]} | {seconds:.4f} |")
    lines += ["", "历史匹配为描述性分析。干预可改变候选位置、收益、增删占比与扰动量。"
              "下游覆盖一个 OPT 量化模型和预设单一预算。", ""]
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--e05", type=Path, required=True)
    p.add_argument("--part-a", action="store_true")
    args = p.parse_args()
    a = analyze_a(args.run, args.e05)
    e05.write_json(args.run / "analysis_a.json", a)
    if args.part_a:
        return
    b = analyze_b(args.run)
    e05.write_json(args.run / "analysis.json", b)
    (args.run / "analysis.md").write_text(report(a, b))


if __name__ == "__main__":
    main()
