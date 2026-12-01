#!/usr/bin/env python3
"""Paired example analysis for the frozen QDR pilot."""

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

METHODS = ("ce_free", "ce_addition", "kl_free", "qdr_free")
DISPLAY = {"ce_free": "CE + Free", "ce_addition": "CE + Addition-only",
           "kl_free": "FP KL + Free", "qdr_free": "QDR + Free", "q0": "Q0"}
REPS = 5000


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_state(root, state_hash, tasks):
    state_dir = root / "states" / state_hash
    outcome = read_json(state_dir / "result.json")
    path = state_dir / "samples.jsonl.gz"
    if digest(path) != outcome["samples_sha256"] or outcome["state_hash"] != state_hash:
        raise ValueError(f"invalid score artifact: {state_dir}")
    samples = {task: {} for task in tasks}
    with gzip.open(path, "rt") as handle:
        for line in handle:
            task, sample_id, score = json.loads(line)
            if sample_id in samples[task] or score not in (0, 1):
                raise ValueError(f"duplicate or invalid score: {task}/{sample_id}")
            samples[task][sample_id] = int(score)
    for task in tasks:
        if len(samples[task]) != outcome["sample_counts"][task] or not np.isclose(
                np.mean(list(samples[task].values())), outcome["accuracy"][task], atol=1e-12, rtol=0):
            raise ValueError(f"invalid aggregated score: {state_hash}/{task}")
    return outcome, samples


def paired_contrast(left, right, tasks, rng):
    """Bootstrap matched documents, averaging fit deltas before resampling."""
    fit_n = len(left)
    empirical_means, intervals = {}, {}
    macro_samples = np.zeros(REPS)
    per_fit_macro = np.zeros(fit_n)
    for task in tasks:
        deltas = []
        for a, b in zip(left, right):
            a_scores, b_scores = a[task], b[task]
            if a_scores.keys() != b_scores.keys():
                raise ValueError(f"mismatched sample IDs for {task}")
            deltas.append([a_scores[key] - b_scores[key] for key in sorted(a_scores)])
        matrix = np.asarray(deltas, dtype=np.int8)
        per_fit_macro += matrix.mean(axis=1) / len(tasks)
        values, counts = np.unique(matrix.sum(axis=0), return_counts=True)
        n = matrix.shape[1]
        distribution = rng.multinomial(n, counts / n, size=REPS) @ values / (n * fit_n)
        empirical_means[task] = float(matrix.mean())
        intervals[task] = (np.quantile(distribution, [0.025, 0.975]) * 100).tolist()
        macro_samples += distribution / len(tasks)
    return {"macro_delta_pp": float(np.mean(list(empirical_means.values())) * 100),
            "macro_ci_pp": (np.quantile(macro_samples, [0.025, 0.975]) * 100).tolist(),
            "per_fit_macro_delta_pp": (per_fit_macro * 100).tolist(),
            "per_task_delta_pp": {k: v * 100 for k, v in empirical_means.items()},
            "per_task_ci_pp": intervals}


def summarize(root):
    manifest = read_json(root / "manifest.json")
    endpoint_list = read_json(root / "endpoints.json")
    patches_path = root / "frozen_patches.json"
    if manifest["status"] != "complete" or digest(patches_path) != manifest["frozen_patches_sha256"]:
        raise ValueError("missing complete frozen experiment")
    patches = read_json(patches_path)
    if len(endpoint_list) != manifest["logical_endpoints"] or len(endpoint_list) != 25:
        raise ValueError("incomplete endpoint manifest")
    names = [row["name"] for row in endpoint_list]
    if names != manifest["completed_endpoints"] or set(names) != set(patches) or len(set(names)) != len(names):
        raise ValueError("endpoint accounting mismatch")
    tasks = manifest["tasks"]
    endpoints, loaded = {}, {}
    for row in endpoint_list:
        state_hash = row["state_hash"]
        if state_hash not in loaded:
            loaded[state_hash] = load_state(root, state_hash, tasks)
        endpoints[row["fit"], row["method"], row["budget"]] = (row, *loaded[state_hash])

    q0_row, baseline, baseline_samples = endpoints[None, "q0", 0]
    if q0_row["state_hash"] != manifest["q0_sha256"]:
        raise ValueError("invalid Q0 hash")
    fits = manifest["fit_offsets"]
    results = {}
    rng = np.random.default_rng(20261126)
    keys = ["all", "teacher_correct", "teacher_wrong"]
    for budget in manifest["budget_per_layer"]:
        by_method = {}
        for method in METHODS:
            rows = [endpoints[fit, method, budget] for fit in fits]
            for ep, _, samples in rows:
                if ep["changed"] != 24 * budget or ep["changed"] != ep["additions"] + ep["removals"]:
                    raise ValueError(f"invalid budget: {ep['name']}")
                if any(samples[t].keys() != baseline_samples[t].keys() for t in tasks):
                    raise ValueError(f"mismatched sample IDs vs baseline: {ep['name']}")
            outcomes = [row[1] for row in rows]
            samples = [row[2] for row in rows]
            by_method[method] = {
                "vs_q0": paired_contrast(samples, [baseline_samples] * len(fits), tasks, rng),
                "w2_delta_nll": float(np.mean([s["w2_nll"] - baseline["w2_nll"] for s in outcomes])),
                "c4_delta_nll": float(np.mean([s["c4_nll"] - baseline["c4_nll"] for s in outcomes])),
                "w2_mean_ppl": float(np.mean([math.exp(s["w2_nll"]) for s in outcomes])),
                "c4_mean_ppl": float(np.mean([math.exp(s["c4_nll"]) for s in outcomes])),
                "mean_additions": float(np.mean([row[0]["additions"] for row in rows])),
                "mean_removals": float(np.mean([row[0]["removals"] for row in rows])),
                "diagnostic": {key: {label: float(np.mean([s["agreement"][key][label] for s in outcomes]))
                                     for label in ("recovered", "broken", "next_token_correct")}
                               for key in keys},
                "per_fit": [{**row, **outcome} for row, outcome, _ in rows],
            }
        qdr = [endpoints[fit, "qdr_free", budget][2] for fit in fits]
        direct = {method: paired_contrast(qdr, [endpoints[fit, method, budget][2] for fit in fits], tasks, rng)
                  for method in METHODS if method != "qdr_free"}
        results[str(budget)] = {"methods": by_method, "qdr_head_to_head": direct}

    cost = {}
    for method in METHODS:
        kind, mode = method.split("_")
        timings = [t for t in manifest["timings"] if t["loss_kind"] == kind]
        teacher = [manifest["teacher_fit"][str(t["fit"])] for t in timings] if kind != "ce" else []
        total = [t["gradient_seconds"] + t["pool_seconds"] + t[f"{mode}_edit_seconds"] for t in timings]
        if teacher:
            total = [s + t["seconds"] for s, t in zip(total, teacher)]
        cost[method] = {"mean_seconds_per_fit": float(np.mean(total)),
                        "peak_allocated_gib": max([x["gradient_peak_allocated"] for x in timings] +
                                                 [x["peak_allocated"] for x in teacher]) / 2**30}
    return {"tasks": tasks, "fit_offsets": fits, "baseline": baseline, "budgets": results,
            "cost": cost, "state_count": len(loaded), "endpoint_count": len(endpoint_list),
            "bootstrap_reps": REPS, "manifest": manifest}


def fmt_ci(row):
    lo, hi = row["macro_ci_pp"]
    return f"{row['macro_delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def markdown(data):
    tasks = data["tasks"]
    base = data["baseline"]
    output = [
        "# QDR 单次梯度实验结果",
        "",
        f"共完成 {data['endpoint_count']} 个实验端点和 {data['state_count']} 个不同模型状态。"
        "模型为 OPT-350M，E01 同一冻结 affine ternary Q/K 初始化。三个校准窗口均来自 WikiText-2 train。"
        "两个预算在运行前固定。以三任务等权 acc_norm 为主指标，配对 95% 区间按任务分别重采样文档，条件于三个固定拟合窗口。",
        "",
        "| 任务 | 样本数 | Q0 |",
        "|---|---:|---:|",
    ]
    for task in tasks:
        output.append(f"| {task} | {base['sample_counts'][task]} | {base['accuracy'][task]:.2%} |")
    output += [
        "",
        "Δaccuracy 单位为百分点。ΔNLL 越低越好。每层 8/16 对应全模型 192/384 个改动。",
        f"Q0 的 W2 NLL/PPL 为 {base['w2_nll']:.5f}/{math.exp(base['w2_nll']):.2f}，"
        f"C4 为 {base['c4_nll']:.5f}/{math.exp(base['c4_nll']):.2f}。",
        "",
        "| 每层改动 | 方法 | 宏平均 Δacc [95% CI] | " + " | ".join(tasks) +
        " | W2 ΔNLL | C4 ΔNLL | 平均增 / 删数 |",
        "|---:|---|---:|" + "---:|" * (len(tasks) + 3),
    ]
    for budget, block in data["budgets"].items():
        for method, stat in block["methods"].items():
            row = stat["vs_q0"]
            per_task = " | ".join(f"{row['per_task_delta_pp'][t]:+.2f}" for t in tasks)
            output.append(f"| {budget} | {DISPLAY[method]} | {fmt_ci(row)} | {per_task} | "
                          f"{stat['w2_delta_nll']:+.5f} | {stat['c4_delta_nll']:+.5f} | "
                          f"{stat['mean_additions']:.1f} / {stat['mean_removals']:.1f} |")
    output += ["", "## QDR 相对匹配预算对照", "",
               "| 每层改动 | 对照 | QDR − 对照宏平均 Δacc [95% CI] | 各窗口 Δacc（0/17/33） |",
               "|---:|---|---:|---:|"]
    for budget, block in data["budgets"].items():
        for method, row in block["qdr_head_to_head"].items():
            per_fit = " / ".join(f"{x:+.2f}" for x in row["per_fit_macro_delta_pp"])
            output.append(f"| {budget} | {DISPLAY[method]} | {fmt_ci(row)} | {per_fit} |")
    output += ["", "## 独立文本上的教师一致性", "",
               "诊断使用预先固定的 2,048 个 WikiText-2 test 目标 token。恢复和破坏按 Q0 的教师一致状态定义。"
               f" Q0 已与教师一致 {base['agreement']['all']['agree']} 个位置。下表为三个窗口的平均计数。", "",
               "| 每层改动 | 方法 | 恢复 | 新破坏 | 净变化 | 教师正确位置净变化 | 教师错误位置净变化 |",
               "|---:|---|---:|---:|---:|---:|---:|"]
    for budget, block in data["budgets"].items():
        for method, stat in block["methods"].items():
            diag = stat["diagnostic"]
            nets = [diag[k]["recovered"] - diag[k]["broken"] for k in ("all", "teacher_correct", "teacher_wrong")]
            output.append(f"| {budget} | {DISPLAY[method]} | {diag['all']['recovered']:.1f} | "
                          f"{diag['all']['broken']:.1f} | {nets[0]:+.1f} | {nets[1]:+.1f} | {nets[2]:+.1f} |")
    active = [row for row in data["manifest"]["timings"] if row["loss_kind"] == "qdr"]
    output += ["", "QDR 在拟合位置的 hinge 激活与 Q0 教师分歧：", "",
               "| 拟合窗口 | hinge 激活 | Q0 与教师不一致 |",
               "|---:|---:|---:|"]
    for row in active:
        output.append(f"| {row['fit']} | {row['active_fraction']:.1%} | {row['teacher_disagree_fraction']:.1%} |")
    output += ["", "## 优化成本", "",
               "时间为每个拟合窗口的平均值，包含梯度、候选排序和生成两档 patch。教师方法计入各自完整的教师前向。"
               "教师前向包含为 KL 对照保存 BF16 logits 的传输，单独部署 QDR 只需保存 top-1 索引与间隔。"
               f" 同一 BF16 模型加载用时 {data['manifest']['model_load_seconds']:.2f} 秒，三任务和 W2/C4 评测单独计时。", "",
               "| 方法 | 平均秒/窗口 | 峰值已分配显存 GiB |",
               "|---|---:|---:|"]
    for method, cost in data["cost"].items():
        output.append(f"| {DISPLAY[method]} | {cost['mean_seconds_per_fit']:.2f} | {cost['peak_allocated_gib']:.2f} |")
    output += ["", "当前结果来自单一 OPT 模型与 affine Q/K pilot。"
               "ARC-Challenge 在更早的项目实验中出现过。置信区间反映评测文档波动。", ""]
    return "\n".join(output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary = summarize(args.root)
    (args.root / "analysis.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False))
    (args.root / "analysis.md").write_text(markdown(summary))


if __name__ == "__main__":
    main()
