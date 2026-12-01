#!/usr/bin/env python3
"""Report paired fixed-window E16-B Pilot comparisons from committed artifacts."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

import cegsp_rq1_e16_objective as e16
import cegsp_rq1_e16_stage1 as stage1

WINDOWS = ("pilot1", "pilot2", "pilot3")
METHODS = ("lm_ce", "answer_ce", "decision_ce", "removal_sdc")
LABEL = dict(zip(METHODS, ("LM-CE", "Answer-CE", "Decision-CE", "Removal SDC")))
TASKS = stage1.TASKS
LOSSES = ("lm_nll", "answer_ce", "decision_ce")
CONTRASTS = (("answer_ce", "lm_ce"), ("decision_ce", "lm_ce"),
             ("answer_ce", "decision_ce"), ("answer_ce", "removal_sdc"),
             ("decision_ce", "removal_sdc"), ("lm_ce", "removal_sdc"))
THRESHOLD = 0.3
SEED = 20261129


def comparison(pairs, scores, rng):
    q0 = "__baseline"
    modified = "__compared"
    deltas = {task: np.mean([scores[a][task] - scores[b][task] for a, b in pairs], axis=0)
              for task in TASKS}
    payload = {q0: {task: np.zeros_like(deltas[task]) for task in TASKS}, modified: deltas}
    result = stage1.paired_comparison(q0, modified, payload, rng)
    del result["a"], result["b"]
    return {"tag_pairs": pairs, **result}


def gate(comparisons):
    output = {}
    for method in ("answer_ce", "decision_ce"):
        v = comparisons[f"{method}_minus_lm_ce"]
        r = comparisons[f"{method}_minus_removal_sdc"]
        point = v["mean"]["macro_delta_b_minus_a_pp"]
        lo, hi = v["mean"]["macro_ci95_pp"]
        positive = sum(row["macro_delta_b_minus_a_pp"] > 0 for row in v["windows"].values())
        wins_removal = sum(row["macro_delta_b_minus_a_pp"] > 0 for row in r["windows"].values())
        output[method] = {
            "mean_minus_lm_pp": point, "positive_windows_vs_lm": positive,
            "meets_practical_lm_gate": point >= THRESHOLD and positive >= 2,
            "ci_excludes_zero_vs_lm": lo > 0 or hi < 0,
            "positive_windows_vs_removal": wins_removal,
            "meets_removal_confirmation_gate": (
                r["mean"]["macro_delta_b_minus_a_pp"] >= THRESHOLD
                and wins_removal == 3 and r["mean"]["macro_ci95_pp"][0] > 0
            ),
        }
    return output


def estimate(result):
    point, (lo, hi) = result["macro_delta_b_minus_a_pp"], result["macro_ci95_pp"]
    return f"{point:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def render(result, out):
    def mean_result(a, b):
        return result["comparisons"][f"{a}_minus_{b}"]["mean"]

    lines = [
        "# E16-B Pilot · 能力梯度有效性",
        "",
        "三种梯度在同一个 Llama-2-7B PT² Q0 上生成端点。三个独立拟合窗口各有一个固定 LM-CE、Answer-CE 和 Decision-CE 端点，每个端点 128 个坐标，每层四个。Removal SDC 复用同窗 LM 梯度和既定 NLL 接受规则。所有端点在开发任务评分前冻结。",
        "",
        "Answer 与 Decision 共用训练题、答案、题面和续写 token 归一化。与 LM-CE 的比较同时变化了数据和监督形式。整段编码修正了 E16-A 的额外空格 token，原选择分数保留。四项下游结果用于 Pilot 决策。正式确认需要新的下游任务。",
        "",
        f"评价覆盖 {result['unique_states']} 个唯一状态、{result['task_rows']} 个状态任务结果。{result['reused_rows']} 行匹配 E16-A 的任务缓存，其余按冻结文档 ID 评价。PIQA、ARC-Easy、HellaSwag 使用 acc_norm，WinoGrande 使用 acc。Macro 对四项任务等权。",
        "",
        "## 逐任务准确率与独立验证损失",
        "",
        "| 窗口 | 方法 | 编辑 | 新增/移除 | PIQA | ARC-Easy | HellaSwag | WinoGrande | Macro | W2 test NLL | Answer CE | Decision CE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [("—", "Q0", 0, "0/0", result["q0"])]
    for k, endpoints in result["windows"].items():
        for m, r in endpoints.items():
            rows.append((k, LABEL[m], r["changed"], f"{r['additions']}/{r['removals']}", r["tag"]))
    for k, m, n, ratio, tag in rows:
        acc, ls = result["accuracy"][tag], result["losses"][tag]
        values = [f"{acc[t]:.3f}%" for t in (*TASKS, "macro")] + [f"{ls[l]:.6f}" for l in LOSSES]
        lines.append(f"| {k} | {m} | {n} | {ratio} | " + " | ".join(values) + " |")
    lines += ["", "三个固定窗口的平均值及相对 Q0 的独立验证损失变化。损失越低越好。", "",
              "| 方法 | Macro | ΔMacro (pp) | Δ W2 test NLL | Δ Answer CE | Δ Decision CE |",
              "|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        row = result["means_vs_q0"][m]
        values = [f"{row['macro_accuracy']:.3f}%", f"{row['macro_delta_pp']:+.3f}"]
        values += [f"{row['loss_delta'][l]:+.6f}" for l in LOSSES]
        lines.append(f"| {LABEL[m]} | " + " | ".join(values) + " |")
    lines += ["", "## Macro 准确率直接配对差值", "",
              "单位为百分点。各任务按同一文档配对，进行 5,000 次 bootstrap。总体先按文档平均三个固定窗口的差值，再重采样文档。区间刻画文档重采样不确定性。",
              "", "| 差值 | pilot1 | pilot2 | pilot3 | 固定窗口平均 |",
              "|---|---:|---:|---:|---:|"]
    for a, b in CONTRASTS:
        c = result["comparisons"][f"{a}_minus_{b}"]
        vals = [estimate(c["windows"][k]) for k in WINDOWS] + [estimate(c["mean"])]
        lines.append(f"| {LABEL[a]} − {LABEL[b]} | " + " | ".join(vals) + " |")
    lines += ["", "## 固定窗口平均逐任务配对差值", "", "| 差值 | PIQA | ARC-Easy | HellaSwag | WinoGrande |",
              "|---|---:|---:|---:|---:|"]
    for a, b in CONTRASTS:
        stats = mean_result(a, b)["task_delta_b_minus_a"]
        vals = [f"{stats[t]['delta_pp']:+.3f} [{stats[t]['ci95_pp'][0]:+.3f}, {stats[t]['ci95_pp'][1]:+.3f}]"
                for t in TASKS]
        lines.append(f"| {LABEL[a]} − {LABEL[b]} | " + " | ".join(vals) + " |")
    lines += ["", "## 梯度与合法离散编辑", "",
              "| 窗口 | 梯度对 | 全 Q/K 梯度余弦 | 离散分数 Spearman | 符号一致 | 共同合法操作样本 | Top-128 交集 | Jaccard |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for k, diagnostics in result["diagnostics"].items():
        for key, d in diagnostics.items():
            a, b = key.split("_vs_")
            lines.append(f"| {k} | {LABEL[a]} / {LABEL[b]} | {d['full_qk_gradient_cosine']:.4f} | "
                         f"{d['legal_score_spearman']:.4f} | {d['legal_score_sign_agreement']:.2%} | "
                         f"{d['legal_score_sample_n']:,} | {d['top128_intersection']} | {d['top128_jaccard']:.4f} |")
    lines += ["", "## 预登记决策", ""]
    for method, status in result["decision"].items():
        passes = "达到" if status["meets_practical_lm_gate"] else "未达到"
        confirmed = "达到" if status["meets_removal_confirmation_gate"] else "未达到"
        diff = estimate(mean_result(method, "lm_ce"))
        lines.append(f"- **{LABEL[method]}** 相对同窗 LM-CE 为 {diff} pp，"
                     f"其中 {status['positive_windows_vs_lm']}/3 窗口为正，{passes}实用门槛。"
                     f"{confirmed}相对 Removal SDC 的确认门槛。")
        lm_cmp = mean_result(method, "lm_ce")
        if status["meets_practical_lm_gate"] and not status["ci_excludes_zero_vs_lm"]:
            lines.append("  相对 LM-CE 的配对区间包含零，按预登记规则作为初步信号。")
        if result["means_vs_q0"][method]["loss_delta"][method] < 0 and lm_cmp["macro_delta_b_minus_a_pp"] < 0:
            lines.append("  对应能力验证损失相对 Q0 下降，下游 Macro 低于 LM-CE。")
        positive_tasks = [t for t, stat in lm_cmp["task_delta_b_minus_a"].items() if stat["delta_pp"] > 0]
        if len(positive_tasks) == 1:
            task = positive_tasks[0]
            lo, hi = lm_cmp["task_delta_b_minus_a"][task]["ci95_pp"]
            if lo <= 0 <= hi:
                lines.append(f"  只有 {task} 的点估计为正，其配对区间包含零。")
            else:
                lines.append(f"  正向差值集中于 {task}，可核查任务格式偏向。")
    d = result["decision"]
    if not any(x["meets_practical_lm_gate"] for x in d.values()):
        lines += ["", "**建议暂停当前监督式能力目标路线。** 两种能力梯度均未通过匹配 LM-CE 的门槛。"]
    elif d["answer_ce"]["meets_practical_lm_gate"] and mean_result("answer_ce", "decision_ce")["macro_delta_b_minus_a_pp"] > 0:
        lines += ["", "建议优先验证答案监督数据的贡献。用同能力数据的全文本 CE 作后续数据对照。"]
    elif d["decision_ce"]["meets_practical_lm_gate"]:
        lines += ["", "建议进一步验证 Decision-CE 梯度。Answer-CE 同数据对照用于判断答案竞争是否有独立贡献。"]
    else:
        lines += ["", "建议进一步验证达到门槛的方法，并用同数据全文本 CE 对照分离数据贡献。"]
    if any(x["meets_removal_confirmation_gate"] for x in d.values()):
        lines += ["", "达到 Removal SDC 门槛的方法值得在全新下游任务上预登记正式确认。"]
    lines += ["", "逐窗口逐任务置信区间、编辑坐标、GPU 时间与显存见 `pilot_analysis.json` 和各窗口端点文件。"]
    (out / "RESULTS_E16B_PILOT_20261130.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    package = e16.read_json(out / "pilot_frozen_endpoints.json")
    if package["status"] != "frozen" or set(package["windows"]) != set(WINDOWS):
        raise ValueError("expected all frozen pilot windows")
    q0 = package["provenance"]["q0"]
    docs_path = args.source / "dev_task_doc_ids.json"
    if package["provenance"]["downstream_doc_ids_sha256"] != e16.SHA(docs_path):
        raise ValueError("E16 document IDs changed")
    if package["provenance"]["selector_sha256"] != e16.SHA(args.source / "e16a_selector_scores.json"):
        raise ValueError("E16-A selector scores changed")
    docs = e16.read_json(docs_path)
    windows, diagnostics = {}, {}
    for k in WINDOWS:
        path = out / f"{k}_endpoints.json"
        if e16.SHA(path) != package["windows"][k]:
            raise ValueError(f"changed window ledger {k}")
        record = e16.read_json(path)
        endpoints = record["endpoints"]
        if set(endpoints) != set(METHODS):
            raise ValueError(f"missing endpoint in {k}")
        for method in METHODS[:3]:
            r = endpoints[method]
            if r["changed"] != 128 or Counter(a[0] for a in r["actions"]) != Counter({i: 4 for i in range(32)}):
                raise ValueError(f"invalid fixed edit budget in {k}/{method}")
        windows[k] = {m: endpoints[m] for m in METHODS}
        diagnostics[k] = record["gradient_diagnostics"]
    tags = {q0} | {r["tag"] for window in windows.values() for r in window.values()}
    losses = e16.read_json(out / "pilot_validation_losses.json")
    if set(losses) != tags:
        raise ValueError("validation losses do not cover exactly the frozen endpoints")
    scores, accuracy, reused = {}, {}, 0
    for tag in sorted(tags):
        entries, _ = stage1.load_progress(out / "downstream" / f"{tag}.jsonl.gz", docs)
        if set(entries) != {(tag, task) for task in TASKS}:
            raise ValueError(f"downstream scores incomplete: {tag}")
        reused += sum(entries[tag, t]["source"] == "E16A_stage1_compatible_cache" for t in TASKS)
        scores[tag] = {t: np.asarray(entries[tag, t]["scores"], dtype=np.float64) for t in TASKS}
        task_acc = {t: float(scores[tag][t].mean() * 100) for t in TASKS}
        accuracy[tag] = {**task_acc, "macro": float(np.mean(list(task_acc.values())))}
    comparisons, means_vs_q0 = {}, {}
    rng = np.random.default_rng(SEED)
    for a, b in CONTRASTS:
        pairs = {k: (w[a]["tag"], w[b]["tag"]) for k, w in windows.items()}
        comparisons[f"{a}_minus_{b}"] = {
            "mean": comparison(list(pairs.values()), scores, rng),
            "windows": {k: comparison([pair], scores, rng) for k, pair in pairs.items()},
        }
    for m in METHODS:
        end = [windows[k][m]["tag"] for k in WINDOWS]
        macro = float(np.mean([accuracy[t]["macro"] for t in end]))
        means_vs_q0[m] = {"macro_accuracy": macro, "macro_delta_pp": macro - accuracy[q0]["macro"],
                         "loss_delta": {l: float(np.mean([losses[t][l] for t in end])) - losses[q0][l]
                                        for l in LOSSES}}
    result = {"status": "complete", "q0": q0, "windows": windows, "diagnostics": diagnostics,
              "unique_states": len(tags), "task_rows": len(tags) * len(TASKS), "reused_rows": reused,
              "accuracy": accuracy, "losses": losses, "comparisons": comparisons,
              "means_vs_q0": means_vs_q0, "decision": gate(comparisons),
              "endpoint_manifest_sha256": e16.SHA(out / "pilot_frozen_endpoints.json")}
    e16.atomic_json(out / "pilot_analysis.json", result)
    render(result, out)
    print(result["decision"], flush=True)


if __name__ == "__main__":
    main()
