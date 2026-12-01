#!/usr/bin/env python3
"""Analyze E17-A fixed window comparisons, from frozen per-task ledgers."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import cegsp_rq1_e17a as e17
import cegsp_rq1_e16_objective as e16
import cegsp_rq1_e16_stage1 as stage1
import cegsp_rq1_e17a_resume as resume

TASKS = stage1.TASKS
ARMS = tuple(e17.ARMS)
LABEL = dict(zip((*ARMS, "free128", "removal_sdc", "q0"),
                 ("QK-R128", "VO-R128", "MLP-R128", "Full-R128", "QK Free128", "QK Removal SDC256", "Q0")))
CONTRASTS = (("full_r128", "qk_r128"), ("vo_r128", "qk_r128"), ("mlp_r128", "qk_r128"),
             *((m, "removal_sdc") for m in ARMS),
             *((m, "q0") for m in (*ARMS, "free128", "removal_sdc")))


def compare(pairs, samples, rng):
    valid = [t for t in TASKS if all(t in samples[a] and t in samples[b] for a, b in pairs)]
    d = {t: np.mean([samples[a][t] - samples[b][t] for a, b in pairs], axis=0) for t in valid}
    if len(valid) != len(TASKS):
        stats = {}
        for t in valid:
            point, ci = stage1.bootstrap_mean_ci(d[t], rng)
            stats[t] = {"delta_pp": point, "ci95_pp": ci}
        return {"state_pairs_compared_then_baseline": pairs, "task_delta_b_minus_a": stats,
                "macro_delta_b_minus_a_pp": None, "macro_ci95_pp": None}
    fake = {"baseline": {t: np.zeros_like(d[t]) for t in TASKS}, "compared": d}
    result = stage1.paired_comparison("baseline", "compared", fake, rng)
    del result["a"], result["b"]
    return {"state_pairs_compared_then_baseline": pairs, **result}


def criterion(contrast, finite_every_window):
    stat = contrast["mean"]
    point = stat["macro_delta_b_minus_a_pp"]
    ci = stat["macro_ci95_pp"]
    available = [c["macro_delta_b_minus_a_pp"] for c in contrast["windows"].values()
                 if c["macro_delta_b_minus_a_pp"] is not None]
    wins = sum(x > 0 for x in available)
    practical = finite_every_window and point is not None and point >= 0.3 and wins >= 2
    return {"positive_windows": wins, "valid_macro_windows": len(available),
            "finite_original_precision": finite_every_window, "practical_threshold": practical,
            "confirmed_in_pilot": bool(practical and ci[0] > 0),
            "preliminary": bool(practical and ci[0] <= 0)}


def fmt(stat):
    if stat["macro_ci95_pp"] is None:
        return "N/A"
    lo, hi = stat["macro_ci95_pp"]
    return f"{stat['macro_delta_b_minus_a_pp']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def report(result, out):
    roles, accuracy, loss = result["roles"], result["accuracy"], result["nll"]
    lines = [
        "# E17-A · 模块级 Removal 编辑潜力",
        "",
        "Llama-2-7B/PT² 使用 E16-B 的冻结 Q0 和三个 WikiText-2 拟合窗口。QK、VO、MLP、Full 各自从 Q0 的 LM-CE 梯度生成每层 4 个 Removal，共 128 个。全部端点在下游评价前冻结。QK Free128 和 QK Removal SDC256 提供同窗性能参考。",
        "",
        f"12 个固定端点角色、{result['unique_states']} 个唯一评价状态。{result['task_attempts']} 个状态任务均有终态。其中 {result['task_rows']} 项有效，{result['failed_task_rows']} 项出现非有限候选得分。有效记录中复用 {result['reused_rows']} 项兼容缓存。",
        "",
        "## 逐窗准确率与留出 NLL",
        "",
        "| 窗口 | 方法 | PIQA | ARC-Easy | HellaSwag | WinoGrande | Macro | W2 NLL | C4 NLL |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    rows = [("—", "q0", roles["q0"])]
    rows += [(k, m, roles["windows"][k][m]) for k in e17.WINDOWS for m in (*ARMS, "free128", "removal_sdc")]
    for k, m, tag in rows:
        scores = [f"{accuracy[tag][t]:.3f}%" if accuracy[tag].get(t) is not None else "N/A"
                  for t in (*TASKS, "macro")]
        metrics = [f"{loss[tag][t]:.6f}" if loss[tag][t] is not None else "非有限" for t in ("w2", "c4")]
        lines.append(f"| {k} | {LABEL[m]} | " + " | ".join(scores + metrics) + " |")
    lines += ["", "PIQA、ARC-Easy 和 HellaSwag 使用 acc_norm。HellaSwag 为冻结 1,024 例。WinoGrande 使用 acc。Macro 对任务等权。N/A 表示缺少完整有限结果。",
              "", "## 固定窗口平均", "",
              "| 方法 | Macro | Δ vs Q0 (pp) | Δ W2 NLL | Δ C4 NLL |",
              "|---|---:|---:|---:|---:|"]
    for m, row in result["means_vs_q0"].items():
        def cell(key, spec):
            return format(row[key], spec) if row[key] is not None else "N/A"
        lines.append(f"| {LABEL[m]} | {cell('macro', '.3f')} | {cell('delta_macro_pp', '+.3f')} | "
                     f"{cell('delta_w2', '+.6f')} | {cell('delta_c4', '+.6f')} |")
    lines += ["", "## Macro 直接配对", "",
              "单位为百分点。按文档对齐两端点，各任务使用 5,000 次 bootstrap。固定窗口平均先对每道题平均三窗差值，再重采样文档。区间只反映这个固定窗口集合的文档抽样不确定性。", "",
              "| 差值 | pilot1 | pilot2 | pilot3 | 固定窗口平均 |", "|---|---:|---:|---:|---:|"]
    for a, b in CONTRASTS:
        cmp = result["comparisons"][f"{a}_minus_{b}"]
        values = [fmt(cmp["windows"][k]) for k in e17.WINDOWS] + [fmt(cmp["mean"])]
        lines.append(f"| {LABEL[a]} − {LABEL[b]} | " + " | ".join(values) + " |")
    lines += ["", "## 固定窗口平均逐任务配对", "",
              "| 差值 | PIQA | ARC-Easy | HellaSwag | WinoGrande |", "|---|---:|---:|---:|---:|"]
    for a, b in CONTRASTS[:7]:
        stats = result["comparisons"][f"{a}_minus_{b}"]["mean"]["task_delta_b_minus_a"]
        values = [f"{stats[t]['delta_pp']:+.3f} [{stats[t]['ci95_pp'][0]:+.3f}, {stats[t]['ci95_pp'][1]:+.3f}]"
                  if t in stats else "N/A" for t in TASKS]
        lines.append(f"| {LABEL[a]} − {LABEL[b]} | " + " | ".join(values) + " |")
    lines += ["", "## 模块分配与验证", "",
              "| 窗口 | 方法 | q | k | v | o | gate | up | down | 一阶预测增益 | 预测分数非正 | patch 字节 |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, window in result["endpoints"].items():
        for name in ARMS:
            row = window[name]
            module_values = [str(row["projection_counts"].get(k, 0)) for k in e17.PROJECTIONS]
            lines.append(f"| {key} | {LABEL[name]} | " + " | ".join(module_values) +
                         f" | {row['predicted_gain']:.6f} | {row['nonpositive_score_edits']} | {row['patch_bytes']} |")
    lines += ["", "224 个投影的 Q0 重载哈希通过核验。三窗 QK 的 128 和 256 前缀均匹配 E16-B。每个端点通过原生 FP16 写入及撤回验证。固定形状的 int8 码字、FP32 码本及 SSR 数组布局大小相同。表中是实际保存的稀疏补丁字节数，尚未验证生产编码器或推理 kernel。", "",
              "| 投影 | Q0 坐标 | 边态占用率 | 合法 Removal | 逐层 scale 中位数范围 |",
              "|---|---:|---:|---:|---:|"]
    for name, x in result["projection_summary"].items():
        lines.append(f"| {name} | {x['coordinates']:,} | {x['occupancy']:.2%} | {x['legal_removals']:,} | "
                     f"{x['layer_median_scale_range'][0]:.6g}–{x['layer_median_scale_range'][1]:.6g} |")
    lines += ["", "## 梯度开销", "",
              "| 窗口 | 投影梯度组 | 梯度遍历 | 反传微批 | 前向 token 合计 | 梯度生成耗时 (s) | 峰值 allocated / reserved (GiB) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for key, profiles in result["compute"].items():
        groups = "，".join("/".join(p["projections"]) for p in profiles)
        lines.append(f"| {key} | {groups} | {len(profiles)} | {sum(p['backwards'] for p in profiles)} | "
                     f"{sum(p['forward_tokens'] for p in profiles):,} | {sum(p['seconds'] for p in profiles):.2f} | "
                     f"{max(p['peak_allocated_gib'] for p in profiles):.2f} / {max(p['peak_reserved_gib'] for p in profiles):.2f} |")
    lines += ["", "## 预登记判断", ""]
    for k, d in result["gate"].items():
        c = result["comparisons"][f"{k}_minus_qk_r128"]["mean"]
        text = ("出现原生精度数值失败，未通过推进门槛" if not d["finite_original_precision"]
                else "达到推进门槛" if d["confirmed_in_pilot"]
                else "达到初步信号条件" if d["preliminary"] else "未达到实用收益门槛")
        lines.append(f"- {LABEL[k]} − QK-R128 为 {fmt(c)}（pp），"
                     f"{d['positive_windows']}/{d['valid_macro_windows']} 个可计算 Macro 的窗口为正，{text}。")
    if result["gate"]["full_r128"]["confirmed_in_pilot"]:
        lines += ["", "建议按冻结的 SDC 规则设计 E17-B 对照，并保留现在的固定预算端点。跨任务结论需要未参与开发的任务确认。"]
    elif any(result["gate"][k]["confirmed_in_pilot"] for k in ("vo_r128", "mlp_r128")):
        lines += ["", "个别模块臂有潜力。建议先检查 Full 的名额集中与代理损失迁移，暂缓启动 E17-B。"]
    elif any(g["preliminary"] for g in result["gate"].values()):
        lines += ["", "保留初步信号，暂缓 E17-B。在独立窗口确认该信号后再判断是否扩大。"]
    else:
        lines += ["", "建议暂停当前全投影 Removal 搜索，保留 QK 基线。结论限于这一个 Q0、128 个编辑、Removal-only 和三个拟合窗口。"]
    if result["nll_diagnostics"] or result["failed_task_rows"]:
        lines += ["", "## 原生 FP16 数值失败", "",
                  "按冻结端点继续独立评价。出现非有限输出的语料或任务没有被补零、删题或代换精度。W2/C4 的诊断统计按序列计数。", "",
                  "| 窗口 | 方法 | 非有限 W2 序列 | 非有限 C4 序列 | 失败的下游任务 |",
                  "|---|---|---:|---:|---|"]
        for key, mapping in roles["windows"].items():
            for method, tag in mapping.items():
                diag = result["nll_diagnostics"].get(tag, {})
                bad = [t for t, row in result["task_status"][tag].items() if row["status"] != "complete"]
                if diag or bad:
                    counts = [str(len(diag.get(c, {}).get("nonfinite_sequence_indices", []))) for c in ("w2", "c4")]
                    lines.append(f"| {key} | {LABEL[method]} | {' | '.join(counts)} | {', '.join(bad) or '—'} |")
        lines += ["", "首个非有限模块、logits 诊断和失败序号见 `language_nll_diagnostics.json`。"]
    lines += ["", "逐窗逐任务配对区间、端点哈希和完整运行配置见 `e17a_analysis.json`。",
              "稀疏补丁、逐题记录、投影审计与 GPU 日志保存在同一目录。"]
    (out / "RESULTS_E17A_20261130.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    manifest_path = out / "e17a_frozen_endpoints.json"
    manifest = e16.read_json(manifest_path)
    roles = e16.read_json(out / "evaluation_roles.json")
    docs_path = args.source / "dev_task_doc_ids.json"
    if (manifest["status"] != "frozen" or set(manifest["windows"]) != set(e17.WINDOWS)
            or roles["q0"] != manifest["provenance"]["q0"]
            or e16.SHA(docs_path) != manifest["provenance"]["doc_ids_sha256"]
            or e16.SHA(args.source / "e16a_selector_scores.json") != manifest["provenance"]["e16a_selector_sha256"]):
        raise RuntimeError("evidence provenance mismatch")
    docs = e16.read_json(docs_path)
    q0 = roles["q0"]
    patch_dir = out / "patches"
    patch_dir.mkdir(exist_ok=True)
    endpoints, compute = {}, {}
    for key in e17.WINDOWS:
        path = out / f"{key}_endpoints.json"
        if e16.SHA(path) != manifest["windows"][key]:
            raise RuntimeError(f"endpoint bundle changed: {key}")
        bundle = e16.read_json(path)
        if not all(bundle["qk_e16b_parity"].values()):
            raise RuntimeError(f"QK parity was not established: {key}")
        endpoints[key], compute[key] = bundle["endpoints"], bundle["profiles"]
        for m, row in endpoints[key].items():
            tag, actions = row["tag"], row["actions"]
            if (tag != roles["windows"][key][m] or e16.e09.state_id(q0, actions) != tag
                    or Counter(a[0] for a in actions) != Counter({l: 4 for l in range(32)})
                    or any(a[1] not in e17.ARMS[m] or a[4] not in (-1, 1) or a[5] != 0 for a in actions)):
                raise RuntimeError(f"invalid patch identity {key}/{m}")
            patch_file = patch_dir / (tag + ".json")
            content = {"q0": q0, "state_hash": tag, "actions": sorted(a[:6] for a in actions)}
            patch_file.write_text(json.dumps(content, separators=(",", ":")) + "\n")
            row.update(patch_bytes=patch_file.stat().st_size, patch_sha256=e16.SHA(patch_file))

    projection_summary = {}
    module_rows = e16.read_json(out / "projection_audit.json")["modules"]
    for name in e17.PROJECTIONS:
        rows = [r for key, r in module_rows.items() if key.endswith("." + name)]
        if len(rows) != 32:
            raise RuntimeError(f"projection audit incomplete for {name}")
        n = sum(r["coordinates"] for r in rows)
        m = [r["scale_percentiles_0_50_100"][1] for r in rows]
        projection_summary[name] = {"coordinates": n, "occupancy": sum(r["occupied"] for r in rows) / n,
                                    "legal_removals": sum(r["legal_removals"] for r in rows),
                                    "layer_median_scale_range": [min(m), max(m)]}
    tags = {q0} | {tag for d in roles["windows"].values() for tag in d.values()}
    nll = e16.read_json(out / "language_nll.json")
    status = e16.read_json(out / "evaluation_status.json")
    diagnostics = e16.read_json(out / "language_nll_diagnostics.json")
    if set(nll) != tags or set(status) != tags:
        raise RuntimeError("held-out NLL or task outcome coverage incomplete")
    samples, accuracy, reused, valid_rows = {}, {}, 0, 0
    for tag in sorted(tags):
        rows, _ = stage1.load_progress(out / "downstream" / (tag + ".jsonl.gz"), docs)
        task_status = status[tag]
        if (set(task_status) != set(TASKS) or any(
                row["status"] not in ("complete", "nonfinite_loglikelihood")
                for row in task_status.values())):
            raise RuntimeError(f"invalid terminal task status {tag}")
        finite = [t for t in TASKS if task_status[t]["status"] == "complete"]
        if set(rows) != {(tag, t) for t in finite}:
            raise RuntimeError(f"downstream task coverage incomplete: {tag}")
        for corpus in ("w2", "c4"):
            if (nll[tag][corpus] is None) != bool(diagnostics.get(tag, {}).get(corpus)):
                raise RuntimeError(f"nonfinite sequence diagnostic mismatch {tag}/{corpus}")
        valid_rows += len(rows)
        reused += sum(r["source"].endswith("_compatible_cache") for r in rows.values())
        samples[tag] = {t: np.asarray(rows[tag, t]["scores"], dtype=np.float64) for t in finite}
        task_acc = {t: float(samples[tag][t].mean() * 100) for t in finite}
        accuracy[tag] = {**task_acc, "macro": float(np.mean(list(task_acc.values()))) if len(finite) == len(TASKS) else None}
    comparisons, means = {}, {}
    rng = np.random.default_rng(stage1.BOOTSTRAP_SEED)
    for a, b in CONTRASTS:
        pairs = {}
        for k, d in roles["windows"].items():
            pairs[k] = (d[a], q0 if b == "q0" else d[b])
        comparisons[f"{a}_minus_{b}"] = {
            "mean": compare(list(pairs.values()), samples, rng),
            "windows": {key: compare([pair], samples, rng) for key, pair in pairs.items()},
        }
    for name in (*ARMS, "free128", "removal_sdc"):
        ts = [roles["windows"][k][name] for k in e17.WINDOWS]
        acc = [accuracy[t]["macro"] for t in ts]
        macro = float(np.mean(acc)) if all(v is not None for v in acc) else None
        means[name] = {
            "macro": macro, "delta_macro_pp": macro - accuracy[q0]["macro"] if macro is not None else None,
            **{f"delta_{s}": float(np.mean([nll[t][s] for t in ts])) - nll[q0][s]
               if nll[q0][s] is not None and all(nll[t][s] is not None for t in ts) else None
               for s in ("w2", "c4")},
        }

    def finite_arm(m):
        return all(accuracy[tag]["macro"] is not None and all(v is not None for v in nll[tag].values())
                   for d in roles["windows"].values() for tag in (d[m], d["qk_r128"]))

    result = {"status": "complete", "frozen_sha256": e16.SHA(manifest_path), "roles": roles,
              "unique_states": len(tags), "task_attempts": len(tags)*len(TASKS), "task_rows": valid_rows,
              "failed_task_rows": len(tags)*len(TASKS) - valid_rows, "reused_rows": reused,
              "numeric_evaluation_protocol": resume.PROTOCOL,
              "nll_diagnostics": diagnostics, "task_status": status,
              "accuracy": accuracy, "nll": nll, "means_vs_q0": means, "comparisons": comparisons,
              "endpoints": endpoints, "compute": compute, "projection_summary": projection_summary,
              "gate": {m: criterion(comparisons[f"{m}_minus_qk_r128"], finite_arm(m))
                       for m in ("full_r128", "vo_r128", "mlp_r128")}}
    e16.atomic_json(out / "e17a_analysis.json", result)
    report(result, out)
    print(result["gate"], flush=True)


if __name__ == "__main__":
    main()
