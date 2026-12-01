#!/usr/bin/env python3
"""E16-A Stage 1: frozen selector Top-1 effectiveness with cache reuse.

This runner reads immutable E16 candidate and selector ledgers, evaluates only
the frozen Top-1 endpoints and named baselines, and writes to stage1/. It never
edits the 304/304 selector file or the existing full-pool downstream ledger.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

TASKS = ("piqa", "arc_easy", "hellaswag", "winogrande")
TASK_METRIC = {"piqa": "acc_norm", "arc_easy": "acc_norm",
               "hellaswag": "acc_norm", "winogrande": "acc"}
TASK_COUNTS = {"piqa": 1838, "arc_easy": 2376, "hellaswag": 1024, "winogrande": 1267}
EXPECTED_TOP1 = {
    "nll": "83f76c6ab09dd416c09219f075fd830f84023b4986b745b6f012e6a120b8137d",
    "capability": "6cc8a1dc44a3e2f0aff272b8aa50aa32048d6522581c78f213d7dac0be36fc4e",
}
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261129
DOC_IDS = None


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def append_jsonl_gz(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8", compresslevel=2) as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_jsonl_gz(path: Path):
    if not path.is_file():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha_json(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def parse_sample_cache(path: Path):
    by_task = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not isinstance(row, list) or len(row) != 3:
                raise ValueError(f"unexpected historical task-cache row in {path}")
            task, key, score = row
            by_task[str(task)].append((str(key), float(score)))
    return by_task


def collect_q0_aliases(root: Path, q0_tag: str):
    aliases = {q0_tag}
    sources = [
        root / "RQ1-E09-LLAMA-PT2-20261127-42143/frozen_decisions.json",
        root / "RQ1-E10-SDCX-20261127-42143/llama/frozen_decisions.json",
        root / "RQ1-E11-E12-LLAMA-PT2-20261127-42143/frozen_oracle_decisions.json",
        root / "RQ1-E14C-LLAMA-PT2-20261127-42143/frozen_decisions.json",
        root / "RQ1-E15-LLAMA-PT2-42151/original/frozen_decisions.json",
        root / "RQ1-E15-LLAMA-PT2-42151/new/frozen_decisions.json",
    ]
    for path in sources:
        if not path.is_file():
            continue
        data = json.loads(path.read_text())
        for field in ("states", "state_actions"):
            states = data.get(field, {})
            if not isinstance(states, dict):
                continue
            for tag, value in states.items():
                actions = value.get("actions", []) if isinstance(value, dict) else value
                if isinstance(actions, list) and not actions:
                    aliases.add(str(tag))
    return aliases


def build_endpoints(root: Path, out: Path, ctx, e16):
    pool_path = out / "candidate_pool.json"
    selector_path = out / "e16a_selector_scores.json"
    pool_manifest = json.loads((out / "candidate_pool_manifest.json").read_text())
    pool = json.loads(pool_path.read_text())
    selector_scores = json.loads(selector_path.read_text())
    pool_sha, selector_sha = e16.SHA(pool_path), e16.SHA(selector_path)
    if pool_manifest.get("pool_sha256") != pool_sha:
        raise RuntimeError("candidate pool hash does not match its frozen manifest")
    if pool_manifest.get("candidate_count") != 304 or len(selector_scores) != 304:
        raise RuntimeError("Stage 1 requires the untouched 304/304 selector ledger")
    if pool.get("candidate_count") != 304:
        raise RuntimeError("frozen candidate pool is not the expected 304-state pool")
    for tag, state in pool["states"].items():
        rebuilt = e16.canonical_state_tag(ctx.book, [tuple(a) for a in state["actions"]])
        if rebuilt != tag:
            raise RuntimeError(f"candidate state hash mismatch: {tag} -> {rebuilt}")

    tags = list(pool["state_order"])
    nll_tag = min(tags, key=lambda t: (float(selector_scores[t]["lm_nll"]),
                                       len(pool["states"][t]["actions"]), t))
    cap_tag = min(tags, key=lambda t: (float(selector_scores[t]["cap_ce"]),
                                       len(pool["states"][t]["actions"]), t))
    if (nll_tag, cap_tag) != (EXPECTED_TOP1["nll"], EXPECTED_TOP1["capability"]):
        raise RuntimeError(f"frozen Top-1 mismatch: NLL={nll_tag}, Capability={cap_tag}")

    e10_path = root / "RQ1-E10-SDCX-20261127-42143/llama/frozen_decisions.json"
    e15_paths = {
        "original": root / "RQ1-E15-LLAMA-PT2-42151/original/frozen_decisions.json",
        "new": root / "RQ1-E15-LLAMA-PT2-42151/new/frozen_decisions.json",
    }
    e10_dec = json.loads(e10_path.read_text())
    cpsr_by_fit = {int(fit): row["policies"]["c_cpsr_sdc"]["selected"]
                   for fit, row in e10_dec["fits"].items()}
    free_by_fit, removal_by_fit = {}, {}
    for cohort, path in e15_paths.items():
        dec = json.loads(path.read_text())
        if dec.get("q0") != pool.get("q0"):
            raise RuntimeError(f"E15 baseline Q0 differs from E16: {cohort}")
        for fit, row in dec["fits"].items():
            fit = int(fit)
            free_by_fit[fit] = row["methods"]["free_sdc"]["tag"]
            removal_by_fit[fit] = row["methods"]["removal_sdc"]["tag"]

    roles = defaultdict(list)
    roles[nll_tag].append("NLL Selector Top-1")
    roles[cap_tag].append("Capability Selector Top-1")
    q0_tag = str(pool["q0"])
    roles[q0_tag].append("Q0")
    for fit, tag in cpsr_by_fit.items():
        roles[tag].append(f"TernRefine/CPSR fit {fit}")
    for fit, tag in free_by_fit.items():
        roles[tag].append(f"Free SDC fit {fit}")
    for fit, tag in removal_by_fit.items():
        roles[tag].append(f"Removal SDC fit {fit}")
    for tag in roles:
        if tag not in pool["states"] or tag not in ctx.book.states:
            raise RuntimeError(f"endpoint is missing from frozen candidate state book: {tag}")

    endpoints = {}
    for tag, tag_roles in sorted(roles.items()):
        score = selector_scores.get(tag, {})
        state = pool["states"][tag]
        endpoints[tag] = {
            "tag": tag, "roles": sorted(tag_roles), "edits": len(state["actions"]),
            "sources": state["sources"], "fit_ids": state["fit_ids"],
            "selector_lm_nll": score.get("lm_nll"), "selector_cap_ce": score.get("cap_ce"),
        }
    window_map = {}
    for fit in (0, 17, 33, 49, 65, 81):
        window_map[str(fit)] = {
            "ternrefine_cpsr": cpsr_by_fit.get(fit),
            "free_sdc": free_by_fit.get(fit),
            "removal_sdc": removal_by_fit.get(fit),
        }
    selection = {
        "status": "frozen_before_stage1_downstream",
        "date": "2026-11-30",
        "candidate_pool_sha256": pool_sha,
        "selector_scores_sha256": selector_sha,
        "selector_candidate_count": 304,
        "tie_rule": "(selector_score, edit_count, state_hash)",
        "selector_top1": {
            "nll": {"tag": nll_tag, "score": selector_scores[nll_tag]["lm_nll"],
                    "edits": endpoints[nll_tag]["edits"]},
            "capability": {"tag": cap_tag, "score": selector_scores[cap_tag]["cap_ce"],
                           "edits": endpoints[cap_tag]["edits"]},
        },
        "q0": {"tag": q0_tag, "checkpoint_sha256": q0_tag},
        "window_baselines": window_map,
        "baseline_coverage": {
            "ternrefine_cpsr": "E10-C c_cpsr_sdc frozen endpoints for fit 0/17/33 only; no same-protocol frozen endpoint in fits 49/65/81",
            "free_sdc": "E15 frozen endpoints for fits 0/17/33/49/65/81",
            "removal_sdc": "E15 frozen endpoints for fits 0/17/33/49/65/81",
        },
        "endpoints": endpoints,
    }
    frozen_path = out / "stage1" / "stage1_selection.json"
    frozen_text = json.dumps(selection, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    if frozen_path.exists() and frozen_path.read_text() != frozen_text:
        raise RuntimeError("existing Stage 1 selection differs; refusing to overwrite")
    if not frozen_path.exists():
        write_json(frozen_path, selection)
    return pool, selector_scores, selection, endpoints, q0_tag


def load_progress(path: Path, doc_ids):
    expected_hash = {task: sha_json(keys) for task, keys in doc_ids.items()}
    data = {}
    for row in read_jsonl_gz(path):
        tag, task = row["tag"], row["task"]
        if task not in TASKS or row.get("doc_ids_sha256") != expected_hash[task]:
            raise RuntimeError(f"invalid resumed Stage 1 task row: {tag}/{task}")
        if row.get("metric") != TASK_METRIC[task] or len(row["scores"]) != TASK_COUNTS[task]:
            raise RuntimeError(f"invalid Stage 1 metric or sample count: {tag}/{task}")
        key = (tag, task)
        if key in data and data[key]["scores"] != row["scores"]:
            raise RuntimeError(f"duplicate Stage 1 rows disagree: {tag}/{task}")
        data[key] = row
    return data, expected_hash


def add_task_row(progress_path, progress, expected_hash, tag, task, scores, source, cache_path=None):
    scores = [float(x) for x in scores]
    if (len(scores) != TASK_COUNTS[task] or
            any(not math.isfinite(x) or x not in (0.0, 1.0) for x in scores)):
        raise RuntimeError(f"invalid accuracy samples for {tag}/{task}")
    key = (tag, task)
    row = {"tag": tag, "task": task, "metric": TASK_METRIC[task],
           "scores": scores, "doc_ids_sha256": expected_hash[task],
           "source": source, "cache_path": cache_path}
    old = progress.get(key)
    if old is not None:
        if old["scores"] != scores:
            raise RuntimeError(f"existing Stage 1 scores differ for {tag}/{task}")
        return False
    append_jsonl_gz(progress_path, row)
    progress[key] = row
    return True


def import_existing_dev_ledger(out, endpoint_tags, progress_path, progress, expected_hash):
    ledger, id_path = out / "dev_task_scores.jsonl.gz", out / "dev_task_doc_ids.json"
    if not ledger.is_file() or not id_path.is_file():
        return
    doc_ids = json.loads(id_path.read_text())
    for row in read_jsonl_gz(ledger):
        tag = row.get("tag")
        if tag not in endpoint_tags:
            continue
        for task in TASKS:
            if sha_json(doc_ids[task]) == expected_hash[task]:
                add_task_row(progress_path, progress, expected_hash, tag, task,
                             row["scores"][task], "existing_E16_dev_ledger", str(ledger))


def import_historical_caches(root, endpoint_tags, q0_tag, aliases,
                             progress_path, progress, expected_hash):
    filename_tags = set(endpoint_tags)
    filename_tags.update(aliases)
    paths_by_filename_tag = defaultdict(list)
    for tag in filename_tags:
        paths_by_filename_tag[tag] = list(root.rglob(f"state_{tag}_samples.jsonl.gz"))
    for endpoint_tag in endpoint_tags:
        scan_tags = {endpoint_tag}
        if endpoint_tag == q0_tag:
            scan_tags.update(aliases)
        per_task = defaultdict(list)
        for file_tag in scan_tags:
            for path in paths_by_filename_tag.get(file_tag, []):
                try:
                    parsed = parse_sample_cache(path)
                except Exception as exc:
                    print(f"CACHE_REJECT malformed {path}: {exc}", flush=True)
                    continue
                for task in TASKS:
                    if task not in parsed:
                        continue
                    pairs = parsed[task]
                    keys, values = [x[0] for x in pairs], [x[1] for x in pairs]
                    if keys != DOC_IDS[task] or len(values) != TASK_COUNTS[task]:
                        continue
                    if any(v not in (0.0, 1.0) for v in values):
                        continue
                    per_task[task].append((values, str(path), file_tag))
        for task, options in per_task.items():
            values0 = options[0][0]
            if any(values != values0 for values, _, _ in options[1:]):
                print(f"CACHE_REJECT conflicting duplicate caches {endpoint_tag}/{task}", flush=True)
                continue
            chosen = min(options, key=lambda x: x[1])
            is_alias = endpoint_tag == q0_tag and chosen[2] != q0_tag
            source = "existing_Q0_alias_sample_cache" if is_alias else "existing_state_sample_cache"
            add_task_row(progress_path, progress, expected_hash, endpoint_tag, task,
                         values0, source, chosen[1])


def score_missing_tasks(ctx, lm, tag, missing, e16, progress_path, progress, expected_hash):
    import lm_eval
    orig = e16.orig
    common = dict(model=lm, num_fewshot=0, bootstrap_iters=0, log_samples=True,
                  random_seed=orig.SEED, numpy_random_seed=orig.SEED,
                  torch_random_seed=orig.SEED, fewshot_random_seed=orig.SEED)
    regular = [t for t in ("piqa", "arc_easy", "winogrande") if t in missing]
    with ctx.book.applied(tag):
        if regular:
            raw = lm_eval.simple_evaluate(tasks=regular, **common)
            for task in regular:
                keys, values = e16.task_sample_values(raw, task, TASK_METRIC[task])
                if keys != DOC_IDS[task]:
                    raise RuntimeError(f"new evaluation document IDs differ from frozen E16 for {task}")
                add_task_row(progress_path, progress, expected_hash, tag, task, values,
                             "new_E16_protocol_evaluation")
                print(f"E16 Stage 1 completed {tag[:12]} {task} ({len(values)})", flush=True)
        if "hellaswag" in missing:
            raw = lm_eval.simple_evaluate(tasks=["hellaswag"], limit=1024, **common)
            keys, values = e16.task_sample_values(raw, "hellaswag", TASK_METRIC["hellaswag"])
            if keys != DOC_IDS["hellaswag"]:
                raise RuntimeError("new HellaSwag IDs differ from E16's frozen 1,024-example subset")
            add_task_row(progress_path, progress, expected_hash, tag, "hellaswag", values,
                         "new_E16_protocol_evaluation")
            print(f"E16 Stage 1 completed {tag[:12]} hellaswag ({len(values)})", flush=True)


def bootstrap_mean_ci(delta, rng, replicates=BOOTSTRAP_REPLICATES, chunk=64):
    delta = np.asarray(delta, dtype=np.float64)
    if delta.ndim != 1 or len(delta) == 0:
        raise ValueError("paired bootstrap requires a non-empty 1D difference")
    boot = np.empty(replicates, dtype=np.float64)
    n = len(delta)
    for start in range(0, replicates, chunk):
        count = min(chunk, replicates - start)
        idx = rng.integers(0, n, size=(count, n))
        boot[start:start + count] = delta[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(delta.mean() * 100), [float(lo * 100), float(hi * 100)]


def paired_comparison(tag_a, tag_b, data, rng):
    task_delta, task_boot = {}, {}
    for task in TASKS:
        a, b = np.asarray(data[tag_a][task], dtype=np.float64), np.asarray(data[tag_b][task], dtype=np.float64)
        if a.shape != b.shape or len(a) != TASK_COUNTS[task]:
            raise RuntimeError(f"paired arrays do not align for {task}: {tag_a}/{tag_b}")
        point, ci = bootstrap_mean_ci(b - a, rng)
        task_delta[task] = {"delta_pp": point, "ci95_pp": ci}
    macro_boot = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    per_task_boot = np.empty((BOOTSTRAP_REPLICATES, len(TASKS)), dtype=np.float64)
    for j, task in enumerate(TASKS):
        d = np.asarray(data[tag_b][task], dtype=np.float64) - np.asarray(data[tag_a][task], dtype=np.float64)
        for start in range(0, BOOTSTRAP_REPLICATES, 64):
            count = min(64, BOOTSTRAP_REPLICATES - start)
            idx = rng.integers(0, len(d), size=(count, len(d)))
            per_task_boot[start:start + count, j] = d[idx].mean(axis=1)
    macro_boot[:] = per_task_boot.mean(axis=1) * 100
    macro_point = float(np.mean([np.mean(np.asarray(data[tag_b][t]) - np.asarray(data[tag_a][t]))
                                 for t in TASKS]) * 100)
    ci = np.percentile(macro_boot, [2.5, 97.5]).tolist()
    return {"a": tag_a, "b": tag_b, "task_delta_b_minus_a": task_delta,
            "macro_delta_b_minus_a_pp": macro_point, "macro_ci95_pp": [float(x) for x in ci],
            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED}


def compare_against_windows(source_tag, fit_tags, data, rng):
    per_window, diffs = {}, {task: [] for task in TASKS}
    for fit, baseline_tag in sorted(fit_tags.items()):
        per_window[str(fit)] = paired_comparison(baseline_tag, source_tag, data, rng)
        for task in TASKS:
            diffs[task].append(np.asarray(data[source_tag][task], dtype=np.float64) -
                               np.asarray(data[baseline_tag][task], dtype=np.float64))
    averaged = {task: np.mean(np.stack(parts), axis=0) for task, parts in diffs.items()}
    a, b = "__fixed_window_baseline", "__capability_selector"
    fake = {a: {t: np.zeros(TASK_COUNTS[t]) for t in TASKS}, b: averaged}
    overall = paired_comparison(a, b, fake, rng)
    overall["interpretation"] = "mean difference over fixed fit windows; bootstrap resamples documents, not windows"
    return {"per_window": per_window, "fixed_window_average": overall}


def research_judgment(comparisons):
    cap_nll = comparisons["capability_vs_nll"]["macro_delta_b_minus_a_pp"]
    cap_nll_ci = comparisons["capability_vs_nll"]["macro_ci95_pp"]
    cap_rem = comparisons["capability_vs_removal_sdc"]["fixed_window_average"]
    rem, rem_ci = cap_rem["macro_delta_b_minus_a_pp"], cap_rem["macro_ci95_pp"]
    windows = [x["macro_delta_b_minus_a_pp"]
               for x in comparisons["capability_vs_removal_sdc"]["per_window"].values()]
    positive_windows = sum(x > 0 for x in windows)
    if cap_nll > 0 and cap_nll_ci[0] > 0 and rem > 0 and rem_ci[0] > 0 and positive_windows >= 5:
        return ("Stage 1 支持 Capability Selector Top-1 在固定测试窗口上稳定优于 NLL Top-1，且相对 Removal SDC 有一致正向收益。"
                "建议进入 E16-B；Stage 2 仍应单独立项并预注册。")
    if cap_nll > 0 and cap_nll_ci[0] > 0 and rem > 0 and positive_windows >= 4:
        return ("Stage 1 显示 Capability Selector 相对 NLL Selector 有可辨识优势，且相对 Removal SDC 的窗口方向多数为正，但跨窗口证据不足以确认稳定收益。"
                "值得进入 E16-B 的受控目标验证；不建议启动 Stage 2/Top-K 或全池 Oracle。")
    if cap_nll <= 0 or cap_nll_ci[1] <= 0:
        if rem_ci[1] < 0:
            return (f"Capability Selector Top-1 低于 NLL Top-1（{cap_nll:+.3f} pp，95% CI "
                    f"[{cap_nll_ci[0]:+.3f}, {cap_nll_ci[1]:+.3f}]），也低于六窗口平均 Removal SDC "
                    f"（{rem:+.3f} pp，95% CI [{rem_ci[0]:+.3f}, {rem_ci[1]:+.3f}]）。"
                    "不建议继续 E16-A 的 Top-K/Oracle，也不建议按当前宽范围直接进入 E16-B；若能力目标有独立机制价值，应先另行收窄并预注册一个验证实验。")
        return ("Stage 1 未显示 Capability Selector Top-1 稳定优于 NLL Top-1。当前不建议扩大 E16-A 候选分析；"
                "E16-B 可独立检验机制，但应把能力选择优势列为待验证假设。")
    if rem <= 0 or rem_ci[1] <= 0:
        return ("Capability Selector 相对 NLL Selector 有正向证据，但未优于 Removal SDC 或配对区间仍包含零。"
                "建议暂停扩大 E16-A；如开展 E16-B，应将是否超过 Removal SDC 设为明确门槛。")
    return ("点估计方向有利，但配对区间仍跨零或窗口不一致。暂不启动 Stage 2 与全池 Oracle；"
            "如开展 E16-B，应按其预注册机制问题独立验证，不用本次测试结果重选候选。")


def render_report(path: Path, analysis):
    lines = [
        "# E16-A Stage 1：Selector Effectiveness 结果", "",
        f"**日期：** {analysis['date']}  ",
        f"**状态：** {analysis['status']}  ",
        f"**评价端点：** {analysis['endpoint_count']} 个唯一模型状态，按 E16 状态哈希去重  ",
        f"**新补评价：** {analysis['newly_evaluated_task_count']} 个状态×任务单元；其余使用逐题 ID 完全匹配的缓存  ",
        "**协议：** PIQA、ARC-Easy、HellaSwag（前 1,024）、WinoGrande；零样本；四任务等权宏平均；直接配对文档 bootstrap 5,000 次。", "",
        "## 冻结选择结果", "",
        "| 选择器 | 状态哈希 | 编辑数 | 冻结选择分数 | 四任务 Macro Accuracy |",
        "|---|---|---:|---:|---:|",
    ]
    selected = analysis["selector_top1"]
    for name in ("nll", "capability"):
        row = selected[name]
        macro = analysis["endpoint_accuracy"][row["tag"]]["macro_accuracy"]
        lines.append(f"| {row['label']} | {row['tag']} | {row['edits']} | {row['score']:.6f} | {macro:.3f}% |")
    lines.extend(["", "## 唯一状态逐任务准确率", "",
                  "| 角色 / 窗口 | 状态哈希 | PIQA | ARC-Easy | HellaSwag | WinoGrande | Macro |",
                  "|---|---|---:|---:|---:|---:|---:|"])
    for tag, row in analysis["endpoint_accuracy"].items():
        role = ", ".join(analysis["endpoints"][tag]["roles"])
        lines.append("| {} | {} | {} | {} | {} | {} | {:.3f}% |".format(
            role, tag, *(f"{row['task_accuracy'][t]:.3f}%" for t in TASKS), row["macro_accuracy"]))
    lines.extend(["", "## Capability Selector Top-1 对 NLL Selector Top-1", "",
                  "差值为 Capability − NLL；区间来自相同文档上的直接配对重采样。", "",
                  "| 任务 | Δ Accuracy (pp) | 95% CI (pp) |", "|---|---:|---:|"])
    cmp = analysis["comparisons"]["capability_vs_nll"]
    for task in TASKS:
        r = cmp["task_delta_b_minus_a"][task]
        lines.append(f"| {task} | {r['delta_pp']:+.3f} | [{r['ci95_pp'][0]:+.3f}, {r['ci95_pp'][1]:+.3f}] |")
    lines.append(f"| Macro | {cmp['macro_delta_b_minus_a_pp']:+.3f} | [{cmp['macro_ci95_pp'][0]:+.3f}, {cmp['macro_ci95_pp'][1]:+.3f}] |")
    lines.extend(["", "## Capability Selector Top-1 对各窗口 Removal SDC", "",
                  "差值为 Capability Top-1 − 同窗口 Removal SDC；六个拟合窗口是固定实验窗口。", "",
                  "| Fit | PIQA Δpp | ARC-Easy Δpp | HellaSwag Δpp | WinoGrande Δpp | Macro Δpp [95% CI] |",
                  "|---:|---:|---:|---:|---:|---:|"])
    removal = analysis["comparisons"]["capability_vs_removal_sdc"]
    for fit, result in removal["per_window"].items():
        vals = [result["task_delta_b_minus_a"][t]["delta_pp"] for t in TASKS]
        lines.append("| {} | {} | {} | {} | {} | {:+.3f} [{:+.3f}, {:+.3f}] |".format(
            fit, *(f"{x:+.3f}" for x in vals), result["macro_delta_b_minus_a_pp"],
            result["macro_ci95_pp"][0], result["macro_ci95_pp"][1]))
    avg = removal["fixed_window_average"]
    vals = [avg["task_delta_b_minus_a"][t]["delta_pp"] for t in TASKS]
    lines.append("| 固定窗口平均 | {} | {} | {} | {} | {:+.3f} [{:+.3f}, {:+.3f}] |".format(
        *(f"{x:+.3f}" for x in vals), avg["macro_delta_b_minus_a_pp"],
        avg["macro_ci95_pp"][0], avg["macro_ci95_pp"][1]))
    lines.extend(["", "## 每窗口冻结基线 Macro Accuracy", "",
                  "| Fit | TernRefine/CPSR | Free SDC | Removal SDC |", "|---:|---:|---:|---:|"])
    for fit, row in analysis["window_accuracy"].items():
        vals = []
        for name in ("ternrefine_cpsr", "free_sdc", "removal_sdc"):
            tag = row.get(name)
            vals.append("—" if tag is None else f"{analysis['endpoint_accuracy'][tag]['macro_accuracy']:.3f}%")
        lines.append(f"| {fit} | {vals[0]} | {vals[1]} | {vals[2]} |")
    lines.extend(["", "## 协议范围与解释", "",
                  "- 下游结果只评价已冻结的 Top-1，没有用于重选候选或调整 Selector。",
                  "- 最终报告已修正初稿中 Capability−Removal 汇总差值方向；逐题评分未改，修正过程见 STAGE1_ANALYSIS_CORRECTION_20261130.md。",
                  "- TernRefine/CPSR 使用 E10-C 冻结的 c_cpsr_sdc 端点，仅覆盖 fit 0/17/33；新窗口没有同协议冻结端点。",
                  "- Stage 2（Top-K、分歧、分层候选）与 Stage 3（304 候选完整 Oracle）未启动。暂停前完成的 3 个候选下游状态只是保留记录，不构成 Oracle 分析。",
                  "- 95% 区间表示固定窗口下的文档重采样不确定性；固定窗口平均区间不代表跨 seed 方差。", "",
                  "## 研究判断", "", analysis["research_judgment"], "",
                  "## 可复现文件", "",
                  "- 冻结端点与角色：stage1_selection.json",
                  "- 逐任务分数与缓存来源：stage1_task_scores.jsonl.gz",
                  "- 结构化汇总：stage1_analysis.json",
                  "- 运行日志：stage1.log",
                  "- 暂停前的全候选日志、续跑脚本与 304/304 选择器结果均保留在 E16-A 根目录。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stage = args.out / "stage1"
    stage.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    sys.path.insert(0, str(args.out))
    import cegsp_rq1_e16_objective as e16
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    started = time.time()
    print("E16 Stage 1 loading frozen Llama-2-7B PT2 state", flush=True)
    ctx = e16.e10.load_llama(args.root, args.out)
    pool, selector_scores, selection, endpoints, q0_tag = build_endpoints(args.root, args.out, ctx, e16)

    global DOC_IDS
    DOC_IDS = json.loads((args.out / "dev_task_doc_ids.json").read_text())
    if set(DOC_IDS) != set(TASKS):
        raise RuntimeError("E16 document ID manifest has unexpected tasks")
    for task in TASKS:
        if len(DOC_IDS[task]) != TASK_COUNTS[task] or len(set(DOC_IDS[task])) != TASK_COUNTS[task]:
            raise RuntimeError(f"E16 document IDs have wrong count or duplicates for {task}")
    stage_ids = stage / "stage1_task_doc_ids.json"
    if stage_ids.exists() and json.loads(stage_ids.read_text()) != DOC_IDS:
        raise RuntimeError("Stage 1 document IDs differ from frozen E16 IDs")
    if not stage_ids.exists():
        write_json(stage_ids, DOC_IDS)

    progress_path = stage / "stage1_task_scores.jsonl.gz"
    progress, expected_hash = load_progress(progress_path, DOC_IDS)
    endpoint_tags = set(endpoints)
    import_existing_dev_ledger(args.out, endpoint_tags, progress_path, progress, expected_hash)
    aliases = collect_q0_aliases(args.root, q0_tag)
    import_historical_caches(args.root, endpoint_tags, q0_tag, aliases,
                             progress_path, progress, expected_hash)

    def save_status(status):
        task_status = {tag: {task: ("complete" if (tag, task) in progress else "missing") for task in TASKS}
                       for tag in endpoints}
        write_json(stage / "stage1_progress.json", {
            "status": status, "updated_unix": time.time(),
            "selection_sha256": e16.SHA(stage / "stage1_selection.json"),
            "selector_scores_sha256": e16.SHA(args.out / "e16a_selector_scores.json"),
            "completed_state_task_rows": len(progress),
            "total_state_task_rows": len(endpoints) * len(TASKS),
            "task_status": task_status,
        })
    save_status("in_progress")
    missing_total = sum(1 for tag in endpoints for task in TASKS if (tag, task) not in progress)
    print(f"E16 Stage 1 endpoints={len(endpoints)} reused={len(progress)} missing={missing_total}", flush=True)
    if missing_total:
        e16.orig.downstream.patch_lm_eval_text_only_imports()
        from lm_eval.models.huggingface import HFLM
        lm = HFLM(pretrained=ctx.model, tokenizer=ctx.tokenizer, batch_size=8,
                  max_length=2048, add_bos_token=False)
        for i, tag in enumerate(sorted(endpoints), 1):
            missing = [task for task in TASKS if (tag, task) not in progress]
            if not missing:
                continue
            print(f"E16 Stage 1 state {i}/{len(endpoints)} {tag} missing={','.join(missing)}", flush=True)
            score_missing_tasks(ctx, lm, tag, missing, e16, progress_path, progress, expected_hash)
            save_status("in_progress")

    if any((tag, task) not in progress for tag in endpoints for task in TASKS):
        raise RuntimeError("Stage 1 cannot analyze incomplete endpoint-task rows")
    data = {tag: {task: progress[(tag, task)]["scores"] for task in TASKS} for tag in endpoints}
    task_sources = {tag: {task: {"source": progress[(tag, task)]["source"],
                                 "cache_path": progress[(tag, task)].get("cache_path")}
                         for task in TASKS} for tag in endpoints}
    accuracy = {}
    for tag in sorted(endpoints):
        task_acc = {task: float(np.mean(data[tag][task]) * 100) for task in TASKS}
        accuracy[tag] = {"task_accuracy": task_acc,
                         "macro_accuracy": float(np.mean(list(task_acc.values()))),
                         "task_sources": task_sources[tag]}
    window_accuracy = selection["window_baselines"]
    nll_tag, cap_tag = selection["selector_top1"]["nll"]["tag"], selection["selector_top1"]["capability"]["tag"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    comparisons = {
        "capability_vs_nll": paired_comparison(nll_tag, cap_tag, data, rng),
        "capability_vs_q0": paired_comparison(q0_tag, cap_tag, data, rng),
        "nll_vs_q0": paired_comparison(q0_tag, nll_tag, data, rng),
    }
    removal = {int(fit): row["removal_sdc"] for fit, row in window_accuracy.items()}
    free = {int(fit): row["free_sdc"] for fit, row in window_accuracy.items()}
    cpsr = {int(fit): row["ternrefine_cpsr"] for fit, row in window_accuracy.items()
            if row["ternrefine_cpsr"]}
    comparisons["capability_vs_removal_sdc"] = compare_against_windows(cap_tag, removal, data, rng)
    comparisons["capability_vs_free_sdc"] = compare_against_windows(cap_tag, free, data, rng)
    if cpsr:
        comparisons["capability_vs_ternrefine_cpsr"] = compare_against_windows(cap_tag, cpsr, data, rng)

    new_cells = sum(row["source"] == "new_E16_protocol_evaluation" for row in progress.values())
    reused_cells = sum(row["source"].startswith("existing_") for row in progress.values())
    prior_analysis_path = stage / "stage1_analysis_superseded_sign_error.json"
    prior_analysis = json.loads(prior_analysis_path.read_text()) if prior_analysis_path.exists() else {}
    analysis = {
        "status": "complete", "date": "2026-11-30",
        "experiment": "E16-A Stage 1 Selector Effectiveness",
        "original_plan_sha256": e16.SHA(args.plan),
        "stage1_script_sha256": e16.SHA(Path(__file__)),
        "candidate_pool_sha256": e16.SHA(args.out / "candidate_pool.json"),
        "selector_scores_sha256": e16.SHA(args.out / "e16a_selector_scores.json"),
        "selector_count_preserved": len(selector_scores),
        "endpoint_count": len(endpoints),
        "newly_evaluated_task_count": new_cells,
        "reused_task_cache_count": reused_cells,
        "task_protocol": {"tasks": list(TASKS), "counts": TASK_COUNTS, "metrics": TASK_METRIC,
                          "zero_shot": True, "hellaswag_limit": 1024,
                          "paired_bootstrap_replicates": BOOTSTRAP_REPLICATES,
                          "bootstrap_seed": BOOTSTRAP_SEED},
        "selector_top1": {
            "nll": {**selection["selector_top1"]["nll"], "label": "NLL Selector Top-1"},
            "capability": {**selection["selector_top1"]["capability"], "label": "Capability Selector Top-1"},
        },
        "endpoints": endpoints, "endpoint_accuracy": accuracy,
        "window_accuracy": window_accuracy, "comparisons": comparisons,
        "task_cache_sources": task_sources, "q0_aliases": sorted(aliases),
        "evaluation_seconds": prior_analysis.get("evaluation_seconds", time.time() - started),
        "research_judgment": research_judgment(comparisons),
        "oracle_scope": "not performed; three pre-stop candidate rows are preserved but excluded from full-pool Oracle/correlation/regret claims",
        "stage2": "deferred pending Stage 1 judgment",
        "stage3": "deferred; full 304-candidate downstream Oracle not run",
    }
    write_json(stage / "stage1_analysis.json", analysis)
    render_report(stage / "RESULTS_E16_STAGE1_20261130.md", analysis)
    save_status("complete")
    print("E16 Stage 1 complete " + json.dumps({
        "endpoints": len(endpoints), "new_task_evaluations": new_cells,
        "reused_task_caches": reused_cells,
        "cap_minus_nll_macro_pp": comparisons["capability_vs_nll"]["macro_delta_b_minus_a_pp"],
        "cap_minus_removal_macro_pp": comparisons["capability_vs_removal_sdc"]["fixed_window_average"]["macro_delta_b_minus_a_pp"],
        "judgment": analysis["research_judgment"],
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
