#!/usr/bin/env python3
"""Validate and analyze selected RQ1-E04 OPT-350M downstream endpoints."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

TASKS = ("hellaswag", "piqa", "arc_easy", "winogrande")
TARGETS = ("hellaswag", "piqa")
OBJECTIVES = ("lm", "task")
SIZES = (128, 256)
METHODS = ("ternrefine_cpsr", "qgp_addition_only", "qgp_removal_only",
           "qgp_free_occupancy", "random_addition", "random_removal")
PRIMARY_METRIC = {"hellaswag": ("acc_norm", "acc_norm,none"),
                  "piqa": ("acc_norm", "acc_norm,none"),
                  "arc_easy": ("acc_norm", "acc_norm,none"),
                  "winogrande": ("acc", "acc,none")}
CHANCE = {"hellaswag": 0.25, "piqa": 0.50, "arc_easy": 0.25, "winogrande": 0.50}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def aggregate(result: dict[str, Any], task: str) -> float:
    metric, key = PRIMARY_METRIC[task]
    value = result.get("task_results", {}).get(task, {}).get(key)
    if value is None:
        value = result.get("task_results", {}).get(task, {}).get(metric)
    if value is None or not math.isfinite(float(value)):
        raise RuntimeError(f"missing/nonfinite {metric} aggregate for {task}/{result.get('endpoint')}")
    return float(value)


def load_samples(path: Path, endpoint: str):
    out = {task: {} for task in TASKS}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("endpoint") != endpoint:
                raise RuntimeError(f"sample endpoint mismatch in {path}")
            task, sid, score = row["task"], str(row["sample_id"]), float(row["score"])
            if task not in out or not math.isfinite(score) or sid in out[task]:
                raise RuntimeError(f"invalid/duplicate per-example score in {path}")
            out[task][sid] = score
    return out


def bootstrap_distribution(values: np.ndarray, rng: np.random.Generator,
                           reps: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("paired bootstrap requires a nonempty one-dimensional vector")
    unique, counts = np.unique(values, return_counts=True)
    draws = rng.multinomial(values.size, counts.astype(float) / values.size, size=reps)
    return (draws @ unique) / values.size


def summarize_bootstrap(values: np.ndarray, rng: np.random.Generator, reps: int):
    distribution = bootstrap_distribution(values, rng, reps)
    return {"mean": float(np.mean(values)),
            "ci95_low": float(np.quantile(distribution, 0.025)),
            "ci95_high": float(np.quantile(distribution, 0.975)),
            "bootstrap_replicates": reps}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--selection-dir", required=True)
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--bootstrap-reps", type=int, default=5000)
    return p.parse_args()


def state_result_path(eval_dir: Path, key: str):
    if key == "bf16_reference":
        return eval_dir / "baselines" / "bf16_reference" / "result.json"
    return eval_dir / "states" / key[:16] / "result.json"


def main():
    args = parse_args()
    selection_dir, eval_dir, out_dir = map(Path, (args.selection_dir, args.eval_dir, args.out_dir))
    selection_manifest = json.loads((selection_dir / "manifest.json").read_text())
    eval_manifest = json.loads((eval_dir / "manifest.json").read_text())
    if selection_manifest.get("status") != "complete" or len(selection_manifest.get("completed_conditions", [])) != 8:
        raise RuntimeError("RQ1-E04 candidate/selection stage is incomplete")
    if eval_manifest.get("status") != "complete" or len(eval_manifest.get("completed_selected_endpoints", [])) != 48:
        raise RuntimeError("RQ1-E04 full validation stage is incomplete")
    q0_hash = selection_manifest["q0_state_sha256"]
    if eval_manifest.get("q0_state_sha256") != q0_hash:
        raise RuntimeError("selection and evaluation stages use different Q0 states")
    for task in TARGETS:
        meta = selection_manifest.get("task_data", {}).get(task, {})
        calibration_ids = meta.get("calibration_row_indices", [])
        selection_ids = meta.get("selection_row_indices", [])
        if (len(calibration_ids) != 256 or len(selection_ids) != 256 or
                set(calibration_ids) & set(selection_ids) or
                not meta.get("calibration_selection_disjoint")):
            raise RuntimeError(f"calibration/selection data overlap or count mismatch for {task}")

    q0_path = state_result_path(eval_dir, q0_hash)
    q0_result = json.loads(q0_path.read_text())
    bf16_path = state_result_path(eval_dir, "bf16_reference")
    bf16_result = json.loads(bf16_path.read_text())
    state_results = {q0_hash: q0_result, "bf16_reference": bf16_result}
    sample_data = {
        q0_hash: load_samples(q0_path.parent / "lm_eval_samples.jsonl.gz", q0_result["endpoint"]),
        "bf16_reference": load_samples(bf16_path.parent / "lm_eval_samples.jsonl.gz", "bf16_reference"),
    }
    q0_ids = {task: set(sample_data[q0_hash][task]) for task in TASKS}
    aggregate_checks = []
    for key, result in state_results.items():
        path = (q0_path.parent if key == q0_hash else bf16_path.parent) / "lm_eval_samples.jsonl.gz"
        if sha256_file(path) != result.get("samples_sha256"):
            raise RuntimeError(f"sample artifact hash mismatch for state {key}")
        scores = sample_data[key]
        for task in TASKS:
            if set(scores[task]) != q0_ids[task]:
                raise RuntimeError(f"sample ID mismatch for state {key}/{task}")
            sample_mean = float(np.mean(list(scores[task].values())))
            result_mean = aggregate(result, task)
            aggregate_checks.append({"state": key, "task": task, "n": len(scores[task]),
                                     "sample_mean": sample_mean,
                                     "harness_aggregate": result_mean,
                                     "absolute_error": abs(sample_mean - result_mean)})
            if abs(sample_mean - result_mean) > 1e-8:
                raise RuntimeError(f"per-sample mean differs from harness aggregate: {key}/{task}")

    endpoint_rows = []
    candidate_curves = {}
    endpoint_files = sorted((eval_dir / "endpoints").glob("*.json"))
    if len(endpoint_files) != 48:
        raise RuntimeError(f"expected 48 E04 endpoint mappings, found {len(endpoint_files)}")
    rng = np.random.default_rng(args.seed)
    per_condition = {}
    endpoint_seen = set()
    for target in TARGETS:
        for objective in OBJECTIVES:
            for size in SIZES:
                condition_key = f"{target}/{objective}/n{size}"
                condition_dir = selection_dir / target / objective / f"n{size}"
                condition_result = json.loads((condition_dir / "result.json").read_text())
                if (condition_result.get("status") != "complete" or
                        condition_result.get("q0_state_sha256") != q0_hash or
                        len(condition_result.get("candidate_results", [])) != 36 or
                        len(condition_result.get("selected_endpoints", [])) != 6):
                    raise RuntimeError(f"incomplete candidate table or selection for {condition_key}")
                patches_path = condition_dir / "patches.pt"
                if sha256_file(patches_path) != condition_result["patches_sha256"]:
                    raise RuntimeError(f"candidate patch file hash mismatch: {condition_key}")
                candidate_curves[condition_key] = condition_result["candidate_results"]
                method_results = {}
                for selected in condition_result["selected_endpoints"]:
                    endpoint = selected["endpoint"]
                    if endpoint in endpoint_seen:
                        raise RuntimeError(f"duplicate selected endpoint {endpoint}")
                    endpoint_seen.add(endpoint)
                    mapping_path = eval_dir / "endpoints" / f"{endpoint}.json"
                    mapping = json.loads(mapping_path.read_text())
                    if mapping.get("state_cache_key") != selected.get("state_sha256"):
                        raise RuntimeError(f"state hash mismatch for {endpoint}")
                    if mapping.get("patch_state_info", {}).get("q0_state_sha256") != q0_hash:
                        raise RuntimeError(f"selected patch was not reconstructed from Q0: {endpoint}")
                    state_key = mapping["state_cache_key"]
                    state_path = state_result_path(eval_dir, state_key)
                    if state_key not in state_results:
                        result = json.loads(state_path.read_text())
                        if result.get("status") != "complete":
                            raise RuntimeError(f"incomplete full evaluation state {state_key}")
                        samples_path = state_path.parent / "lm_eval_samples.jsonl.gz"
                        sample_data[state_key] = load_samples(samples_path, result["endpoint"])
                        state_results[state_key] = result
                        if sha256_file(samples_path) != result.get("samples_sha256"):
                            raise RuntimeError(f"sample hash mismatch for state {state_key}")
                        for task in TASKS:
                            if set(sample_data[state_key][task]) != q0_ids[task]:
                                raise RuntimeError(f"sample ID mismatch for state {state_key}/{task}")
                            sample_mean = float(np.mean(list(sample_data[state_key][task].values())))
                            harness_mean = aggregate(result, task)
                            aggregate_checks.append({"state": state_key, "task": task,
                                "n": len(sample_data[state_key][task]), "sample_mean": sample_mean,
                                "harness_aggregate": harness_mean,
                                "absolute_error": abs(sample_mean - harness_mean)})
                            if abs(sample_mean - harness_mean) > 1e-8:
                                raise RuntimeError(f"per-sample mean differs from harness: {state_key}/{task}")
                    result = state_results[state_key]
                    method = selected["method"]
                    budget = int(selected["budget_per_layer"])
                    if mapping["patch_state_info"]["changed_coordinates"] != budget * 24:
                        raise RuntimeError(f"coordinate count mismatch for {endpoint}")
                    if mapping["patch_state_info"]["additions"] != selected["additions"] or \
                       mapping["patch_state_info"]["removals"] != selected["removals"]:
                        raise RuntimeError(f"side-state accounting mismatch for {endpoint}")
                    q0_result_scores = sample_data[q0_hash]
                    state_scores = sample_data[state_key]
                    task_rows = {}
                    deltas = []
                    for eval_task in TASKS:
                        ids = sorted(q0_ids[eval_task])
                        q0 = np.asarray([q0_result_scores[eval_task][sid] for sid in ids], dtype=float)
                        pred = np.asarray([state_scores[eval_task][sid] for sid in ids], dtype=float)
                        diff = pred - q0
                        paired = summarize_bootstrap(diff, rng, args.bootstrap_reps)
                        task_rows[eval_task] = {
                            "n": len(ids), "accuracy": float(pred.mean()),
                            "delta_vs_q0_pp": float(diff.mean() * 100),
                            "paired_ci95_vs_q0_pp": [paired["ci95_low"] * 100,
                                                     paired["ci95_high"] * 100],
                            "chance_reference": CHANCE[eval_task],
                        }
                        deltas.append(diff)
                    macro_dist = np.mean(np.stack([
                        bootstrap_distribution(diff, rng, args.bootstrap_reps)
                        for diff in deltas]), axis=0)
                    macro_delta = float(np.mean([diff.mean() for diff in deltas]))
                    macro = {"delta_accuracy_pp": 100 * macro_delta,
                        "ci95_low_pp": 100 * float(np.quantile(macro_dist, 0.025)),
                        "ci95_high_pp": 100 * float(np.quantile(macro_dist, 0.975)),
                        "task_weighting": "equal across four benchmark tasks"}
                    q0_w2, q0_c4 = q0_result["wikitext2_test_nll"], q0_result["c4_validation_nll"]
                    retained = {"wikitext2_test_delta_nll": result["wikitext2_test_nll"] - q0_w2,
                                "c4_validation_delta_nll": result["c4_validation_nll"] - q0_c4}
                    method_result = {"endpoint": endpoint, "method": method,
                        "selected_budget_per_layer": budget,
                        "selection_cross_entropy": selected["selection_cross_entropy"],
                        "selection_accuracy": selected["selection_accuracy"],
                        "fit_additions": selected["additions"], "fit_removals": selected["removals"],
                        "state_sha256": state_key, "tasks": task_rows,
                        "macro_delta_vs_q0": macro, "language_model_retention": retained}
                    method_results[method] = method_result
                    endpoint_rows.append({"condition": condition_key, **method_result})
                per_condition[condition_key] = {
                    "target_task": target, "objective": objective,
                    "calibration_size": size, "methods": method_results,
                    "selection_candidate_results": condition_result["candidate_results"],
                }
    # The random-addition/removal state must be identical between objectives
    # for each target task, sample size, and candidate budget.
    for target in TARGETS:
        for size in SIZES:
            for method in ("random_addition", "random_removal"):
                lm_rows = per_condition[f"{target}/lm/n{size}"]["selection_candidate_results"]
                task_rows = per_condition[f"{target}/task/n{size}"]["selection_candidate_results"]
                lm_map = {(r["method"], int(r["budget_per_layer"])): r["state_sha256"] for r in lm_rows}
                task_map = {(r["method"], int(r["budget_per_layer"])): r["state_sha256"] for r in task_rows}
                for budget in (0, 8, 16, 32, 64, 128):
                    if lm_map[(method, budget)] != task_map[(method, budget)]:
                        raise RuntimeError(f"random patch differs across objectives: {target}/n{size}/{method}/b{budget}")
    if len(endpoint_seen) != 48:
        raise RuntimeError(f"expected 48 unique E04 selected endpoint IDs, found {len(endpoint_seen)}")

    objective_comparisons = {}
    for target in TARGETS:
        for size in SIZES:
            for method in METHODS:
                lm_row = per_condition[f"{target}/lm/n{size}"]["methods"][method]
                task_row = per_condition[f"{target}/task/n{size}"]["methods"][method]
                lm_key, task_key = lm_row["state_sha256"], task_row["state_sha256"]
                per_task = {}
                distributions = []
                point_differences = []
                for eval_task in TASKS:
                    ids = sorted(q0_ids[eval_task])
                    lm_scores = np.asarray([sample_data[lm_key][eval_task][sid] for sid in ids])
                    task_scores = np.asarray([sample_data[task_key][eval_task][sid] for sid in ids])
                    diff = task_scores - lm_scores
                    boot = summarize_bootstrap(diff, rng, args.bootstrap_reps)
                    per_task[eval_task] = {"delta_accuracy_pp": 100 * boot["mean"],
                        "ci95_low_pp": 100 * boot["ci95_low"],
                        "ci95_high_pp": 100 * boot["ci95_high"], "n": len(ids)}
                    distributions.append(bootstrap_distribution(diff, rng, args.bootstrap_reps))
                    point_differences.append(float(diff.mean()))
                macro_dist = np.mean(np.stack(distributions), axis=0)
                objective_comparisons[f"{target}/n{size}/{method}"] = {
                    "contrast": "task-gradient minus LM-gradient",
                    "selected_budget_task_gradient": task_row["selected_budget_per_layer"],
                    "selected_budget_lm_gradient": lm_row["selected_budget_per_layer"],
                    "macro_delta_accuracy_pp": 100 * float(np.mean(point_differences)),
                    "macro_ci95_low_pp": 100 * float(np.quantile(macro_dist, 0.025)),
                    "macro_ci95_high_pp": 100 * float(np.quantile(macro_dist, 0.975)),
                    "per_task": per_task,
                    "wikitext2_test_delta_nll_task_minus_lm":
                        task_row["language_model_retention"]["wikitext2_test_delta_nll"] -
                        lm_row["language_model_retention"]["wikitext2_test_delta_nll"],
                    "c4_validation_delta_nll_task_minus_lm":
                        task_row["language_model_retention"]["c4_validation_delta_nll"] -
                        lm_row["language_model_retention"]["c4_validation_delta_nll"],
                }

    baseline = {}
    for task in TASKS:
        q0_acc = float(np.mean(list(sample_data[q0_hash][task].values())))
        bf16_acc = float(np.mean(list(sample_data["bf16_reference"][task].values())))
        baseline[task] = {"n": len(q0_ids[task]), "chance": CHANCE[task],
            "q0_accuracy": q0_acc, "bf16_accuracy": bf16_acc,
            "bf16_minus_q0_pp": 100 * (bf16_acc - q0_acc)}

    result = {
        "status": "complete", "experiment": "RQ1-E04-LM-vs-task-gradient-OPT350M-analysis",
        "selection_dir": str(selection_dir), "evaluation_dir": str(eval_dir),
        "q0_state_sha256": q0_hash,
        "bootstrap": {"unit": "matched validation documents", "seed": args.seed,
            "replicates": args.bootstrap_reps, "interval": "percentile 95%",
            "scope_limit": "conditional on one registered calibration sample and selected frozen patch per condition"},
        "aggregate_crosscheck": {"all_samples_match_harness": True,
            "max_absolute_difference": max(x["absolute_error"] for x in aggregate_checks),
            "rows": aggregate_checks},
        "baseline_by_task": baseline,
        "selected_endpoints": endpoint_rows,
        "per_condition": per_condition,
        "objective_comparisons": objective_comparisons,
        "limits": [
            "One OPT-350M ordinary-affine Q/K pilot with one deterministic calibration sample per condition.",
            "The task-gradient effect is an adaptation result; target-task gains do not imply unseen-task transfer.",
            "Confidence intervals capture validation-document uncertainty conditional on selected patches, not calibration-sample variability.",
            "W2/C4 NLL retention and downstream accuracy are separate outcomes; neither is converted into a general capability claim.",
        ],
    }
    write_json(out_dir / "analysis.json", result)
    (out_dir / "analysis.md").write_text(render_report(result) + "\n")
    print(json.dumps({"status": "complete", "max_sample_aggregate_error": result["aggregate_crosscheck"]["max_absolute_difference"],
                      "objective_comparisons": {k: v["macro_delta_accuracy_pp"]
                          for k, v in objective_comparisons.items()},
                      "output": str(out_dir / "analysis.md")}, indent=2), flush=True)


def render_report(result):
    lines = [
        "# RQ1-E04: LM-Gradient versus Task-Gradient on OPT-350M",
        "",
        "**Status:** complete; 8 calibration/selection conditions, 48 selected endpoints, four full zero-shot validation tasks, full W2 test and frozen C4 prefix.",
        "",
        "## Baselines",
        "",
        "| Task | N | Chance | Q0 | BF16 | BF16 − Q0 (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task, row in result["baseline_by_task"].items():
        lines.append(f"| {task} | {row['n']} | {100*row['chance']:.2f}% | {100*row['q0_accuracy']:.2f}% | {100*row['bf16_accuracy']:.2f}% | {row['bf16_minus_q0_pp']:+.2f} |")
    lines.extend(["", "## Selected endpoint outcomes", "",
        "Accuracy intervals are paired by validation document against Q0. Macro means weight four tasks equally; intervals are conditional on the single selected patch per condition.",
        "", "| Target | Objective | N | Method | B/layer | Target Δacc (pp) | Target paired 95% CI | 4-task macro Δacc (pp) | Macro 95% CI | W2 ΔNLL | C4 ΔNLL |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"])
    for condition, row in result["per_condition"].items():
        target = row["target_task"]
        for method in METHODS:
            m = row["methods"][method]
            target_row = m["tasks"][target]
            ci = target_row["paired_ci95_vs_q0_pp"]
            macro = m["macro_delta_vs_q0"]
            lines.append(f"| {target} | {row['objective']} | {row['calibration_size']} | {method} | {m['selected_budget_per_layer']} | {target_row['delta_vs_q0_pp']:+.2f} | [{ci[0]:+.2f}, {ci[1]:+.2f}] | {macro['delta_accuracy_pp']:+.2f} | [{macro['ci95_low_pp']:+.2f}, {macro['ci95_high_pp']:+.2f}] | {m['language_model_retention']['wikitext2_test_delta_nll']:+.4f} | {m['language_model_retention']['c4_validation_delta_nll']:+.4f} |")
    lines.extend(["", "## Task-gradient minus LM-gradient", "",
        "Positive values favor task-gradient accuracy. This is a paired contrast on the same validation documents; the selected budgets can differ by objective.",
        "", "| Target | N | Method | B task/LM | Macro Δacc (pp) | Paired 95% CI | W2 ΔNLL task−LM | C4 ΔNLL task−LM |",
        "|---|---:|---|---:|---:|---:|---:|---:|"])
    for key, row in result["objective_comparisons"].items():
        target, n_text, method = key.split("/")
        ci = f"[{row['macro_ci95_low_pp']:+.2f}, {row['macro_ci95_high_pp']:+.2f}]"
        budgets = f"{row['selected_budget_task_gradient']}/{row['selected_budget_lm_gradient']}"
        lines.append(f"| {target} | {n_text[1:]} | {method} | {budgets} | {row['macro_delta_accuracy_pp']:+.2f} | {ci} | {row['wikitext2_test_delta_nll_task_minus_lm']:+.4f} | {row['c4_validation_delta_nll_task_minus_lm']:+.4f} |")
    lines.extend(["", "## Selection curves and sample checks", "",
        "The complete 0/8/16/32/64/128 task-selection CE and accuracy grid is stored in `analysis.json` under `per_condition[*].selection_candidate_results`. Every selected patch was checked against the exact changed-coordinate budget and side-state accounting; all per-example sample means were required to match lm-eval aggregates (maximum absolute error recorded in `analysis.json`).",
        "", "## Interpretation limits", "",
        "This is a screening experiment on one small OPT-350M ordinary-affine setup. A single deterministic calibration sample per condition does not estimate calibration-sample variability. Target-task gains accompanied by losses on unseen tasks or W2/C4 are task-retention trade-offs, not general capability recovery. PT² and larger-model replication remain open."])
    return "\n".join(lines)


if __name__ == "__main__":
    main()
