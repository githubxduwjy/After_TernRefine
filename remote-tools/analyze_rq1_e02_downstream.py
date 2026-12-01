#!/usr/bin/env python3
"""Analyze paired zero-shot downstream scores for frozen RQ1-E02 endpoints."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np


TASKS = ("hellaswag", "piqa", "arc_easy", "winogrande")
METHODS = (
    "ternrefine_cpsr",
    "qgp_addition_only",
    "qgp_removal_only",
    "qgp_free_occupancy",
    "random_addition",
    "random_removal",
)
FITS = (0, 17, 33)
PRIMARY_METRIC = {
    "hellaswag": ("acc_norm", "acc_norm,none"),
    "piqa": ("acc_norm", "acc_norm,none"),
    "arc_easy": ("acc_norm", "acc_norm,none"),
    "winogrande": ("acc", "acc,none"),
}
CHANCE = {"hellaswag": 0.25, "piqa": 0.50, "arc_easy": 0.25, "winogrande": 0.50}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def primary_aggregate(result: dict[str, Any], task: str) -> float:
    metric, key = PRIMARY_METRIC[task]
    task_result = result.get("results", {}).get(task, {})
    value = task_result.get(key, task_result.get(metric))
    if value is None or not math.isfinite(float(value)):
        raise RuntimeError(f"missing/nonfinite {key} for task={task}")
    return float(value)


def load_samples(path: Path, expected_endpoint: str) -> dict[str, dict[str, float]]:
    out = {task: {} for task in TASKS}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("endpoint") != expected_endpoint:
                raise RuntimeError(f"wrong endpoint in sample artifact {path}: {row.get('endpoint')}")
            task, sample_id, score = row["task"], str(row["sample_id"]), float(row["score"])
            if task not in out or not math.isfinite(score):
                raise RuntimeError(f"invalid sample row in {path}")
            if sample_id in out[task]:
                raise RuntimeError(f"duplicate sample id {task}/{sample_id} in {path}")
            out[task][sample_id] = score
    return out


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator, reps: int = 5000) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("paired bootstrap needs a nonempty vector")
    unique, counts = np.unique(values, return_counts=True)
    probs = counts.astype(float) / values.size
    draw_counts = rng.multinomial(values.size, probs, size=reps)
    distribution = (draw_counts @ unique) / values.size
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(distribution, 0.025)),
        "ci95_high": float(np.quantile(distribution, 0.975)),
        "bootstrap_replicates": reps,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--e01-selection", required=True)
    p.add_argument("--e01-heldout", required=True)
    p.add_argument("--selected-patches", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--bootstrap-reps", type=int, default=5000)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    selection_path = Path(args.e01_selection)
    heldout_path = Path(args.e01_heldout)
    selected_patches_path = Path(args.selected_patches)
    out_dir = Path(args.out_dir)
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete" or manifest.get("expected_endpoint_count") != 20:
        raise RuntimeError("E02 run manifest is not complete for all 20 registered endpoints")
    if len(manifest.get("completed_endpoints", [])) != 20:
        raise RuntimeError("E02 manifest does not contain all 20 endpoints")
    if file_sha256(selection_path) != manifest["selection_artifacts"]["selection_result_sha256"]:
        raise RuntimeError("E01 selection result hash differs from E02 run manifest")
    if file_sha256(heldout_path) != manifest["selection_artifacts"]["heldout_result_sha256"]:
        raise RuntimeError("E01 held-out result hash differs from E02 run manifest")
    if file_sha256(selected_patches_path) != manifest["selection_artifacts"]["selected_patches_sha256"]:
        raise RuntimeError("selected-patch bundle hash differs from E02 run manifest")
    heldout = json.loads(heldout_path.read_text())
    if heldout.get("status") != "complete" or heldout.get("endpoint_count") != 18:
        raise RuntimeError("E01 held-out summary is incomplete")
    if manifest.get("q0_state_sha256") != heldout.get("q0_state_sha256"):
        raise RuntimeError("E02 Q0 identity differs from the frozen E01 held-out artifact")
    heldout_by_id = {
        f"fit{int(row['fit_sequence_offset'])}_{row['method']}": row
        for row in heldout["endpoints"]
    }

    expected = ["bf16_reference", "q0_quantized"] + [f"fit{fit}_{method}" for fit in FITS for method in METHODS]
    if set(manifest["completed_endpoints"]) != set(expected):
        raise RuntimeError("completed endpoint IDs differ from the registered 20-endpoint design")

    endpoint_results: dict[str, dict[str, Any]] = {}
    sample_data: dict[str, dict[str, dict[str, float]]] = {}
    for endpoint in expected:
        endpoint_dir = run_dir / endpoint
        result_path = endpoint_dir / "lm_eval_result.json"
        samples_path = endpoint_dir / "lm_eval_samples.jsonl.gz"
        if not result_path.is_file() or not samples_path.is_file():
            raise FileNotFoundError(f"missing complete result/sample artifact for {endpoint}")
        result = json.loads(result_path.read_text())
        if result.get("status") != "complete" or result.get("endpoint") != endpoint:
            raise RuntimeError(f"bad result status/identity for {endpoint}")
        if endpoint == "q0_quantized":
            if result.get("state_info", {}).get("state_sha256") != manifest["q0_state_sha256"]:
                raise RuntimeError("Q0 result state hash differs from run manifest")
        elif endpoint.startswith("fit"):
            frozen = heldout_by_id[endpoint]
            if result.get("state_info", {}).get("state_sha256") != frozen.get("state_sha256"):
                raise RuntimeError(f"E02 patch state differs from held-out artifact for {endpoint}")
            if result.get("endpoint_info", {}).get("budget_per_layer") != frozen.get("budget_per_layer"):
                raise RuntimeError(f"E02 patch budget differs from held-out artifact for {endpoint}")
        endpoint_results[endpoint] = result
        if file_sha256(samples_path) != result.get("samples_sha256"):
            raise RuntimeError(f"sample artifact hash mismatch for {endpoint}")
        sample_data[endpoint] = load_samples(samples_path, endpoint)

    task_ids: dict[str, list[str]] = {}
    aggregate_validation = []
    for task in TASKS:
        reference_ids = set(sample_data["q0_quantized"][task])
        if not reference_ids:
            raise RuntimeError(f"no sample rows for {task}")
        task_ids[task] = sorted(reference_ids)
        for endpoint in expected:
            rows = sample_data[endpoint][task]
            if set(rows) != reference_ids:
                raise RuntimeError(f"sample IDs differ for endpoint={endpoint}, task={task}")
            declared_n = endpoint_results[endpoint].get("sample_count_by_task", {}).get(task)
            if declared_n != len(rows):
                raise RuntimeError(f"declared sample count mismatch for endpoint={endpoint}, task={task}")
            sample_mean = statistics.mean(rows.values())
            aggregate = primary_aggregate(endpoint_results[endpoint], task)
            aggregate_validation.append({
                "endpoint": endpoint, "task": task,
                "n": len(rows), "sample_mean": sample_mean,
                "lm_eval_aggregate": aggregate,
                "absolute_difference": abs(sample_mean - aggregate),
            })
            if abs(sample_mean - aggregate) > 1e-8:
                raise RuntimeError(f"sample mean disagrees with lm-eval aggregate for {endpoint}/{task}")

    rng = np.random.default_rng(args.seed)
    per_task: dict[str, Any] = {}
    macro_by_method: dict[str, Any] = {}
    method_task_delta_arrays: dict[str, dict[str, np.ndarray]] = {m: {} for m in METHODS}
    baseline_means: dict[str, dict[str, float]] = {}

    for task in TASKS:
        ids = task_ids[task]
        q0 = np.array([sample_data["q0_quantized"][task][sid] for sid in ids], dtype=float)
        bf = np.array([sample_data["bf16_reference"][task][sid] for sid in ids], dtype=float)
        baseline_means[task] = {
            "n": len(ids),
            "chance_reference": CHANCE[task],
            "q0_accuracy": float(q0.mean()),
            "bf16_accuracy": float(bf.mean()),
            "q0_vs_chance_pp": 100 * float(q0.mean() - CHANCE[task]),
            "bf16_vs_q0_delta_pp": 100 * float(bf.mean() - q0.mean()),
        }
        task_method = {}
        for method in METHODS:
            fit_arrays = []
            fit_rows = []
            for fit in FITS:
                endpoint = f"fit{fit}_{method}"
                arr = np.array([sample_data[endpoint][task][sid] for sid in ids], dtype=float)
                fit_arrays.append(arr)
                diff = arr - q0
                fit_rows.append({
                    "fit_offset": fit,
                    "endpoint": endpoint,
                    "accuracy": float(arr.mean()),
                    "delta_vs_q0_pp": 100 * float(diff.mean()),
                    "relative_delta_vs_q0_percent": 100 * float(diff.mean()) / max(float(q0.mean()), 1e-15),
                    "paired_bootstrap_vs_q0_pp": {
                        k: (100 * v if k != "bootstrap_replicates" else v)
                        for k, v in bootstrap_mean(diff, rng, args.bootstrap_reps).items()
                    },
                })
            mean_patch_accuracy_by_doc = np.vstack(fit_arrays).mean(axis=0)
            average_diff = mean_patch_accuracy_by_doc - q0
            paired = bootstrap_mean(average_diff, rng, args.bootstrap_reps)
            fit_deltas = [r["delta_vs_q0_pp"] for r in fit_rows]
            method_accuracy = float(mean_patch_accuracy_by_doc.mean())
            task_method[method] = {
                "n_fit_windows": len(FITS),
                "mean_accuracy": method_accuracy,
                "mean_delta_vs_q0_pp": 100 * float(average_diff.mean()),
                "relative_delta_vs_q0_percent": 100 * float(average_diff.mean()) / max(float(q0.mean()), 1e-15),
                "fit_window_delta_sd_pp": statistics.stdev(fit_deltas),
                "paired_bootstrap_mean_patch_vs_q0_pp": {
                    k: (100 * v if k != "bootstrap_replicates" else v)
                    for k, v in paired.items()
                },
                "per_fit": fit_rows,
            }
            method_task_delta_arrays[method][task] = average_diff
        per_task[task] = {"baseline": baseline_means[task], "methods": task_method}

    # Equal-weight macro across the four tasks; each task bootstraps its own
    # matched examples, then task-level replicate means are averaged.
    for method in METHODS:
        task_means = [float(method_task_delta_arrays[method][task].mean()) for task in TASKS]
        # Resample each task independently, then average tasks equally.
        macro_dist = np.mean(np.array([
            _bootstrap_distribution(method_task_delta_arrays[method][task], rng, args.bootstrap_reps)
            for task in TASKS
        ]), axis=0)
        macro_by_method[method] = {
            "mean_delta_accuracy_pp": 100 * statistics.mean(task_means),
            "ci95_low_pp": 100 * float(np.quantile(macro_dist, 0.025)),
            "ci95_high_pp": 100 * float(np.quantile(macro_dist, 0.975)),
            "per_task_delta_pp": {task: 100 * float(method_task_delta_arrays[method][task].mean()) for task in TASKS},
            "bootstrap_replicates": args.bootstrap_reps,
        }

    # Pairwise comparison of method-average correctness on the same examples.
    pairwise = {}
    for i, method_a in enumerate(METHODS):
        for method_b in METHODS[i + 1:]:
            per_task_pair = {}
            macro_boot = []
            for task in TASKS:
                a = method_task_delta_arrays[method_a][task]
                b = method_task_delta_arrays[method_b][task]
                diff = a - b
                boot = bootstrap_mean(diff, rng, args.bootstrap_reps)
                per_task_pair[task] = {
                    k: (100 * v if k != "bootstrap_replicates" else v) for k, v in boot.items()
                }
                macro_boot.append(_bootstrap_distribution(diff, rng, args.bootstrap_reps))
            macro_dist = np.mean(np.array(macro_boot), axis=0)
            point = 100 * statistics.mean(float((method_task_delta_arrays[method_a][t] - method_task_delta_arrays[method_b][t]).mean()) for t in TASKS)
            pairwise[f"{method_a}__minus__{method_b}"] = {
                "macro_delta_accuracy_pp": point,
                "ci95_low_pp": 100 * float(np.quantile(macro_dist, 0.025)),
                "ci95_high_pp": 100 * float(np.quantile(macro_dist, 0.975)),
                "per_task": per_task_pair,
            }

    heldout_method = {}
    for method in METHODS:
        rows = [r for r in heldout["endpoints"] if r["method"] == method]
        heldout_method[method] = {
            "wikitext2_test_delta_nll_mean": statistics.mean(float(r["delta_heldout_nll_vs_q0"]["wikitext2_test_nll"]) for r in rows),
            "c4_validation_delta_nll_mean": statistics.mean(float(r["delta_heldout_nll_vs_q0"]["c4_validation_nll"]) for r in rows),
        }

    result = {
        "status": "complete",
        "experiment": "RQ1-E02-frozen-patch-downstream-OPT350M-analysis",
        "run_dir": str(run_dir),
        "bootstrap": {
            "unit": "matched benchmark document IDs",
            "reps": args.bootstrap_reps,
            "seed": args.seed,
            "interval": "percentile 95%",
            "scope_limit": "conditional on the three frozen fit-window patches; does not estimate fit-window variability",
        },
        "sample_aggregate_validation": {
            "all_endpoint_task_sample_means_match_lm_eval": True,
            "max_absolute_difference": max(r["absolute_difference"] for r in aggregate_validation),
            "rows": aggregate_validation,
        },
        "baseline_by_task": baseline_means,
        "per_task_method_results": per_task,
        "macro_by_method": macro_by_method,
        "pairwise_method_comparisons": pairwise,
        "e01_heldout_nll_by_method": heldout_method,
        "limits": [
            "OPT-350M ordinary-affine Q/K pilot only; no PT2 or larger-model transfer claim.",
            "Zero-shot validation-split results; no downstream adaptation or patch selection used these examples.",
            "Bootstrap intervals capture document uncertainty conditional on the frozen three-patch set, not between-fit variance.",
            "Do not interpret near-chance changes as meaningful capability recovery without larger models and replications.",
        ],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "analysis.json", result)
    (out_dir / "analysis.md").write_text(render_report(result) + "\n")
    print(json.dumps({"status": "complete", "macro_by_method": macro_by_method,
                      "output": str(out_dir / 'analysis.md')}, indent=2, ensure_ascii=False), flush=True)


def _bootstrap_distribution(values: np.ndarray, rng: np.random.Generator, reps: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    unique, counts = np.unique(values, return_counts=True)
    draw_counts = rng.multinomial(values.size, counts.astype(float) / values.size, size=reps)
    return (draw_counts @ unique) / values.size


def render_report(result: dict[str, Any]) -> str:
    lines = [
        "# RQ1-E02: Frozen-Patch Downstream Evaluation on OPT-350M",
        "",
        "**Status:** complete; 20 frozen endpoints, four P0 zero-shot tasks, full validation splits.",
        "",
        "## Baseline accuracy",
        "",
        "| Task | N | Chance | Q0 | BF16 | BF16 − Q0 (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task, row in result["baseline_by_task"].items():
        lines.append(f"| {task} | {row['n']} | {100*row['chance_reference']:.2f}% | {100*row['q0_accuracy']:.2f}% | {100*row['bf16_accuracy']:.2f}% | {row['bf16_vs_q0_delta_pp']:+.2f} |")
    lines.extend([
        "",
        "## Method comparison",
        "",
        "The downstream column is the equal-weight macro across four tasks. Its paired percentile interval resamples matched documents and is conditional on the three fixed fit-window patches. `ΔNLL` is the E01 held-out mean; lower is better.",
        "",
        "| Method | Macro Δ accuracy vs Q0 (pp) | Paired 95% CI (pp) | HellaSwag | PIQA | ARC-Easy | WinoGrande | W2 test ΔNLL | C4 val ΔNLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for method, row in result["macro_by_method"].items():
        tasks = row["per_task_delta_pp"]
        ci = f"[{row['ci95_low_pp']:+.2f}, {row['ci95_high_pp']:+.2f}]"
        nll = result["e01_heldout_nll_by_method"][method]
        lines.append(
            f"| {method} | {row['mean_delta_accuracy_pp']:+.2f} | {ci} | {tasks['hellaswag']:+.2f} | {tasks['piqa']:+.2f} | {tasks['arc_easy']:+.2f} | {tasks['winogrande']:+.2f} | {nll['wikitext2_test_delta_nll_mean']:+.4f} | {nll['c4_validation_delta_nll_mean']:+.4f} |"
        )
    lines.extend([
        "",
        "## Per-fit and paired evidence",
        "",
        "`analysis.json` contains all per-fit task accuracies, per-fit paired intervals, full per-task method comparisons, and paired method-vs-method comparisons. The accuracy aggregate was cross-checked against the per-example sample records for every endpoint/task.",
        "",
        "## Interpretation limits",
        "",
        "This is a small OPT-350M ordinary-affine pilot. The benchmark split was not used for patch selection or adaptation. Bootstrap intervals describe example uncertainty only and do not replace independent fit-window, model, or PT² replication.",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    main()
