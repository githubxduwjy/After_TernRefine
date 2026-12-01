#!/usr/bin/env python3
"""Analyze paired downstream accuracy curves for the frozen RQ1-E01 budget grid."""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

TASKS = ("hellaswag", "piqa", "arc_easy", "winogrande")
METHODS = ("ternrefine_cpsr", "qgp_addition_only", "qgp_removal_only",
           "qgp_free_occupancy", "random_addition", "random_removal")
FITS = (0, 17, 33)
BUDGETS = (2, 4, 8, 16, 32, 64, 128)
PRIMARY = {"hellaswag": ("acc_norm", "acc_norm,none"),
           "piqa": ("acc_norm", "acc_norm,none"),
           "arc_easy": ("acc_norm", "acc_norm,none"),
           "winogrande": ("acc", "acc,none")}
CHANCE = {"hellaswag": .25, "piqa": .50, "arc_easy": .25, "winogrande": .50}


def write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def sha256_file(path: Path):
    import hashlib
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", required=True)
    p.add_argument("--e02-run-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--bootstrap-reps", type=int, default=5000)
    return p.parse_args()


def result_path_for(run_dir: Path, e02_dir: Path, mapping: dict[str, Any]):
    if mapping["source_type"] == "e02_reuse":
        endpoint = mapping["source_endpoint"]
        return e02_dir / endpoint / "lm_eval_result.json", e02_dir / endpoint / "lm_eval_samples.jsonl.gz"
    state = mapping["source_endpoint"]
    return run_dir / "states" / state[:16] / "lm_eval_result.json", run_dir / "states" / state[:16] / "lm_eval_samples.jsonl.gz"


def load_samples(path: Path, endpoint: str):
    out = {task: {} for task in TASKS}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("endpoint") != endpoint:
                raise RuntimeError(f"sample endpoint mismatch in {path}")
            task, sid, score = row["task"], str(row["sample_id"]), float(row["score"])
            if task not in out or not math.isfinite(score) or sid in out[task]:
                raise RuntimeError(f"invalid or duplicated sample in {path}")
            out[task][sid] = score
    return out


def aggregate(result: dict[str, Any], task: str):
    metric, key = PRIMARY[task]
    value = result.get("results", {}).get(task, {}).get(key)
    if value is None:
        value = result.get("results", {}).get(task, {}).get(metric)
    if value is None or not math.isfinite(float(value)):
        raise RuntimeError(f"missing aggregate metric {task}/{key}")
    return float(value)


def bootstrap_distribution(values: np.ndarray, rng: np.random.Generator, reps: int):
    values = np.asarray(values, dtype=float)
    unique, counts = np.unique(values, return_counts=True)
    draws = rng.multinomial(values.size, counts.astype(float) / values.size, size=reps)
    return (draws @ unique) / values.size


def summarize(values: np.ndarray, rng: np.random.Generator, reps: int):
    dist = bootstrap_distribution(values, rng, reps)
    return {"mean": float(np.mean(values)),
        "ci95_low": float(np.quantile(dist, .025)),
        "ci95_high": float(np.quantile(dist, .975)),
        "bootstrap_replicates": reps}


def main():
    args = parse_args()
    run_dir, e02_dir, out_dir = map(Path, (args.run_dir, args.e02_run_dir, args.out_dir))
    manifest = json.loads((run_dir / "manifest.json").read_text())
    e02_manifest = json.loads((e02_dir / "manifest.json").read_text())
    if manifest.get("status") != "complete" or manifest.get("expected_endpoint_count") != 130 or len(manifest.get("completed_endpoints", [])) != 130:
        raise RuntimeError("E05 run is incomplete for its 130 logical endpoints")
    if e02_manifest.get("status") != "complete" or len(e02_manifest.get("completed_endpoints", [])) != 20:
        raise RuntimeError("E02 frozen baseline/selected-patch outputs are incomplete")
    if manifest.get("q0_state_sha256") != e02_manifest.get("q0_state_sha256"):
        raise RuntimeError("E05 and E02 Q0 state hashes differ")
    if manifest.get("e02_manifest_sha256") != sha256_file(e02_dir / "manifest.json"):
        raise RuntimeError("E05 was not registered against the current E02 manifest")

    # Bind the three logical fit-specific Q0 baselines to the exact E02 Q0
    # result/sample pair. The runner writes this shared-source record once.
    q0_source_path = run_dir / "sources" / "q0_quantized.json"
    q0_source = json.loads(q0_source_path.read_text())
    q0_result_path = e02_dir / "q0_quantized" / "lm_eval_result.json"
    q0_samples_path = e02_dir / "q0_quantized" / "lm_eval_samples.jsonl.gz"
    if (q0_source.get("source_type") != "e02_reuse" or
            q0_source.get("source_endpoint") != "q0_quantized" or
            q0_source.get("state_sha256") != manifest["q0_state_sha256"] or
            q0_source.get("source_result_sha256") != sha256_file(q0_result_path) or
            q0_source.get("source_samples_sha256") != sha256_file(q0_samples_path)):
        raise RuntimeError("E05 Q0 baseline source record does not match E02 artifacts")

    mapping_paths = sorted((run_dir / "endpoints").glob("*.json"))
    if len(mapping_paths) != 130:
        raise RuntimeError(f"expected 130 endpoint mappings, found {len(mapping_paths)}")
    mappings = {p.stem: json.loads(p.read_text()) for p in mapping_paths}
    q0_hash = manifest["q0_state_sha256"]
    q0_map = mappings["fit0_baseline"]
    q0_result_path, q0_sample_path = result_path_for(run_dir, e02_dir, q0_map)
    q0_result = json.loads(q0_result_path.read_text())
    q0_scores = load_samples(q0_sample_path, q0_result["endpoint"])
    q0_ids = {task: set(q0_scores[task]) for task in TASKS}
    rng = np.random.default_rng(args.seed)

    endpoint_scores = {}
    endpoint_results = {}
    aggregate_checks = []
    for name, mapping in mappings.items():
        result_path, samples_path = result_path_for(run_dir, e02_dir, mapping)
        if not result_path.is_file() or not samples_path.is_file():
            raise FileNotFoundError(f"missing E05/E02 endpoint artifact for {name}")
        result = json.loads(result_path.read_text())
        if result.get("status") != "complete":
            raise RuntimeError(f"incomplete source result for {name}")
        if sha256_file(samples_path) != result.get("samples_sha256"):
            raise RuntimeError(f"sample artifact hash mismatch for {name}")
        if mapping.get("source_type") == "e02_reuse":
            if mapping.get("source_samples_sha256") and mapping["source_samples_sha256"] != sha256_file(samples_path):
                raise RuntimeError(f"E02 reused sample hash mismatch for {name}")
            if mapping.get("source_result_sha256") and mapping["source_result_sha256"] != sha256_file(result_path):
                raise RuntimeError(f"E02 reused result hash mismatch for {name}")
        scores = load_samples(samples_path, result["endpoint"])
        for task in TASKS:
            if set(scores[task]) != q0_ids[task]:
                raise RuntimeError(f"task sample IDs do not align for {name}/{task}")
            mean = float(np.mean(list(scores[task].values())))
            harness_mean = aggregate(result, task)
            aggregate_checks.append({"endpoint": name, "task": task,
                "n": len(scores[task]), "sample_mean": mean,
                "harness_aggregate": harness_mean,
                "absolute_error": abs(mean - harness_mean)})
            if abs(mean - harness_mean) > 1e-8:
                raise RuntimeError(f"per-example metric mean differs from harness for {name}/{task}")
        endpoint_scores[name] = scores
        endpoint_results[name] = result

    # E02 Q0/BF16 baselines are the anchors. The three fit-specific E01 baseline
    # rows must all be the same frozen Q0 state and exact E02 source.
    for fit in FITS:
        m = mappings[f"fit{fit}_baseline"]
        if m.get("state_sha256") != q0_hash or m.get("source_endpoint") != "q0_quantized":
            raise RuntimeError(f"fit baseline is not the frozen Q0 source: fit={fit}")
    bf = mappings["bf16_reference"]
    bf_result_path, bf_sample_path = result_path_for(run_dir, e02_dir, bf)
    bf_result = json.loads(bf_result_path.read_text())
    bf_scores = load_samples(bf_sample_path, bf_result["endpoint"])

    baseline = {}
    for task in TASKS:
        q0 = np.asarray([q0_scores[task][sid] for sid in sorted(q0_ids[task])], dtype=float)
        fp = np.asarray([bf_scores[task][sid] for sid in sorted(q0_ids[task])], dtype=float)
        baseline[task] = {"n": len(q0), "chance": CHANCE[task],
            "q0_accuracy": float(q0.mean()), "bf16_accuracy": float(fp.mean()),
            "bf16_minus_q0_pp": 100 * float((fp-q0).mean())}

    curves = {}
    for task in TASKS:
        curves[task] = {}
        ids = sorted(q0_ids[task])
        q0 = np.asarray([q0_scores[task][sid] for sid in ids], dtype=float)
        for method in METHODS:
            method_curve = {}
            for budget in BUDGETS:
                fit_arrays = []
                fit_rows = []
                selected_fits = []
                selection_deltas = []
                for fit in FITS:
                    name = f"fit{fit}_{method}_b{budget}"
                    mapping = mappings[name]
                    arr = np.asarray([endpoint_scores[name][task][sid] for sid in ids], dtype=float)
                    fit_arrays.append(arr)
                    diff = arr - q0
                    paired = summarize(diff, rng, args.bootstrap_reps)
                    fit_rows.append({"fit_offset": fit, "accuracy": float(arr.mean()),
                        "delta_vs_q0_pp": 100 * float(diff.mean()),
                        "paired_ci95_vs_q0_pp": [100 * paired["ci95_low"], 100 * paired["ci95_high"]]})
                    selected_fits.append(int(mapping.get("e01_selected_budget_per_layer") == budget))
                    # E05 mappings preserve this row's frozen E01 selection delta.
                    selection_deltas.append(float(mapping.get("state_info", {}).get("selection_delta_nll", 0.0)))
                average_by_doc = np.vstack(fit_arrays).mean(axis=0)
                diff = average_by_doc - q0
                paired = summarize(diff, rng, args.bootstrap_reps)
                method_curve[str(budget)] = {
                    "mean_accuracy": float(average_by_doc.mean()),
                    "delta_vs_q0_pp": 100 * float(diff.mean()),
                    "paired_ci95_vs_q0_pp": [100 * paired["ci95_low"], 100 * paired["ci95_high"]],
                    "n_fit_windows": len(FITS), "e01_selected_fit_count": sum(selected_fits),
                    "selection_delta_nll_mean": float(np.mean(selection_deltas)),
                    "per_fit": fit_rows,
                }
            curves[task][method] = method_curve

    matched_budget_pairwise = {}
    for task in TASKS:
        ids = sorted(q0_ids[task])
        for budget in BUDGETS:
            for i, method_a in enumerate(METHODS):
                for method_b in METHODS[i+1:]:
                    arrays_a = [np.asarray([endpoint_scores[f"fit{fit}_{method_a}_b{budget}"][task][sid]
                                            for sid in ids], dtype=float) for fit in FITS]
                    arrays_b = [np.asarray([endpoint_scores[f"fit{fit}_{method_b}_b{budget}"][task][sid]
                                            for sid in ids], dtype=float) for fit in FITS]
                    diff = np.vstack(arrays_a).mean(axis=0) - np.vstack(arrays_b).mean(axis=0)
                    paired = summarize(diff, rng, args.bootstrap_reps)
                    matched_budget_pairwise[f"{task}/b{budget}/{method_a}__minus__{method_b}"] = {
                        "delta_accuracy_pp": 100 * paired["mean"],
                        "ci95_low_pp": 100 * paired["ci95_low"],
                        "ci95_high_pp": 100 * paired["ci95_high"],
                        "bootstrap_replicates": args.bootstrap_reps}

    result = {
        "status": "complete", "experiment": "RQ1-E05-downstream-budget-curves-OPT350M-analysis",
        "run_dir": str(run_dir), "e02_run_dir": str(e02_dir),
        "q0_state_sha256": q0_hash,
        "bootstrap": {"unit": "matched validation documents", "seed": args.seed,
            "reps": args.bootstrap_reps, "interval": "percentile 95%",
            "scope_limit": "conditional on three frozen fit-window patches"},
        "aggregate_crosscheck": {"all_sample_means_match_harness": True,
            "max_absolute_error": max(r["absolute_error"] for r in aggregate_checks),
            "rows": aggregate_checks},
        "baseline_by_task": baseline,
        "curves_by_task_method_budget": curves,
        "matched_budget_pairwise": matched_budget_pairwise,
        "limits": [
            "OPT-350M ordinary-affine Q/K pilot only; no PT2 or larger-model transfer claim.",
            "One frozen random draw per method/fit is evaluated; intervals do not include random-draw uncertainty.",
            "Bootstrap intervals capture document uncertainty conditional on three fixed fit patches, not fit-window variability.",
            "The downstream split does not choose a budget; E01 WikiText-selected budgets are annotation only.",
        ],
    }
    write_json(out_dir / "analysis.json", result)
    (out_dir / "analysis.md").write_text(render_report(result) + "\n")
    print(json.dumps({"status": "complete", "max_sample_aggregate_error": result["aggregate_crosscheck"]["max_absolute_error"],
                      "analysis": str(out_dir / "analysis.md")}, indent=2), flush=True)


def render_report(result):
    lines = ["# RQ1-E05: Downstream Accuracy versus E01 Edit Budget", "",
        "**Status:** complete; all six methods and seven frozen budgets evaluated on four full validation splits.",
        "", "## Baselines", "",
        "| Task | N | Chance | Q0 | BF16 | BF16 − Q0 (pp) |",
        "|---|---:|---:|---:|---:|---:|"]
    for task, r in result["baseline_by_task"].items():
        lines.append(f"| {task} | {r['n']} | {100*r['chance']:.2f}% | {100*r['q0_accuracy']:.2f}% | {100*r['bf16_accuracy']:.2f}% | {r['bf16_minus_q0_pp']:+.2f} |")
    lines.extend(["", "## Budget curves (mean across three fixed fit windows)", "",
        "Cells report downstream Δaccuracy versus Q0 in percentage points with paired document-bootstrap 95% intervals. Budget columns show changed coordinates per layer. The E01-selected budget was chosen on WikiText validation and is marked with `*`; this is only an annotation.", ""])
    header = "| Task | Method | " + " | ".join(f"B={b}" for b in BUDGETS) + " | E01 selected fits |"
    lines.append(header)
    lines.append("|---|---|" + "---:|" * len(BUDGETS) + "---:|")
    for task, methods in result["curves_by_task_method_budget"].items():
        for method, budgets in methods.items():
            cells = []
            selected = []
            for b in BUDGETS:
                r = budgets[str(b)]
                ci = r["paired_ci95_vs_q0_pp"]
                mark = "*" if r["e01_selected_fit_count"] else ""
                cells.append(f"{r['delta_vs_q0_pp']:+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]{mark}")
                if mark:
                    selected.append(f"{b}:{r['e01_selected_fit_count']}/3")
            lines.append(f"| {task} | {method} | " + " | ".join(cells) + " | " + (", ".join(selected) or "—") + " |")
    lines.extend(["", "Per-fit points, complete E01 selection-NLL annotations, and all matched-budget method contrasts are recorded in `analysis.json`. Per-example metric means were required to match lm-eval aggregates; the exact maximum discrepancy is recorded there.",
        "", "## Interpretation limits", "",
        "This is an OPT-350M ordinary-affine pilot. The three fit windows and one frozen random draw do not estimate training-sample or random-draw variability. The curves show downstream accuracy under the registered edits; they do not establish broad capability recovery, deployment savings, or PT² transfer."])
    return "\n".join(lines)


if __name__ == "__main__":
    main()
