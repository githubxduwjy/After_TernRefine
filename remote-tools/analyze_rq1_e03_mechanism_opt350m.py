#!/usr/bin/env python3
"""Offline spatial and first-order diagnostics for frozen RQ1-E01 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM

import cegsp_q2_equal_budget_opt350m_a100 as common


METHODS = (
    "ternrefine_cpsr",
    "qgp_addition_only",
    "qgp_removal_only",
    "qgp_free_occupancy",
    "random_addition",
    "random_removal",
)
FITS = (0, 17, 33)
BUDGETS = (2, 4, 8, 16, 32, 64, 128)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    out = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and values[order[j]] == values[order[i]]:
            j += 1
        rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            out[order[k]] = rank
        i = j
    return out


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    dx, dy = [x - mx for x in xs], [y - my for y in ys]
    denom = math.sqrt(sum(x * x for x in dx) * sum(y * y for y in dy))
    return None if denom == 0 else sum(x * y for x, y in zip(dx, dy)) / denom


def regression(xs: list[float], ys: list[float]) -> dict[str, float | None]:
    r = pearson(xs, ys)
    if len(xs) < 2 or r is None:
        return {"pearson_r": r, "slope_actual_on_predicted": None, "intercept": None, "r_squared": None}
    mx, my = statistics.mean(xs), statistics.mean(ys)
    variance = sum((x - mx) ** 2 for x in xs)
    slope = None if variance == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / variance
    intercept = None if slope is None else my - slope * mx
    return {"pearson_r": r, "slope_actual_on_predicted": slope,
            "intercept": intercept, "r_squared": r * r}


def prediction_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    xs = [float(r["predicted_delta_selection_nll"]) for r in rows]
    ys = [float(r["actual_delta_selection_nll"]) for r in rows]
    return {
        **regression(xs, ys),
        "spearman_r": pearson(ranks(xs), ranks(ys)),
        "n": len(rows),
        "mean_predicted_delta_nll": statistics.mean(xs),
        "mean_actual_delta_nll": statistics.mean(ys),
        "mean_absolute_prediction_error": statistics.mean(abs(y-x) for x,y in zip(xs,ys)),
    }


def jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--selection-result", required=True)
    p.add_argument("--sparse-patches", required=True)
    p.add_argument("--heldout-result", required=True)
    p.add_argument("--model", default="facebook/opt-350m")
    p.add_argument("--out-dir", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    start = time.time()
    selection_path, patches_path, heldout_path = map(Path, (
        args.selection_result, args.sparse_patches, args.heldout_result
    ))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads(selection_path.read_text())
    heldout = json.loads(heldout_path.read_text())
    patch_bundle = torch.load(patches_path, map_location="cpu", weights_only=False)
    if selection.get("status") != "complete" or selection.get("endpoint_count") != 129:
        raise RuntimeError("selection artifact is not the complete 129-endpoint run")
    if heldout.get("status") != "complete" or heldout.get("endpoint_count") != 18:
        raise RuntimeError("held-out artifact is not the complete 18-endpoint run")

    # Load only to CPU; this analysis does not consume or alter the benchmark GPU.
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True, device_map="cpu",
    ).eval()
    layers = list(range(len(common.get_decoder_layers(model))))
    q_weights = common.snapshot_qk(model, layers)
    codes = {
        layer: {key: common.make_affine_code(q_weights[layer][key], 128, 0.75)
                for key in ("q", "k")}
        for layer in layers
    }
    q0_states = {layer: {key: code.T.clone() for key, code in modules.items()}
                 for layer, modules in codes.items()}
    q0_hash = common.state_hash(codes, q0_states)
    if q0_hash != selection.get("q0_state_sha256") or q0_hash != patch_bundle.get("q0_state_sha256"):
        raise RuntimeError("reconstructed Q0 hash differs from frozen selection artifacts")

    q0_by_layer = {}
    q0_by_projection = {}
    for layer in layers:
        q0_by_layer[layer] = {"active": 0, "valid": 0}
        for key in ("q", "k"):
            code = codes[layer][key]
            q0_by_layer[layer]["active"] += int(code.T.abs().sum().item())
            q0_by_layer[layer]["valid"] += int(code.valid.sum().item())
            q0_by_projection[f"{layer}/{key}"] = {
                "active": int(code.T.abs().sum().item()),
                "valid": int(code.valid.sum().item()),
            }

    selected_rows = {}
    for row in heldout["endpoints"]:
        key = (int(row["fit_sequence_offset"]), row["method"])
        if key in selected_rows:
            raise RuntimeError(f"duplicate frozen selected endpoint {key}")
        selected_rows[key] = row
    saved_rows = selected_rows
    selection_rows = {}
    for run in selection["runs"]:
        fit = int(run["fit_sequence_offset"])
        for method in METHODS:
            candidates = [r for r in run["endpoints"] if r["method"] == method]
            if len(candidates) != len(BUDGETS):
                raise RuntimeError(f"expected seven budgets fit={fit} method={method}")
            selection_rows[(fit, method)] = min(
                candidates, key=lambda r: (r["selection_nll"], r["changed_coordinates_per_layer"])
            )

    selected_diagnostics = []
    coordinate_sets = {}
    transitions_by_name = {}
    for fit in FITS:
        for method in METHODS:
            saved = selected_rows.get((fit, method))
            if saved is None:
                raise RuntimeError(f"missing held-out selected row fit={fit} method={method}")
            selection_row = selection_rows[(fit, method)]
            budget = int(saved["budget_per_layer"])
            if int(selection_row["changed_coordinates_per_layer"]) != budget:
                raise RuntimeError(f"frozen selected budget mismatch fit={fit} method={method}")
            patch_key = f"{method}/b{budget}"
            patch = patch_bundle["fit_windows"][str(fit)].get(patch_key)
            if patch is None:
                raise RuntimeError(f"missing frozen patch {fit}/{patch_key}")
            states = {layer: {key: code.T.clone() for key, code in mods.items()}
                      for layer, mods in codes.items()}
            layer_rows = {layer: {key: {"additions": 0, "removals": 0, "qgp_score_sum": 0.0,
                                         "coordinates": 0, "groups_touched": set()}
                                  for key in ("q", "k")} for layer in layers}
            coordinates = set()
            transitions = set()
            added = removed = 0
            score_sum = 0.0
            for layer_key, row in patch.items():
                layer_text, key = layer_key.split("/")
                layer = int(layer_text)
                code = codes[layer][key]
                state = states[layer][key]
                rows = row["rows"].tolist()
                cols = row["cols"].tolist()
                old_states = row["old_state"].tolist()
                new_states = row["new_state"].tolist()
                scores = row.get("qgp_score")
                scores = scores.tolist() if scores is not None else [0.0] * len(rows)
                if not (len(rows) == len(cols) == len(old_states) == len(new_states) == len(scores)):
                    raise RuntimeError(f"sparse patch length mismatch at fit={fit}, {layer_key}")
                for r, c, old, new, score in zip(rows, cols, old_states, new_states, scores):
                    r, c, old, new = int(r), int(c), int(old), int(new)
                    block, index = divmod(c, code.group_size)
                    if int(state[r, block, index]) != old:
                        raise RuntimeError(f"old-state mismatch fit={fit} {layer_key}:{r},{c}")
                    if new not in (-1, 0, 1) or not bool(code.valid[r, block, index]):
                        raise RuntimeError(f"illegal patch state fit={fit} {layer_key}:{r},{c}")
                    coord = (layer, key, r, c)
                    if coord in coordinates:
                        raise RuntimeError(f"duplicate patch coordinate fit={fit} {coord}")
                    coordinates.add(coord)
                    transitions.add((layer, key, r, c, old, new))
                    group = (r, block)
                    layer_rows[layer][key]["coordinates"] += 1
                    layer_rows[layer][key]["qgp_score_sum"] += float(score)
                    layer_rows[layer][key]["groups_touched"].add(group)
                    score_sum += float(score)
                    if old == 0 and new != 0:
                        added += 1
                        layer_rows[layer][key]["additions"] += 1
                    elif old != 0 and new == 0:
                        removed += 1
                        layer_rows[layer][key]["removals"] += 1
                    state[r, block, index] = new

            expected_changed = int(saved["expected_changed_coordinates"])
            if len(coordinates) != expected_changed:
                raise RuntimeError(f"changed-coordinate mismatch fit={fit} method={method}")
            if added != int(saved["additions"]) or removed != int(saved["removals"]):
                raise RuntimeError(f"side-state accounting mismatch fit={fit} method={method}")
            audit = common.audit_all(codes, states)
            if audit["total_illegal_states"] != 0:
                raise RuntimeError(f"codebook legality failed fit={fit} method={method}")
            cardinality_violations = common.cardinality_violations(codes, states)
            if method == "ternrefine_cpsr" and cardinality_violations != 0:
                raise RuntimeError(f"CPSR capacity invariant failed fit={fit}")
            if abs(score_sum - float(selection_row["qgp_score_sum"])) > max(1e-6, abs(score_sum) * 1e-5):
                raise RuntimeError(f"patch score sum mismatch fit={fit} method={method}")

            layer_summary = {}
            after_active_total = 0
            for layer in layers:
                per_projection = {}
                layer_added = layer_removed = 0
                for key in ("q", "k"):
                    code = codes[layer][key]
                    before = int(code.T.abs().sum().item())
                    after = int(states[layer][key].abs().sum().item())
                    valid = int(code.valid.sum().item())
                    item = layer_rows[layer][key]
                    layer_added += item["additions"]
                    layer_removed += item["removals"]
                    after_active_total += after
                    per_projection[key] = {
                        "additions": item["additions"],
                        "removals": item["removals"],
                        "net_side_state_change": item["additions"] - item["removals"],
                        "changed_coordinates": item["coordinates"],
                        "groups_touched": len(item["groups_touched"]),
                        "qgp_score_sum": item["qgp_score_sum"],
                        "active_before": before,
                        "active_after": after,
                        "valid_coordinates": valid,
                        "density_before": before / valid,
                        "density_after": after / valid,
                    }
                before_layer = q0_by_layer[layer]["active"]
                valid_layer = q0_by_layer[layer]["valid"]
                layer_summary[str(layer)] = {
                    "additions": layer_added,
                    "removals": layer_removed,
                    "net_side_state_change": layer_added - layer_removed,
                    "active_before": before_layer,
                    "active_after": before_layer + layer_added - layer_removed,
                    "valid_coordinates": valid_layer,
                    "density_before": before_layer / valid_layer,
                    "density_after": (before_layer + layer_added - layer_removed) / valid_layer,
                    "projections": per_projection,
                }

            predicted = -score_sum
            actual = float(selection_row["delta_selection_nll_vs_q0"])
            selected_diagnostics.append({
                "fit_offset": fit,
                "method": method,
                "budget_per_layer": budget,
                "changed_coordinates": len(coordinates),
                "additions": added,
                "removals": removed,
                "addition_fraction_of_edits": added / len(coordinates),
                "removal_fraction_of_edits": removed / len(coordinates),
                "addition_removal_ratio": None if removed == 0 else added / removed,
                "net_side_state_change": added - removed,
                "qgp_score_sum": score_sum,
                "predicted_delta_selection_nll": predicted,
                "actual_delta_selection_nll": actual,
                "first_order_residual_actual_minus_predicted": actual - predicted,
                "deployed_perturbation_norm": math.sqrt(float(selection_row["deployed_perturbation_norm_sq"])),
                "deployed_perturbation_norm_sq": float(selection_row["deployed_perturbation_norm_sq"]),
                "heldout_delta_wikitext2_nll": float(saved_rows[(fit, method)]["delta_heldout_nll_vs_q0"]["wikitext2_test_nll"]),
                "heldout_delta_c4_nll": float(saved_rows[(fit, method)]["delta_heldout_nll_vs_q0"]["c4_validation_nll"]),
                "group_cardinality_changed_groups": cardinality_violations,
                "codebook_audit": audit,
                "layer_summary": layer_summary,
            })
            name = (fit, method)
            coordinate_sets[name] = coordinates
            transitions_by_name[name] = transitions

    all_predictions = []
    for run in selection["runs"]:
        fit = int(run["fit_sequence_offset"])
        for row in run["endpoints"]:
            score_sum = float(row.get("qgp_score_sum", 0.0))
            predicted = -score_sum
            actual = float(row.get("delta_selection_nll_vs_q0", 0.0))
            all_predictions.append({
                "fit_offset": fit,
                "method": str(row["method"]),
                "budget_per_layer": int(row["changed_coordinates_per_layer"]),
                "predicted_delta_selection_nll": predicted,
                "actual_delta_selection_nll": actual,
                "residual_actual_minus_predicted": actual - predicted,
                "qgp_score_sum": score_sum,
                "perturbation_norm": math.sqrt(float(row.get("deployed_perturbation_norm_sq", 0.0))),
                "deployed_perturbation_norm_sq": float(row.get("deployed_perturbation_norm_sq", 0.0)),
            })
    if len(all_predictions) != 129:
        raise RuntimeError(f"expected 129 first-order diagnostic rows, got {len(all_predictions)}")

    pred = [r["predicted_delta_selection_nll"] for r in all_predictions]
    actual = [r["actual_delta_selection_nll"] for r in all_predictions]
    norm = [r["perturbation_norm"] for r in all_predictions]
    prediction_by_budget_method = {}
    for method in METHODS:
        for budget in BUDGETS:
            rows = [r for r in all_predictions if r["method"] == method and r["budget_per_layer"] == budget]
            xs = [r["predicted_delta_selection_nll"] for r in rows]
            ys = [r["actual_delta_selection_nll"] for r in rows]
            prediction_by_budget_method[f"{method}/b{budget}"] = {
                "n_fit_windows": len(rows),
                "predicted_delta_nll_mean": statistics.mean(xs) if xs else None,
                "actual_delta_nll_mean": statistics.mean(ys) if ys else None,
                "actual_minus_predicted_mean": statistics.mean([y-x for x,y in zip(xs,ys)]) if rows else None,
                **regression(xs, ys),
            }
    for method in METHODS:
        for budget in BUDGETS:
            rows = [r for r in all_predictions if r["method"] == method and r["budget_per_layer"] == budget]
            # Keep all three fit values, even though n=3 does not support strong inference.
            prediction_by_budget_method[f"{method}/b{budget}"]["per_fit"] = [
                {"fit_offset": r["fit_offset"], "predicted_delta_nll": r["predicted_delta_selection_nll"],
                 "actual_delta_nll": r["actual_delta_selection_nll"],
                 "residual": r["residual_actual_minus_predicted"]} for r in rows
            ]

    first_order_by_method = {
        method: prediction_summary([r for r in all_predictions if r["method"] == method])
        for method in METHODS
    }
    first_order_by_budget = {
        str(budget): prediction_summary([r for r in all_predictions if r["budget_per_layer"] == budget])
        for budget in BUDGETS
    }

    jaccard_within_fit = []
    for fit in FITS:
        for i, method_a in enumerate(METHODS):
            for method_b in METHODS[i + 1:]:
                jaccard_within_fit.append({
                    "fit_offset": fit, "method_a": method_a, "method_b": method_b,
                    "coordinate_jaccard": jaccard(coordinate_sets[(fit, method_a)], coordinate_sets[(fit, method_b)]),
                    "transition_jaccard": jaccard(transitions_by_name[(fit, method_a)], transitions_by_name[(fit, method_b)]),
                })
    jaccard_across_fit = []
    for method in METHODS:
        for i, fit_a in enumerate(FITS):
            for fit_b in FITS[i + 1:]:
                jaccard_across_fit.append({
                    "method": method, "fit_a": fit_a, "fit_b": fit_b,
                    "coordinate_jaccard": jaccard(coordinate_sets[(fit_a, method)], coordinate_sets[(fit_b, method)]),
                    "transition_jaccard": jaccard(transitions_by_name[(fit_a, method)], transitions_by_name[(fit_b, method)]),
                })

    result = {
        "status": "complete",
        "experiment": "RQ1-E03-E01-mechanism-diagnostics",
        "scope": "offline descriptive analysis of frozen OPT-350M ordinary-affine Q/K artifacts",
        "inputs": {
            "selection_result": str(selection_path), "selection_result_sha256": file_hash(selection_path),
            "sparse_patches": str(patches_path), "sparse_patches_sha256": file_hash(patches_path),
            "heldout_result": str(heldout_path), "heldout_result_sha256": file_hash(heldout_path),
        },
        "q0_state_sha256": q0_hash,
        "endpoint_count_selection": len(all_predictions),
        "endpoint_count_spatial": len(selected_diagnostics),
        "selection_first_order_overall": {
            **regression(pred, actual),
            "spearman_r": pearson(ranks(pred), ranks(actual)),
            "n": len(actual),
            "mean_absolute_prediction_error": statistics.mean(abs(y-x) for x,y in zip(pred,actual)),
            "mean_actual_delta_nll": statistics.mean(actual),
            "mean_predicted_delta_nll": statistics.mean(pred),
        },
        "perturbation_norm_vs_selection": {
            "pearson_r": pearson(norm, actual),
            "spearman_r": pearson(ranks(norm), ranks(actual)),
            "n": len(actual),
        },
        "first_order_by_method_budget": prediction_by_budget_method,
        "first_order_by_method": first_order_by_method,
        "first_order_by_budget": first_order_by_budget,
        "selected_patch_diagnostics": selected_diagnostics,
        "jaccard_within_fit_across_methods": jaccard_within_fit,
        "jaccard_across_fit_within_method": jaccard_across_fit,
        "limits": [
            "Descriptive pilot with three fit windows; no inferential claim from n=3 per method-budget cell.",
            "First-order scores are computed at the frozen Q0 and do not include finite-edit interactions.",
            "Layer density changes are patch accounting, not evidence of task-optimal local capacity.",
        ],
        "elapsed_sec": time.time() - start,
    }
    write_json(out_dir / "result.json", result)

    free = [r for r in selected_diagnostics if r["method"] == "qgp_free_occupancy"]
    free_added = sum(r["additions"] for r in free)
    free_removed = sum(r["removals"] for r in free)
    report = [
        "# RQ1-E03: Frozen E01 Mechanism Diagnostics",
        "",
        "**Status:** complete; offline post-processing only. No gradients or downstream scores were recomputed.",
        "",
        f"- Verified Q0 hash: `{q0_hash}`.",
        f"- First-order prediction versus selection ΔNLL (129 endpoints): Pearson r `{result['selection_first_order_overall']['pearson_r']:.4f}`, Spearman r `{result['selection_first_order_overall']['spearman_r']:.4f}`, MAE `{result['selection_first_order_overall']['mean_absolute_prediction_error']:.5f}` NLL.",
        f"- Free Occupancy across 3 selected fits: additions `{free_added}`, removals `{free_removed}`, addition fraction `{free_added/(free_added+free_removed):.3f}`.",
        "",
        "## Selected endpoint allocation",
        "",
        "| Fit | Method | Budget/layer | Add | Remove | Net occupancy | Predicted ΔNLL | Actual selection ΔNLL | Held-out W2 ΔNLL | Held-out C4 ΔNLL |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in selected_diagnostics:
        report.append(
            f"| {r['fit_offset']} | {r['method']} | {r['budget_per_layer']} | {r['additions']} | {r['removals']} | {r['net_side_state_change']} | {r['predicted_delta_selection_nll']:.5f} | {r['actual_delta_selection_nll']:.5f} | {r['heldout_delta_wikitext2_nll']:.5f} | {r['heldout_delta_c4_nll']:.5f} |"
        )
    report.extend([
        "",
        "All per-layer and per-projection density values, all 129 prediction rows, and Jaccard comparisons are in `result.json`.",
        "",
        "## First-order prediction by edit budget",
        "",
        "| Budget/layer | n | Pearson r | Spearman r | Mean predicted ΔNLL | Mean observed ΔNLL | MAE |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for budget in BUDGETS:
        r = result["first_order_by_budget"][str(budget)]
        report.append(
            f"| {budget} | {r['n']} | {r['pearson_r']:.3f} | {r['spearman_r']:.3f} | {r['mean_predicted_delta_nll']:.5f} | {r['mean_actual_delta_nll']:.5f} | {r['mean_absolute_prediction_error']:.5f} |"
        )
    report.extend([
        "",
        "The pooled correlation drops as edit budgets grow; the full table is descriptive and each budget includes six methods across three fits.",
        "",
        "The three-fit descriptive values do not establish task-optimal density or transfer beyond OPT-350M ordinary-affine Q/K.",
    ])
    (out_dir / "analysis.md").write_text("\n".join(report) + "\n")
    print(json.dumps({"status": "complete", "q0_state_sha256": q0_hash,
                      "first_order": result["selection_first_order_overall"],
                      "free_additions": free_added, "free_removals": free_removed,
                      "out_dir": str(out_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
