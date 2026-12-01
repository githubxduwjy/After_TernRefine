#!/usr/bin/env python3
"""Evaluate the full frozen E01 budget grid on four downstream tasks."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e02_downstream_opt350m as downstream


METHODS = downstream.METHODS
FITS = (0, 17, 33)
BUDGETS = (2, 4, 8, 16, 32, 64, 128)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = __import__("hashlib").sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--selection-result", required=True)
    p.add_argument("--sparse-patches", required=True)
    p.add_argument("--heldout-result", required=True)
    p.add_argument("--e02-run-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="facebook/opt-350m")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=20261126)
    return p.parse_args()


def clone_q0(q0_states):
    return {layer: {key: state.clone() for key, state in mods.items()}
            for layer, mods in q0_states.items()}


def reconstruct(codes, q0_states, patch):
    states = clone_q0(q0_states)
    additions = removals = changes = 0
    for layer_key, row in patch.items():
        layer_text, key = layer_key.split("/")
        layer = int(layer_text)
        code, state = codes[layer][key], states[layer][key]
        rows, cols = row["rows"].tolist(), row["cols"].tolist()
        olds, news = row["old_state"].tolist(), row["new_state"].tolist()
        if not (len(rows) == len(cols) == len(olds) == len(news)):
            raise RuntimeError(f"bad sparse patch shape in {layer_key}")
        for r, col, old, new in zip(rows, cols, olds, news):
            r, col, old, new = int(r), int(col), int(old), int(new)
            block, index = divmod(col, code.group_size)
            if int(state[r, block, index]) != old:
                raise RuntimeError(f"old-state mismatch {layer_key}:{r},{col}")
            if new not in (-1, 0, 1) or new == old:
                raise RuntimeError(f"illegal ternary transition {layer_key}:{r},{col}")
            additions += int(old == 0 and new != 0)
            removals += int(old != 0 and new == 0)
            state[r, block, index] = new
            changes += 1
    audit = common.audit_all(codes, states)
    if audit["total_illegal_states"]:
        raise RuntimeError("E05 patch contains illegal ternary values")
    return states, {"changed_coordinates": changes, "additions": additions,
        "removals": removals,
        "cardinality_changed_groups": common.cardinality_violations(codes, states),
        "max_codebook_residual": audit["max_codebook_residual"],
        "state_sha256": common.state_hash(codes, states),
        "q0_state_sha256": common.state_hash(codes, q0_states)}


def selected_budget_map(heldout):
    if heldout.get("status") != "complete" or heldout.get("endpoint_count") != 18:
        raise RuntimeError("E01 held-out artifact is not the frozen complete 18-patch run")
    return {(int(row["fit_sequence_offset"]), row["method"]): int(row["budget_per_layer"])
            for row in heldout["endpoints"]}


def eval_new_state(lm_eval, lm, model, codes, states, state_info, state_dir,
                   endpoint_key, device, args):
    started = time.time()
    result_path = state_dir / "lm_eval_result.json"
    samples_path = state_dir / "lm_eval_samples.jsonl.gz"
    if result_path.is_file() and samples_path.is_file():
        prev = json.loads(result_path.read_text())
        if (prev.get("status") == "complete" and
                prev.get("state_info", {}).get("state_sha256") == state_info.get("state_sha256") and
                prev.get("samples_sha256") == sha256_file(samples_path)):
            return prev
    common.apply_affine_patch(model, codes, states)
    state_dir.mkdir(parents=True, exist_ok=True)
    write_json(result_path.with_name("partial.json"), {
        "status": "running", "endpoint": endpoint_key,
        "state_info": state_info, "started_at_unix": time.time()})
    print(f"[RQ1-E05] start state={endpoint_key}", flush=True)
    with torch.no_grad():
        raw = lm_eval.simple_evaluate(
            model=lm, tasks=list(downstream.TASKS), num_fewshot=0, limit=None,
            log_samples=True, bootstrap_iters=1000,
            random_seed=args.seed, numpy_random_seed=args.seed,
            torch_random_seed=args.seed, fewshot_random_seed=args.seed,
        )
    reduced = downstream.reduce_samples(raw.get("samples", {}), samples_path, endpoint_key)
    payload = {
        "status": "complete", "endpoint": endpoint_key, "state_info": state_info,
        "protocol": {"evaluator": "lm-evaluation-harness", "version": lm_eval.__version__,
            "tasks": list(downstream.TASKS), "num_fewshot": 0, "full_split": True,
            "batch_size": args.batch_size, "max_length": args.max_length,
            "seed": args.seed, "limit": None},
        "results": raw.get("results", {}), "versions": raw.get("versions", {}),
        "samples_file": str(samples_path), "samples_sha256": sha256_file(samples_path),
        **reduced, "elapsed_sec": time.time() - started,
    }
    write_json(result_path, payload)
    partial = result_path.with_name("partial.json")
    if partial.exists():
        partial.unlink()
    print(json.dumps({"state": endpoint_key,
        "scores": {task: raw.get("results", {}).get(task, {}).get(
            downstream.PRIMARY_METRIC[task][1]) for task in downstream.TASKS}}, ensure_ascii=False), flush=True)
    del raw
    return payload


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("RQ1-E05 requires CUDA BF16")
    device = torch.device("cuda:0")
    selection_path, patch_path = Path(args.selection_result), Path(args.sparse_patches)
    heldout_path, e02_dir = Path(args.heldout_result), Path(args.e02_run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads(selection_path.read_text())
    heldout = json.loads(heldout_path.read_text())
    patches = torch.load(patch_path, map_location="cpu", weights_only=False)
    e02_manifest = json.loads((e02_dir / "manifest.json").read_text())
    if selection.get("status") != "complete" or selection.get("endpoint_count") != 129:
        raise RuntimeError("E01 selection artifact is not the complete frozen 129-row run")
    if patches.get("q0_state_sha256") != selection.get("q0_state_sha256"):
        raise RuntimeError("E01 sparse patch bundle Q0 hash mismatch")
    if e02_manifest.get("status") != "complete" or len(e02_manifest.get("completed_endpoints", [])) != 20:
        raise RuntimeError("E02 full benchmark results are incomplete")
    if e02_manifest.get("q0_state_sha256") != selection.get("q0_state_sha256"):
        raise RuntimeError("E02 and E01 Q0 hashes differ")
    selected_budget = selected_budget_map(heldout)
    selected_source = {f"fit{fit}_{method}": budget
                       for (fit, method), budget in selected_budget.items()}

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True).to(device).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    weights = common.snapshot_qk(model, layers)
    codes = {layer: {key: common.make_affine_code(weights[layer][key], 128, 0.75)
                     for key in ("q", "k")} for layer in layers}
    q0_states = {layer: {key: code.T.clone() for key, code in mods.items()}
                 for layer, mods in codes.items()}
    q0_hash = common.state_hash(codes, q0_states)
    if q0_hash != selection["q0_state_sha256"]:
        raise RuntimeError("reconstructed Q0 hash differs from E01")
    common.apply_affine_patch(model, codes, q0_states)
    q0_deployed_hash = downstream.sha256_qweights(common.snapshot_qk(model, layers))
    if q0_deployed_hash != selection.get("q0_deployed_weight_sha256"):
        raise RuntimeError("deployed Q0 weight hash differs from E01")

    downstream.patch_lm_eval_text_only_imports()
    from lm_eval.models.huggingface import HFLM
    import lm_eval
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size,
              max_length=args.max_length, add_bos_token=False)

    e02_by_hash = {q0_hash: "q0_quantized"}
    for run in selection["runs"]:
        fit = int(run["fit_sequence_offset"])
        for method in METHODS:
            if (fit, method) not in selected_budget:
                continue
            row = next(r for r in run["endpoints"] if r["method"] == method and
                       int(r["changed_coordinates_per_layer"]) == selected_budget[(fit, method)])
            e02_by_hash[row["state_sha256"]] = f"fit{fit}_{method}"
    bf16_result_path = e02_dir / "bf16_reference" / "lm_eval_result.json"
    bf16_samples_path = e02_dir / "bf16_reference" / "lm_eval_samples.jsonl.gz"
    if not bf16_result_path.is_file() or not bf16_samples_path.is_file():
        raise FileNotFoundError("E02 BF16 baseline result/sample files are missing")

    endpoint_rows = []
    for run in selection["runs"]:
        fit = int(run["fit_sequence_offset"])
        rows = run.get("endpoints", [])
        if len(rows) != 43:
            raise RuntimeError(f"expected 43 E01 rows at fit={fit}, got {len(rows)}")
        baseline_row = next(r for r in rows if r["method"] == "baseline")
        endpoint_rows.append({"endpoint": f"fit{fit}_baseline", "fit_offset": fit,
            "method": "baseline", "budget_per_layer": 0,
            "state_sha256": q0_hash, "expected_changed_coordinates": 0,
            "expected_additions": 0, "expected_removals": 0,
            "selection_delta_nll": 0.0, "patch": {}, "e01_row": baseline_row})
        for method in METHODS:
            for budget in BUDGETS:
                row = next((r for r in rows if r["method"] == method and
                            int(r["changed_coordinates_per_layer"]) == budget), None)
                if row is None:
                    raise RuntimeError(f"missing E01 row fit={fit}/{method}/b{budget}")
                patch_key = f"{method}/b{budget}"
                patch = patches["fit_windows"][str(fit)].get(patch_key)
                if patch is None:
                    raise RuntimeError(f"missing E01 patch fit={fit}/{patch_key}")
                endpoint_rows.append({"endpoint": f"fit{fit}_{method}_b{budget}",
                    "fit_offset": fit, "method": method, "budget_per_layer": budget,
                    "state_sha256": row["state_sha256"],
                    "expected_changed_coordinates": int(row["changed_coordinates"]),
                    "expected_additions": int(row["additions"]),
                    "expected_removals": int(row["removals"]),
                    "selection_delta_nll": float(row["delta_selection_nll_vs_q0"]),
                    "patch": patch, "e01_row": row})
    if len(endpoint_rows) != 129:
        raise RuntimeError(f"expected 129 logical E01 endpoints, got {len(endpoint_rows)}")

    run_manifest = {
        "status": "running", "experiment": "RQ1-E05-downstream-budget-curves-OPT350M",
        "config": vars(args), "q0_state_sha256": q0_hash,
        "e01_selection_sha256": sha256_file(selection_path),
        "e01_sparse_patches_sha256": sha256_file(patch_path),
        "e01_heldout_sha256": sha256_file(heldout_path),
        "e02_manifest_sha256": sha256_file(e02_dir / "manifest.json"),
        "tasks": list(downstream.TASKS), "primary_metrics": downstream.PRIMARY_METRIC,
        "logical_e01_endpoint_count": 129, "expected_endpoint_count": 130,
        "endpoints": ["bf16_reference"] + [r["endpoint"] for r in endpoint_rows],
        "completed_endpoints": [], "completed_states": [], "started_at_unix": time.time(),
    }
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        for key in ("q0_state_sha256", "e01_selection_sha256", "e01_sparse_patches_sha256", "e02_manifest_sha256"):
            if old.get(key) != run_manifest[key]:
                raise RuntimeError(f"refusing to resume E05 with changed input {key}")
        run_manifest["completed_endpoints"] = old.get("completed_endpoints", [])
        run_manifest["completed_states"] = old.get("completed_states", [])
    write_json(manifest_path, run_manifest)

    # The BF16 and Q0 baselines, plus E01's 18 validation-selected endpoints,
    # are reused from the already validated E02 run.
    e02_sources = {"bf16_reference": "bf16_reference", "q0_quantized": "q0_quantized"}
    for endpoint, source in e02_sources.items():
        result_path = e02_dir / source / "lm_eval_result.json"
        samples_path = e02_dir / source / "lm_eval_samples.jsonl.gz"
        result = json.loads(result_path.read_text())
        if result.get("status") != "complete" or not samples_path.is_file() or \
                result.get("samples_sha256") != sha256_file(samples_path):
            raise RuntimeError(f"E02 baseline artifacts fail verification: {source}")
        mapping = {
            "endpoint": endpoint, "source_type": "e02_reuse", "source_endpoint": source,
            "state_sha256": None if endpoint == "bf16_reference" else q0_hash,
            "source_result_sha256": sha256_file(result_path),
            "source_samples_sha256": sha256_file(samples_path), "complete": True}
        if endpoint == "bf16_reference":
            write_json(out_dir / "endpoints" / f"{endpoint}.json", mapping)
            if endpoint not in run_manifest["completed_endpoints"]:
                run_manifest["completed_endpoints"].append(endpoint)
        else:
            write_json(out_dir / "sources" / f"{endpoint}.json", mapping)
    for baseline_state in ("bf16_reference", q0_hash):
        if baseline_state not in run_manifest["completed_states"]:
            run_manifest["completed_states"].append(baseline_state)

    start_at = time.time()
    for item in endpoint_rows:
        endpoint = item["endpoint"]
        state_info = {k: item[k] for k in ("fit_offset", "method", "budget_per_layer",
            "expected_changed_coordinates", "expected_additions", "expected_removals",
            "selection_delta_nll")}
        if item["method"] == "baseline":
            state_info.update({"changed_coordinates": 0, "additions": 0, "removals": 0,
                               "state_sha256": q0_hash, "q0_state_sha256": q0_hash})
            mapping = {"endpoint": endpoint, "source_type": "e02_reuse",
                "source_endpoint": "q0_quantized", "state_sha256": q0_hash,
                "state_info": state_info, "selected_by_e01_validation": False,
                "complete": True}
        else:
            states, info = reconstruct(codes, q0_states, item["patch"])
            info.update(state_info)
            if info["state_sha256"] != item["state_sha256"]:
                raise RuntimeError(f"E01 patch state hash mismatch {endpoint}")
            if info["changed_coordinates"] != item["expected_changed_coordinates"] or \
                    info["changed_coordinates"] != item["budget_per_layer"] * len(layers):
                raise RuntimeError(f"E01 patch changed-coordinate count mismatch {endpoint}")
            if info["additions"] != item["expected_additions"] or info["removals"] != item["expected_removals"]:
                raise RuntimeError(f"E01 patch addition/removal accounting mismatch {endpoint}")
            if item["method"] == "ternrefine_cpsr" and info["cardinality_changed_groups"] != 0:
                raise RuntimeError(f"CPSR capacity invariant failed for {endpoint}")
            chosen_budget = selected_budget.get((item["fit_offset"], item["method"]))
            is_selected = chosen_budget == item["budget_per_layer"]
            if is_selected:
                source = f"fit{item['fit_offset']}_{item['method']}"
                e02_result_path = e02_dir / source / "lm_eval_result.json"
                e02_samples_path = e02_dir / source / "lm_eval_samples.jsonl.gz"
                e02_result = json.loads(e02_result_path.read_text())
                if (e02_result.get("status") != "complete" or
                    e02_result.get("state_info", {}).get("state_sha256") != info["state_sha256"] or
                    not e02_samples_path.is_file() or
                    e02_result.get("samples_sha256") != sha256_file(e02_samples_path)):
                    raise RuntimeError(f"selected E02 reuse failed for {endpoint}")
                source_type, source_endpoint = "e02_reuse", source
            elif info["state_sha256"] in e02_by_hash:
                source_type, source_endpoint = "e02_reuse", e02_by_hash[info["state_sha256"]]
            else:
                state_dir = out_dir / "states" / info["state_sha256"][:16]
                eval_new_state(lm_eval, lm, model, codes, states, info, state_dir,
                               info["state_sha256"], device, args)
                source_type, source_endpoint = "e05_state", info["state_sha256"]
                if info["state_sha256"] not in run_manifest["completed_states"]:
                    run_manifest["completed_states"].append(info["state_sha256"])
            mapping = {"endpoint": endpoint, "source_type": source_type,
                "source_endpoint": source_endpoint, "state_sha256": info["state_sha256"],
                "state_info": info, "selected_by_e01_validation": is_selected,
                "e01_selected_budget_per_layer": chosen_budget, "complete": True}
        write_json(out_dir / "endpoints" / f"{endpoint}.json", mapping)
        if endpoint not in run_manifest["completed_endpoints"]:
            run_manifest["completed_endpoints"].append(endpoint)
        write_json(manifest_path, run_manifest)
        print(f"[RQ1-E05] complete endpoint={endpoint} source={mapping['source_type']} selected={mapping.get('selected_by_e01_validation', False)}", flush=True)
    run_manifest["status"] = "complete"
    run_manifest["elapsed_sec"] = time.time() - start_at
    run_manifest["completed_at_unix"] = time.time()
    write_json(manifest_path, run_manifest)
    print(json.dumps({"status": "complete", "endpoints": len(run_manifest["completed_endpoints"]),
                      "unique_states": len(run_manifest["completed_states"]),
                      "out_dir": str(out_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
