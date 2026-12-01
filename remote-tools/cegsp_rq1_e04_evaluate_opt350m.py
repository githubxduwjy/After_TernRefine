#!/usr/bin/env python3
"""Full downstream and W2/C4 evaluation for selected RQ1-E04 patches."""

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
import cegsp_rq1_e01_heldout_opt350m as heldout
import cegsp_rq1_e02_downstream_opt350m as downstream


TASKS = downstream.TASKS
METHODS = downstream.METHODS


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--selection-dir", required=True,
                   help="completed RQ1-E04 gradient selection directory")
    p.add_argument("--selection-result", required=True,
                   help="frozen RQ1-E01 first-pass result.json")
    p.add_argument("--heldout-result", required=True,
                   help="frozen RQ1-E01 W2/C4 held-out result.json")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="facebook/opt-350m")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=20261127)
    return p.parse_args()


def reconstruct_patch(codes, q0_states, patch):
    states = {layer: {key: code.T.clone() for key, code in mods.items()}
              for layer, mods in codes.items()}
    additions = removals = changed = 0
    for layer_key, row in patch.items():
        layer_text, key = layer_key.split("/")
        layer = int(layer_text)
        code, state = codes[layer][key], states[layer][key]
        rows = row["rows"].tolist()
        cols = row["cols"].tolist()
        olds = row["old_state"].tolist()
        news = row["new_state"].tolist()
        if not (len(rows) == len(cols) == len(olds) == len(news)):
            raise RuntimeError(f"corrupt sparse patch row {layer_key}")
        for r, col, old, new in zip(rows, cols, olds, news):
            r, col, old, new = int(r), int(col), int(old), int(new)
            block, index = divmod(col, code.group_size)
            if int(state[r, block, index]) != old:
                raise RuntimeError(f"stale patch transition {layer_key}:{r},{col}")
            if new not in (-1, 0, 1) or new == old:
                raise RuntimeError(f"illegal ternary transition {layer_key}:{r},{col}")
            additions += int(old == 0 and new != 0)
            removals += int(old != 0 and new == 0)
            changed += 1
            state[r, block, index] = new
    audit = common.audit_all(codes, states)
    if audit["total_illegal_states"]:
        raise RuntimeError("E04 selected patch contains illegal ternary states")
    return states, {"additions": additions, "removals": removals,
                    "changed_coordinates": changed,
                    "cardinality_changed_groups": common.cardinality_violations(codes, states),
                    "max_codebook_residual": audit["max_codebook_residual"],
                    "q0_state_sha256": common.state_hash(codes, q0_states),
                    "state_sha256": common.state_hash(codes, states)}


def load_selected_endpoints(selection_dir: Path):
    manifest = json.loads((selection_dir / "manifest.json").read_text())
    if manifest.get("status") != "complete" or len(manifest.get("completed_conditions", [])) != 8:
        raise RuntimeError("E04 selection stage must be complete for all eight conditions")
    endpoints = []
    for task in ("hellaswag", "piqa"):
        for objective in ("lm", "task"):
            for size in (128, 256):
                condition_dir = selection_dir / task / objective / f"n{size}"
                result = json.loads((condition_dir / "result.json").read_text())
                patches = torch.load(condition_dir / "patches.pt", map_location="cpu", weights_only=False)
                if patches.get("q0_state_sha256") != manifest.get("q0_state_sha256"):
                    raise RuntimeError(f"E04 condition Q0 mismatch: {task}/{objective}/n{size}")
                for selected in result["selected_endpoints"]:
                    ep = selected["endpoint"]
                    patch = patches["selected"].get(ep)
                    if patch is None:
                        raise RuntimeError(f"missing selected E04 patch: {ep}")
                    endpoints.append({**selected, "target_task": task,
                        "objective": objective, "calibration_size": size,
                        "patch": patch, "condition_dir": str(condition_dir)})
    if len(endpoints) != 48:
        raise RuntimeError(f"expected 48 selected E04 endpoints, got {len(endpoints)}")
    return manifest, endpoints


def build_c4_from_frozen_rows(tokenizer, rows_path: Path, seq_len: int, batch_size: int,
                              n_batches: int, expected_meta: dict[str, Any]):
    """Rebuild the exact E01 C4 token prefix from its saved source rows."""
    import hashlib

    raw = rows_path.read_bytes()
    raw_hash = hashlib.sha256(raw).hexdigest()
    if expected_meta.get("raw_rows_sha256") and raw_hash != expected_meta["raw_rows_sha256"]:
        raise RuntimeError("saved C4 raw rows differ from frozen E01 source")
    needed = n_batches * batch_size * (seq_len + 1)
    chunks, count = [], 0
    records = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    for row in records:
        text = row.get("text", "")
        if not isinstance(text, str) or not text.strip():
            continue
        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cpu()
        if ids.numel():
            chunks.append(ids)
            count += int(ids.numel())
        if count >= needed:
            break
    if count < needed:
        raise RuntimeError(f"saved C4 rows provide {count} tokens; need {needed}")
    tokens = torch.cat(chunks, dim=0)[:needed].contiguous()
    batches = [row.clone() for row in tokens.view(n_batches, batch_size, seq_len + 1).unbind(0)]
    return batches, {
        "dataset": "allenai/c4", "config": "en", "split": "validation",
        "sequence_length": seq_len, "batch_size": batch_size, "batch_count": n_batches,
        "target_tokens": n_batches * batch_size * seq_len,
        "token_ids_sha256": heldout.sha256_tensor(tokens),
        "raw_rows_path": str(rows_path), "raw_rows_sha256": raw_hash,
        "row_count_fetched": len(records),
        "first_row_idx": records[0].get("row_idx") if records else None,
        "last_row_idx": records[-1].get("row_idx") if records else None,
    }


def eval_endpoint(lm_eval, lm, model, codes, states, state_dir, endpoint, q0_deployed_hash,
                  w2_batches, c4_batches, device, args, state_info):
    started = time.time()
    state_dir.mkdir(parents=True, exist_ok=True)
    result_path = state_dir / "result.json"
    samples_path = state_dir / "lm_eval_samples.jsonl.gz"
    if result_path.exists() and samples_path.exists():
        previous = json.loads(result_path.read_text())
        if previous.get("status") == "complete":
            return previous
    if endpoint != "bf16_reference":
        common.apply_affine_patch(model, codes, states)
    deployed_hash = downstream.sha256_qweights(common.snapshot_qk(model, sorted(codes)))
    if endpoint == "q0_quantized" and deployed_hash != q0_deployed_hash:
        raise RuntimeError("deployed Q0 weights differ from frozen E01")
    write_json(state_dir / "partial.json", {"status": "running", "endpoint": endpoint,
        "state_info": state_info, "started_at_unix": time.time()})
    print(f"[RQ1-E04-EVAL] start endpoint={endpoint}", flush=True)
    with torch.no_grad():
        raw = lm_eval.simple_evaluate(
            model=lm, tasks=list(TASKS), num_fewshot=0, limit=None,
            log_samples=True, bootstrap_iters=1000,
            random_seed=args.seed, numpy_random_seed=args.seed,
            torch_random_seed=args.seed, fewshot_random_seed=args.seed,
        )
    samples_summary = downstream.reduce_samples(raw.get("samples", {}), samples_path, endpoint)
    w2_nll = common.evaluate_nll(model, w2_batches, device)
    c4_nll = common.evaluate_nll(model, c4_batches, device)
    if not all(math.isfinite(x) for x in (w2_nll, c4_nll)):
        raise RuntimeError(f"nonfinite E04 language-model retention for {endpoint}")
    payload = {
        "status": "complete", "endpoint": endpoint, "state_info": state_info,
        "deployed_qk_weight_sha256": deployed_hash,
        "protocol": {"evaluator": "lm-evaluation-harness", "version": lm_eval.__version__,
            "tasks": list(TASKS), "num_fewshot": 0, "full_split": True,
            "batch_size": args.batch_size, "max_length": args.max_length,
            "seed": args.seed, "log_samples": True},
        "task_results": raw.get("results", {}), "task_versions": raw.get("versions", {}),
        "wikitext2_test_nll": w2_nll, "c4_validation_nll": c4_nll,
        "samples_file": str(samples_path),
        "samples_sha256": downstream.sha256_file(samples_path),
        **samples_summary, "elapsed_sec": time.time() - started,
    }
    # Keep only task aggregates and reduced per-example scores; release the harness payload.
    write_json(result_path, payload)
    partial = state_dir / "partial.json"
    if partial.exists():
        partial.unlink()
    print(json.dumps({"endpoint": endpoint,
        "tasks": {t: raw.get("results", {}).get(t, {}).get(downstream.PRIMARY_METRIC[t]) for t in TASKS},
        "w2_nll": w2_nll, "c4_nll": c4_nll}, ensure_ascii=False), flush=True)
    del raw
    return payload


def main():
    args = parse_args()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("RQ1-E04 full evaluation requires CUDA BF16")
    device = torch.device("cuda:0")
    selection_dir, out_dir = Path(args.selection_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    selection_manifest, endpoints = load_selected_endpoints(selection_dir)
    e01_selection = json.loads(Path(args.selection_result).read_text())
    e01_heldout = json.loads(Path(args.heldout_result).read_text())
    if selection_manifest.get("q0_state_sha256") != e01_selection.get("q0_state_sha256"):
        raise RuntimeError("E04 selection and E01 Q0 hashes differ")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    from datasets import load_dataset
    test_ds = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    w2_batches, w2_meta = heldout.make_test_batches(
        tokenizer, heldout.joined_text(test_ds), batch_size=16, seq_len=128)
    c4_rows_path = Path(args.heldout_result).parent / "c4_validation_rows.jsonl"
    if not c4_rows_path.is_file():
        raise FileNotFoundError(f"frozen E01 C4 source rows are missing: {c4_rows_path}")
    c4_batches, c4_source_meta = build_c4_from_frozen_rows(
        tokenizer, c4_rows_path, seq_len=128, batch_size=16, n_batches=128,
        expected_meta=e01_heldout["data"]["c4_validation"])
    w2_expected = e01_heldout["data"]["wikitext2_test"]
    c4_expected = e01_heldout["data"]["c4_validation"]
    if w2_meta["token_ids_sha256"] != w2_expected["token_ids_sha256"]:
        raise RuntimeError("recreated WikiText-2 test token stream differs from frozen E01")
    c4_hash = c4_source_meta["token_ids_sha256"]
    if c4_hash != c4_expected["token_ids_sha256"]:
        raise RuntimeError("recreated C4 validation prefix differs from frozen E01")

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True).to(device).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    weights = common.snapshot_qk(model, layers)
    codes = {layer: {key: common.make_affine_code(weights[layer][key], 128, 0.75)
                     for key in ("q", "k")} for layer in layers}
    q0_states = {layer: {key: code.T.clone() for key, code in modules.items()}
                 for layer, modules in codes.items()}
    q0_hash = common.state_hash(codes, q0_states)
    if q0_hash != e01_selection.get("q0_state_sha256"):
        raise RuntimeError("reconstructed E01 Q0 state hash mismatch")
    q0_deployed_hash = e01_selection.get("q0_deployed_weight_sha256")

    downstream.patch_lm_eval_text_only_imports()
    from lm_eval.models.huggingface import HFLM
    import lm_eval
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size,
              max_length=args.max_length, add_bos_token=False)

    run_manifest = {
        "status": "running", "experiment": "RQ1-E04-full-evaluation-OPT350M",
        "config": vars(args), "q0_state_sha256": q0_hash,
        "e01_selection_result_sha256": downstream.sha256_file(Path(args.selection_result)),
        "e01_heldout_result_sha256": downstream.sha256_file(Path(args.heldout_result)),
        "selection_manifest_sha256": downstream.sha256_file(selection_dir / "manifest.json"),
        "wikitext2_test_tokens": w2_meta, "c4_validation_tokens": {
            **c4_expected, "recreated_token_ids_sha256": c4_hash,
            "source": c4_source_meta},
        "task_splits": {"hellaswag": "validation", "piqa": "validation",
                         "arc_easy": "validation", "winogrande": "validation"},
        "expected_selected_endpoints": 48, "completed_selected_endpoints": [],
        "completed_states": [], "started_at_unix": time.time(),
    }
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old.get("q0_state_sha256") != q0_hash:
            raise RuntimeError("refusing resume with a different Q0 state")
        run_manifest["completed_states"] = old.get("completed_states", [])
        run_manifest["completed_selected_endpoints"] = old.get("completed_selected_endpoints", [])
    write_json(manifest_path, run_manifest)

    state_cache = {}
    # Full-precision reference is scored before mutating the model to Q0.
    bf16_dir = out_dir / "baselines" / "bf16_reference"
    bf16_info = {"kind": "original_bf16_reference", "state_sha256": None}
    bf16_result = eval_endpoint(lm_eval, lm, model, codes, q0_states, bf16_dir,
        "bf16_reference", q0_deployed_hash, w2_batches, c4_batches, device, args, bf16_info)
    state_cache["bf16_reference"] = bf16_result
    common.apply_affine_patch(model, codes, q0_states)
    q0_deployed_actual = downstream.sha256_qweights(common.snapshot_qk(model, layers))
    if q0_deployed_actual != q0_deployed_hash:
        raise RuntimeError("deployed Q0 weight hash differs from frozen E01")
    q0_info = {"kind": "q0_quantized", "state_sha256": q0_hash,
               "changed_coordinates": 0, "additions": 0, "removals": 0}
    q0_result = eval_endpoint(lm_eval, lm, model, codes, q0_states,
        out_dir / "states" / q0_hash[:16], "q0_quantized", q0_deployed_hash,
        w2_batches, c4_batches, device, args, q0_info)
    state_cache[q0_hash] = q0_result
    for baseline_state in ("bf16_reference", q0_hash):
        if baseline_state not in run_manifest["completed_states"]:
            run_manifest["completed_states"].append(baseline_state)

    for item in endpoints:
        endpoint = item["endpoint"]
        budget = int(item["budget_per_layer"])
        patch = item["patch"]
        states, info = reconstruct_patch(codes, q0_states, patch)
        expected = 0 if budget == 0 else budget * len(layers)
        if info["changed_coordinates"] != expected:
            raise RuntimeError(f"selected patch count mismatch for {endpoint}")
        if info["state_sha256"] != item["state_sha256"]:
            raise RuntimeError(f"selected patch hash mismatch for {endpoint}")
        if item["method"] == "ternrefine_cpsr" and info["cardinality_changed_groups"] != 0:
            raise RuntimeError(f"CPSR capacity invariant failed for {endpoint}")
        state_key = info["state_sha256"]
        state_dir = out_dir / "states" / state_key[:16]
        if state_key not in state_cache:
            state_cache[state_key] = eval_endpoint(
                lm_eval, lm, model, codes, states, state_dir, state_key,
                q0_deployed_hash, w2_batches, c4_batches, device, args,
                {**info, "kind": "selected_sparse_patch"})
            if state_key not in run_manifest["completed_states"]:
                run_manifest["completed_states"].append(state_key)
        endpoint_dir = out_dir / "endpoints"
        endpoint_dir.mkdir(parents=True, exist_ok=True)
        write_json(endpoint_dir / f"{endpoint}.json", {
            **{k: v for k, v in item.items() if k != "patch"},
            "patch_state_info": info, "state_cache_key": state_key,
            "state_result_file": str(state_dir / "result.json") if state_key != q0_hash
                else str(out_dir / "states" / q0_hash[:16] / "result.json"),
        })
        if endpoint not in run_manifest["completed_selected_endpoints"]:
            run_manifest["completed_selected_endpoints"].append(endpoint)
        write_json(manifest_path, run_manifest)
        print(f"[RQ1-E04-EVAL] complete selected endpoint={endpoint} budget={budget} state={state_key[:16]}", flush=True)
    run_manifest["status"] = "complete"
    run_manifest["completed_at_unix"] = time.time()
    write_json(manifest_path, run_manifest)
    print(json.dumps({"status": "complete", "selected_endpoints": 48,
                      "unique_states": len(state_cache), "out_dir": str(out_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
