#!/usr/bin/env python3
"""Evaluate frozen RQ1-E01 OPT-350M patches on standard zero-shot tasks."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e01_heldout_opt350m as heldout


METHODS = (
    "ternrefine_cpsr",
    "qgp_addition_only",
    "qgp_removal_only",
    "qgp_free_occupancy",
    "random_addition",
    "random_removal",
)
TASKS = ("hellaswag", "piqa", "arc_easy", "winogrande")
PRIMARY_METRIC = {
    "hellaswag": "acc_norm",
    "piqa": "acc_norm",
    "arc_easy": "acc_norm",
    "winogrande": "acc",
}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def patch_lm_eval_text_only_imports() -> None:
    # lm-eval 0.4.9 may eagerly look for this symbol in older Transformers
    # builds even though all selected tasks are text-only.
    import transformers

    if not hasattr(transformers, "AutoModelForVision2Seq"):
        class _UnavailableVisionModel:
            pass
        transformers.AutoModelForVision2Seq = _UnavailableVisionModel


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_qweights(weights: dict[int, dict[str, torch.Tensor]]) -> str:
    h = hashlib.sha256()
    for layer in sorted(weights):
        for key in ("q", "k"):
            h.update(f"L{layer}.{key}".encode())
            h.update(weights[layer][key].contiguous().numpy().tobytes())
    return h.hexdigest()


def find_task_samples(samples: dict[str, Any], task: str) -> list[tuple[str, dict[str, Any]]]:
    rows = []
    for key, values in samples.items():
        if key == task or key.startswith(task + "_") or key.startswith(task + ":"):
            if isinstance(values, list):
                rows.extend((key, row) for row in values if isinstance(row, dict))
    return rows


def reduce_samples(samples: dict[str, Any], out_path: Path, endpoint: str) -> dict[str, Any]:
    counts: dict[str, int] = {}
    ids_hash = hashlib.sha256()
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for task in TASKS:
            rows = find_task_samples(samples, task)
            if not rows:
                raise RuntimeError(f"lm-eval did not return logged samples for task={task}")
            metric = PRIMARY_METRIC[task]
            for task_key, row in rows:
                metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
                value = row.get(metric, metrics.get(metric))
                if value is None or not math.isfinite(float(value)):
                    raise RuntimeError(f"missing/nonfinite {metric} in {task_key} sample {row.get('doc_id')}")
                doc_id = row.get("doc_id")
                doc_hash = row.get("doc_hash")
                sample_id = str(doc_hash or f"{task_key}:{doc_id}")
                record = {
                    "endpoint": endpoint,
                    "task": task,
                    "task_key": task_key,
                    "sample_id": sample_id,
                    "doc_id": doc_id,
                    "metric": metric,
                    "score": float(value),
                }
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                ids_hash.update(f"{task}\t{sample_id}\t{float(value):.12g}\n".encode())
                counts[task] = counts.get(task, 0) + 1
    return {"sample_count_by_task": counts, "paired_sample_scores_sha256": ids_hash.hexdigest()}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--selection-result", required=True)
    p.add_argument("--heldout-result", required=True)
    p.add_argument("--selected-patches", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="facebook/opt-350m")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--seed", type=int, default=20261126)
    p.add_argument("--smoke-limit", type=int, default=0,
                   help="Technical smoke only; scores are excluded from registered results.")
    return p.parse_args()


def selected_endpoints(first_pass: dict[str, Any], heldout_result: dict[str, Any], patches: dict[str, Any]):
    if first_pass.get("status") != "complete" or first_pass.get("endpoint_count") != 129:
        raise RuntimeError("RQ1-E01 selection artifact is not the complete frozen 129-endpoint run")
    if heldout_result.get("status") != "complete" or heldout_result.get("endpoint_count") != 18:
        raise RuntimeError("RQ1-E01 held-out artifact is not the complete frozen 18-patch run")
    if patches.get("q0_state_sha256") != first_pass.get("q0_state_sha256"):
        raise RuntimeError("selected-patch bundle does not identify the E01 Q0 state")

    observed = {}
    for row in heldout_result["endpoints"]:
        key = (int(row["fit_sequence_offset"]), str(row["method"]))
        if key in observed:
            raise RuntimeError(f"duplicate held-out selected endpoint {key}")
        observed[key] = row

    endpoints = []
    for run in first_pass["runs"]:
        fit = int(run["fit_sequence_offset"])
        for method in METHODS:
            candidates = [r for r in run["endpoints"] if r["method"] == method]
            if len(candidates) != 7:
                raise RuntimeError(f"expected seven frozen budgets for fit={fit}, method={method}")
            best = min(candidates, key=lambda r: (r["selection_nll"], r["changed_coordinates_per_layer"]))
            saved = observed.get((fit, method))
            if saved is None:
                raise RuntimeError(f"held-out artifact lacks fit={fit}, method={method}")
            budget = int(best["changed_coordinates_per_layer"])
            if int(saved["budget_per_layer"]) != budget:
                raise RuntimeError(f"frozen budget mismatch for fit={fit}, method={method}")
            patch_key = f"fit{fit}/{method}/b{budget}"
            patch = patches.get("selected_endpoints", {}).get(patch_key)
            if patch is None:
                raise RuntimeError(f"selected sparse patch missing: {patch_key}")
            endpoints.append({
                "endpoint": f"fit{fit}_{method}",
                "fit_offset": fit,
                "method": method,
                "budget_per_layer": budget,
                "expected_changed_coordinates": int(best["changed_coordinates"]),
                "expected_additions": int(best["additions"]),
                "expected_removals": int(best["removals"]),
                "patch_key": patch_key,
                "patch": patch,
            })
    if len(endpoints) != 18:
        raise RuntimeError(f"expected 18 patches; reconstructed {len(endpoints)}")
    return endpoints


def verify_patch(codes, q0_states, item):
    states, changed = heldout.reconstruct_patch(codes, q0_states, item["patch"])
    if changed != item["expected_changed_coordinates"]:
        raise RuntimeError(f"changed-coordinate count mismatch for {item['endpoint']}")
    audit = common.audit_all(codes, states)
    if audit["total_illegal_states"] != 0:
        raise RuntimeError(f"illegal ternary states in {item['endpoint']}")
    if item["method"] == "ternrefine_cpsr" and common.cardinality_violations(codes, states) != 0:
        raise RuntimeError(f"CPSR group-cardinality invariant failed for {item['endpoint']}")
    added = sum(int(new) != 0 and int(old) == 0
                for x in item["patch"].values()
                for old, new in zip(x["old_state"].tolist(), x["new_state"].tolist()))
    removed = sum(int(new) == 0 and int(old) != 0
                  for x in item["patch"].values()
                  for old, new in zip(x["old_state"].tolist(), x["new_state"].tolist()))
    if added != item["expected_additions"] or removed != item["expected_removals"]:
        raise RuntimeError(f"side-state accounting mismatch for {item['endpoint']}")
    return states, {
        "changed_coordinates": changed,
        "additions": added,
        "removals": removed,
        "codebook_audit": audit,
        "state_sha256": common.state_hash(codes, states),
    }


def main() -> None:
    args = parse_args()
    started = time.time()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support is required")
    device = torch.device("cuda:0")

    selection_path = Path(args.selection_result)
    heldout_path = Path(args.heldout_result)
    patch_path = Path(args.selected_patches)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    first_pass = json.loads(selection_path.read_text())
    heldout_result = json.loads(heldout_path.read_text())
    patch_bundle = torch.load(patch_path, map_location="cpu", weights_only=False)
    endpoints = selected_endpoints(first_pass, heldout_result, patch_bundle)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    weights = common.snapshot_qk(model, layers)
    codes = {
        layer: {key: common.make_affine_code(weights[layer][key], 128, 0.75)
                for key in ("q", "k")}
        for layer in layers
    }
    q0_states = {layer: {key: code.T.clone() for key, code in modules.items()}
                 for layer, modules in codes.items()}
    q0_hash = common.state_hash(codes, q0_states)
    if q0_hash != first_pass["q0_state_sha256"] or q0_hash != patch_bundle["q0_state_sha256"]:
        raise RuntimeError("reconstructed Q0 hash does not match frozen E01 artifacts")

    # Verify all frozen patches before any downstream scoring.
    verified = []
    for item in endpoints:
        states, info = verify_patch(codes, q0_states, item)
        verified.append((item, states, info))

    common.apply_affine_patch(model, codes, q0_states)
    deployed_q0_hash = sha256_qweights(common.snapshot_qk(model, layers))
    if deployed_q0_hash != first_pass["q0_deployed_weight_sha256"]:
        raise RuntimeError("deployed Q0 weight hash differs from the frozen E01 initializer")

    if args.smoke_limit:
        if args.smoke_limit < 1:
            raise ValueError("smoke limit must be positive")
        patch_lm_eval_text_only_imports()
        from lm_eval.models.huggingface import HFLM
        import lm_eval
        lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size,
                  max_length=args.max_length, add_bos_token=False)
        with torch.no_grad():
            smoke = lm_eval.simple_evaluate(
                model=lm, tasks=list(TASKS), num_fewshot=0, limit=args.smoke_limit,
                log_samples=True, bootstrap_iters=100,
                random_seed=args.seed, numpy_random_seed=args.seed,
                torch_random_seed=args.seed, fewshot_random_seed=args.seed,
            )
        for task in TASKS:
            if task not in smoke.get("results", {}):
                raise RuntimeError(f"smoke result missing task={task}")
            rows = find_task_samples(smoke.get("samples", {}), task)
            if not rows:
                raise RuntimeError(f"smoke sample log missing task={task}")
        smoke_sample_summary = reduce_samples(
            smoke.get("samples", {}), out_dir / "smoke_samples.jsonl.gz", "q0_smoke"
        )
        smoke_summary = {
            "status": "smoke_only_not_registered_result",
            "limit_per_task": args.smoke_limit,
            "tasks": list(TASKS),
            "results": smoke["results"],
            "versions": smoke.get("versions", {}),
            "q0_state_sha256": q0_hash,
            "patches_verified_without_scoring": len(verified),
            **smoke_sample_summary,
        }
        write_json(out_dir / "smoke_summary.json", smoke_summary)
        print(json.dumps(smoke_summary, indent=2, ensure_ascii=False), flush=True)
        return

    patch_lm_eval_text_only_imports()
    from lm_eval.models.huggingface import HFLM
    import lm_eval
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size,
              max_length=args.max_length, add_bos_token=False)
    run_manifest = {
        "status": "running",
        "experiment": "RQ1-E02-frozen-patch-downstream-OPT350M",
        "config": vars(args),
        "tasks": list(TASKS),
        "primary_metrics": PRIMARY_METRIC,
        "selection_artifacts": {
            "selection_result": str(selection_path),
            "selection_result_sha256": sha256_file(selection_path),
            "heldout_result": str(heldout_path),
            "heldout_result_sha256": sha256_file(heldout_path),
            "selected_patches": str(patch_path),
            "selected_patches_sha256": sha256_file(patch_path),
        },
        "q0_state_sha256": q0_hash,
        "q0_deployed_weight_sha256": deployed_q0_hash,
        "environment": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": __import__("transformers").__version__,
            "lm_eval": lm_eval.__version__,
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        },
        "endpoints": ["bf16_reference", "q0_quantized"] + [x[0]["endpoint"] for x in verified],
        "expected_endpoint_count": 20,
        "completed_endpoints": [],
        "started_at_unix": started,
    }
    manifest_path = out_dir / "manifest.json"
    write_json(manifest_path, run_manifest)

    def evaluate(endpoint: str, endpoint_info: dict[str, Any], state_info: dict[str, Any]) -> None:
        result_path = out_dir / endpoint / "lm_eval_result.json"
        samples_path = out_dir / endpoint / "lm_eval_samples.jsonl.gz"
        if result_path.exists() and samples_path.exists():
            previous = json.loads(result_path.read_text())
            if previous.get("status") == "complete":
                run_manifest["completed_endpoints"].append(endpoint)
                write_json(manifest_path, run_manifest)
                return
        result_path.parent.mkdir(parents=True, exist_ok=True)
        write_json(result_path.with_name("partial.json"), {
            "status": "running", "endpoint": endpoint, "endpoint_info": endpoint_info,
            "state_info": state_info, "started_at_unix": time.time(),
        })
        t0 = time.time()
        print(f"[RQ1-E02] start endpoint={endpoint}", flush=True)
        with torch.no_grad():
            raw = lm_eval.simple_evaluate(
                model=lm, tasks=list(TASKS), num_fewshot=0, limit=None,
                log_samples=True, bootstrap_iters=1000,
                random_seed=args.seed, numpy_random_seed=args.seed,
                torch_random_seed=args.seed, fewshot_random_seed=args.seed,
            )
        reduced = reduce_samples(raw.get("samples", {}), samples_path, endpoint)
        payload = {
            "status": "complete",
            "endpoint": endpoint,
            "endpoint_info": endpoint_info,
            "state_info": state_info,
            "protocol": {
                "evaluator": "lm-evaluation-harness",
                "evaluator_version": lm_eval.__version__,
                "tasks": list(TASKS),
                "primary_metrics": PRIMARY_METRIC,
                "num_fewshot": 0,
                "full_split": True,
                "batch_size": args.batch_size,
                "max_length": args.max_length,
                "log_samples": True,
                "seed": args.seed,
                "limit": None,
            },
            "results": raw.get("results", {}),
            "versions": raw.get("versions", {}),
            "samples_file": str(samples_path),
            "samples_sha256": sha256_file(samples_path),
            **reduced,
            "elapsed_sec": time.time() - t0,
        }
        write_json(result_path, payload)
        partial = result_path.with_name("partial.json")
        if partial.exists():
            partial.unlink()
        run_manifest["completed_endpoints"].append(endpoint)
        write_json(manifest_path, run_manifest)
        compact = {task: raw.get("results", {}).get(task, {}) for task in TASKS}
        print(json.dumps({"endpoint": endpoint, "results": compact,
                          "elapsed_sec": payload["elapsed_sec"]}, ensure_ascii=False), flush=True)
        del raw
        torch.cuda.empty_cache()

    # Score the original BF16 model once, then the single Q0 baseline.
    common.restore_qk(model, weights)
    evaluate("bf16_reference", {"kind": "original_model", "model": args.model},
             {"state_sha256": "original_weights"})
    common.apply_affine_patch(model, codes, q0_states)
    evaluate("q0_quantized", {"kind": "ordinary_affine_q0", "group_size": 128,
                               "threshold_factor": 0.75},
             {"state_sha256": q0_hash, "deployed_weight_sha256": deployed_q0_hash})

    for item, states, state_info in verified:
        common.apply_affine_patch(model, codes, states)
        evaluate(item["endpoint"], {k: v for k, v in item.items() if k != "patch"}, state_info)
        common.apply_affine_patch(model, codes, q0_states)
        torch.cuda.empty_cache()

    run_manifest["status"] = "complete"
    run_manifest["finished_at_unix"] = time.time()
    run_manifest["elapsed_sec"] = time.time() - started
    if len(run_manifest["completed_endpoints"]) != 20:
        raise RuntimeError(f"expected 20 completed endpoints, got {len(run_manifest['completed_endpoints'])}")
    write_json(manifest_path, run_manifest)
    print(json.dumps({"status": "complete", "endpoint_count": 20,
                      "out_dir": str(out_dir), "elapsed_sec": run_manifest["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
