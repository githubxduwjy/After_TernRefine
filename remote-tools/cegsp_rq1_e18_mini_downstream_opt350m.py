#!/usr/bin/env python3
"""E18-OPT mini downstream check: score only the two new tau=.60 states.

Historical tau=.75 Q0 and fit-0 Addition32 metrics are reused from complete E02
sample-level caches after exact state-hash/protocol checks.  Their first 512
document IDs define the frozen task subsets for the new model states.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e01_heldout_opt350m as heldout
import cegsp_rq1_e02_downstream_opt350m as e02
import cegsp_rq1_e18_opt_stage1 as e18


MODEL = "facebook/opt-350m"
TASKS = ("piqa", "arc_easy")
PRIMARY = {"piqa": "acc_norm", "arc_easy": "acc_norm"}
EXPECTED_Q075 = "7dedd8cc3e1cdb446ee5584bde49da1fd6c3095c9c40a13a5e4e96c1e561c001"
SEED = 20261126
LIMIT = 512
BATCH_SIZE = 8
MAX_LENGTH = 2048
E02_ROOT = Path("/root/CEGSP/results/remote-runs/RQ1-E02-OPT350M-20261126-42034/full")
E18_ROOT = Path("/root/CEGSP/results/remote-runs/RQ1-E18-OPT350M-OCCUPANCY-DIRECTION-20261130")


def progress(message: str) -> None:
    print(f"[E18-MINI {time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def sample_id(row: dict, task_key: str) -> str:
    return str(row.get("doc_hash") or f"{task_key}:{row.get('doc_id')}")


def metric_value(row: dict, metric: str) -> float:
    metrics = row.get("metrics") if isinstance(row.get("metrics"), dict) else {}
    value = row.get(metric, metrics.get(metric))
    if value is None or not math.isfinite(float(value)):
        raise RuntimeError(f"missing/nonfinite {metric} at doc_id={row.get('doc_id')}")
    return float(value)


def load_prefix_samples(result_path: Path, label: str, frozen_ids: dict[str, list[str]]):
    result = json.loads(result_path.read_text())
    if result.get("status") != "complete":
        raise RuntimeError(f"historical E02 result incomplete: {result_path}")
    samples_path = result_path.with_name("lm_eval_samples.jsonl.gz")
    if sha_file(samples_path) != result.get("samples_sha256"):
        raise RuntimeError(f"historical E02 sample cache SHA mismatch: {samples_path}")
    proto = result.get("protocol", {})
    required = {
        "evaluator": "lm-evaluation-harness", "evaluator_version": "0.4.9",
        "num_fewshot": 0, "batch_size": BATCH_SIZE,
        "max_length": MAX_LENGTH, "seed": SEED, "limit": None,
    }
    for key, value in required.items():
        if proto.get(key) != value:
            raise RuntimeError(f"historical protocol mismatch {key}: {proto.get(key)!r} != {value!r}")
    if not set(TASKS).issubset(set(proto.get("tasks", []))):
        raise RuntimeError(f"historical cache protocol does not include both tasks: {proto.get('tasks')}")
    if any(proto.get("primary_metrics", {}).get(task) != PRIMARY[task] for task in TASKS):
        raise RuntimeError("historical cache uses different primary task metrics")

    rows_by_task = {task: [] for task in TASKS}
    with gzip.open(samples_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            task = row.get("task")
            if task in rows_by_task and int(row.get("doc_id", -1)) < LIMIT:
                rows_by_task[task].append(row)
    output = {}
    for task, rows in rows_by_task.items():
        rows.sort(key=lambda r: int(r["doc_id"]))
        if len(rows) != LIMIT or [int(r["doc_id"]) for r in rows] != list(range(LIMIT)):
            raise RuntimeError(f"historical {label}/{task} cache lacks exact first-{LIMIT} prefix")
        ids = [str(r["sample_id"]) for r in rows]
        if ids != frozen_ids[task]:
            raise RuntimeError(f"historical sample IDs differ from frozen prefix: {label}/{task}")
        scores = [float(r["score"]) for r in rows]
        output[task] = {
            "metric": PRIMARY[task], "sample_count": LIMIT,
            "accuracy": sum(scores) / LIMIT,
            "sample_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
            "scores": scores, "sample_ids": ids,
            "source": "reused first 512 per-item scores from E02 full-split cache",
        }
        if len(frozen_ids[task]) != LIMIT:
            raise RuntimeError(f"frozen manifest has {len(frozen_ids[task])} IDs for {task}, expected {LIMIT}")
        expected_ids_sha = hashlib.sha256(("\n".join(frozen_ids[task]) + "\n").encode()).hexdigest()
        if expected_ids_sha != hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest():
            raise RuntimeError(f"historical {label}/{task} IDs fail frozen-manifest digest validation")
    return result, samples_path, output


def write_score_samples(path: Path, endpoint: str, task_rows: dict[str, list[dict]]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    counts = {}
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        for task in TASKS:
            rows = task_rows[task]
            if len(rows) != LIMIT:
                raise RuntimeError(f"{endpoint}/{task} has {len(rows)} rows, expected {LIMIT}")
            for row in rows:
                score = float(row["score"])
                if not math.isfinite(score):
                    raise RuntimeError(f"nonfinite sample score {endpoint}/{task}")
                f.write(json.dumps({
                    "endpoint": endpoint, "task": task, "doc_id": int(row["doc_id"]),
                    "sample_id": str(row["sample_id"]), "metric": PRIMARY[task],
                    "score": score,
                }, ensure_ascii=False, allow_nan=False) + "\n")
            counts[task] = len(rows)
    tmp.replace(path)
    return {"sample_file": str(path), "sample_file_sha256": sha_file(path),
            "sample_count_by_task": counts}


def collect_new_samples(raw: dict, frozen_ids: dict[str, list[str]], endpoint: str):
    output = {}
    reported = {}
    for task in TASKS:
        found = e02.find_task_samples(raw.get("samples", {}), task)
        rows = []
        for task_key, row in found:
            doc_id = row.get("doc_id")
            if doc_id is None:
                raise RuntimeError(f"{endpoint}/{task} sample has no doc_id")
            rows.append({"doc_id": int(doc_id), "sample_id": sample_id(row, task_key),
                         "score": metric_value(row, PRIMARY[task])})
        rows.sort(key=lambda r: r["doc_id"])
        if len(rows) != LIMIT or [r["doc_id"] for r in rows] != list(range(LIMIT)):
            raise RuntimeError(f"{endpoint}/{task} task evaluation did not return the frozen first-{LIMIT} docs")
        ids = [r["sample_id"] for r in rows]
        if ids != frozen_ids[task]:
            raise RuntimeError(f"{endpoint}/{task} evaluated IDs differ from the frozen historical subset")
        scores = [r["score"] for r in rows]
        accuracy = sum(scores) / LIMIT
        harness_metric = raw.get("results", {}).get(task, {}).get(f"{PRIMARY[task]},none")
        if harness_metric is None or abs(float(harness_metric) - accuracy) > 1e-12:
            raise RuntimeError(f"{endpoint}/{task} logged sample mean disagrees with harness metric")
        output[task] = rows
        reported[task] = {
            "metric": PRIMARY[task], "sample_count": LIMIT,
            "accuracy": accuracy,
            "sample_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
            "source": "new E18 state; lm-eval limit=512",
        }
    return output, reported


def verify_completed_new_cache(result_path: Path, sample_path: Path, state_sha: str,
                               frozen_ids: dict[str, list[str]]) -> dict:
    cached = json.loads(result_path.read_text())
    if cached.get("status") != "complete" or cached.get("state_sha256") != state_sha:
        raise RuntimeError(f"completed cache status/state mismatch: {result_path}")
    if sha_file(sample_path) != cached.get("samples", {}).get("sample_file_sha256"):
        raise RuntimeError(f"completed cache sample-file hash mismatch: {sample_path}")
    rows_by_task = {task: [] for task in TASKS}
    with gzip.open(sample_path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("endpoint") != cached.get("endpoint"):
                raise RuntimeError(f"cached sample endpoint mismatch: {sample_path}")
            if row.get("task") in rows_by_task:
                rows_by_task[row["task"]].append(row)
    for task in TASKS:
        rows = sorted(rows_by_task[task], key=lambda row: int(row["doc_id"]))
        ids = [str(row["sample_id"]) for row in rows]
        if len(rows) != LIMIT or ids != frozen_ids[task]:
            raise RuntimeError(f"completed cache sample IDs mismatch: {result_path}/{task}")
        accuracy = sum(float(row["score"]) for row in rows) / LIMIT
        metric = cached.get("tasks", {}).get(task, {})
        if metric.get("sample_ids_sha256") != hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest():
            raise RuntimeError(f"completed cache sample-ID digest mismatch: {result_path}/{task}")
        if abs(float(metric.get("accuracy", float("nan"))) - accuracy) > 1e-12:
            raise RuntimeError(f"completed cache accuracy mismatch: {result_path}/{task}")
    return cached


def paired_summary(state_results):
    tasks = {}
    pairs = [
        ("initialization_tau060_vs_tau075", "tau060_q0", "tau075_q0"),
        ("edit_tau060_add32_vs_q0", "tau060_add32", "tau060_q0"),
        ("edit_tau075_add32_vs_q0", "tau075_add32", "tau075_q0"),
        ("final_tau060_add32_vs_tau075_add32", "tau060_add32", "tau075_add32"),
    ]
    for task in TASKS:
        tasks[task] = {}
        for name, candidate, baseline in pairs:
            c = state_results[candidate]["tasks"][task]
            b = state_results[baseline]["tasks"][task]
            if c["sample_ids_sha256"] != b["sample_ids_sha256"]:
                raise RuntimeError(f"paired sample IDs mismatch for {name}/{task}")
            tasks[task][name] = {
                "candidate": candidate, "baseline": baseline,
                "delta_accuracy": c["accuracy"] - b["accuracy"],
            }
    return {"tasks": tasks, "macro": {
        name: sum(tasks[t][name]["delta_accuracy"] for t in TASKS) / len(TASKS)
        for name, _, _ in pairs
    }}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    p.add_argument("--frozen-sample-manifest", required=True)
    p.add_argument("--cached-historical-results", required=True)
    p.add_argument("--protocol-amendment", required=True)
    return p.parse_args()


def main():
    args = parse_args()
    started = time.time()
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(SEED)
    torch.manual_seed(SEED)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("mini downstream check requires CUDA BF16")
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_manifest_path = Path(args.frozen_sample_manifest)
    historical_summary_path = Path(args.cached_historical_results)
    protocol_path = Path(args.protocol_amendment)
    frozen = json.loads(sample_manifest_path.read_text())
    historical_summary = json.loads(historical_summary_path.read_text())
    frozen_ids = {task: frozen["tasks"][task]["ordered_sample_ids"] for task in TASKS}
    for task in TASKS:
        ids = frozen_ids[task]
        if len(ids) != LIMIT or len(set(ids)) != LIMIT:
            raise RuntimeError(f"frozen sample manifest has invalid ID count for {task}")
        ids_sha = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
        if ids_sha != frozen["tasks"][task]["ordered_sample_ids_sha256"]:
            raise RuntimeError(f"frozen sample ID digest mismatch for {task}")

    e18_result_path = E18_ROOT / "stage1_results.json"
    e18_gate_path = E18_ROOT / "stage1_gate.json"
    e18_q0_path = E18_ROOT / "states/q0_tau_060.json"
    e18_add_path = E18_ROOT / "states/tau_060_qgp_addition_only_b32.json"
    e18_patch_path = E18_ROOT / "patches/tau_060_qgp_addition_only_b32.pt"
    e02_manifest_path = E02_ROOT / "manifest.json"
    e02_q0_result = E02_ROOT / "q0_quantized/lm_eval_result.json"
    e02_add_result = E02_ROOT / "fit0_qgp_addition_only/lm_eval_result.json"
    required = [sample_manifest_path, historical_summary_path, e18_result_path,
                e18_gate_path, e18_q0_path, e18_add_path, e18_patch_path,
                e02_manifest_path, e02_q0_result, e02_add_result, protocol_path]
    missing = [str(p) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError("required frozen input missing: " + ", ".join(missing))
    input_hashes = {str(p): sha_file(p) for p in required}
    provenance_path = out_dir / "provenance.json"
    provenance = {
        "experiment": "E18-OPT-mini-downstream-development-check",
        "runner_sha256": sha_file(Path(__file__)),
        "inputs": input_hashes,
        "scope": "two new tau=.60 states only; historical tau=.75 states reused from E02 sample-level caches",
    }
    if provenance_path.exists():
        old = json.loads(provenance_path.read_text())
        if old.get("runner_sha256") != provenance["runner_sha256"] or old.get("inputs") != input_hashes:
            raise RuntimeError("resume refused: runner or frozen input hashes changed")
    else:
        atomic_json(provenance_path, provenance)

    stage1 = json.loads(e18_result_path.read_text())
    if stage1.get("status") != "complete":
        raise RuntimeError("E18 Stage 1 result is not complete")
    stage1_gate = json.loads(e18_gate_path.read_text())
    if stage1_gate.get("status") != "PASS_TO_GRADIENT_AND_ENDPOINT_STAGE":
        raise RuntimeError("E18 Stage 1 gate is not a recorded pass")
    q060_hash = stage1["q0"]["new_tau"]["0.6"]["q0_state_sha256"]
    add060_row = next(r for r in stage1["endpoints"]
                      if float(r["tau"]) == 0.60 and int(r["budget_per_layer"]) == 32
                      and r["method"] == "qgp_addition_only")
    q075_hash = stage1["q0"]["historical_tau075"]["q0_state_sha256"]
    add060_hash = add060_row["state_sha256"]
    add075_hash = next(r["state_sha256"] for r in stage1["endpoints"]
                       if float(r["tau"]) == 0.75 and int(r["budget_per_layer"]) == 32
                       and r["method"] == "qgp_addition_only")
    if q075_hash != EXPECTED_Q075:
        raise RuntimeError("historical Q0 hash changed from registered E01 state")
    q060_state_record = json.loads(e18_q0_path.read_text())
    add060_state_record = json.loads(e18_add_path.read_text())
    if q060_state_record.get("q0_state_sha256") != q060_hash:
        raise RuntimeError("saved tau=.60 Q0 state record hash mismatch")
    if add060_state_record.get("state_sha256") != add060_hash:
        raise RuntimeError("saved tau=.60 Addition32 state record hash mismatch")
    if historical_summary["tau075_q0"]["state_sha256"] != q075_hash:
        raise RuntimeError("cached historical Q0 summary state hash mismatch")
    if historical_summary["tau075_add32"]["state_sha256"] != add075_hash:
        raise RuntimeError("cached historical Addition32 summary state hash mismatch")

    # Reuse only the exact E02 endpoint states and cache their first-512 prefixes.
    e02_manifest = json.loads(e02_manifest_path.read_text())
    if e02_manifest.get("status") != "complete":
        raise RuntimeError("E02 full-split manifest is incomplete")
    completed = set(e02_manifest.get("completed_endpoints", []))
    if not {"q0_quantized", "fit0_qgp_addition_only"}.issubset(completed):
        raise RuntimeError("E02 manifest does not list both historical cache endpoints as complete")
    old_rows = {}
    for label, path, expected_hash in (
        ("tau075_q0", e02_q0_result, q075_hash),
        ("tau075_add32", e02_add_result, add075_hash),
    ):
        result, samples_path, task_rows = load_prefix_samples(path, label, frozen_ids)
        if result.get("state_info", {}).get("state_sha256") != expected_hash:
            raise RuntimeError(f"E02 cached endpoint does not match {label} state hash")
        old_rows[label] = {
            "state_sha256": expected_hash,
            "e02_endpoint": result["endpoint"],
            "e02_result_sha256": sha_file(path),
            "e02_samples_sha256": sha_file(samples_path),
            "protocol": result["protocol"],
            "tasks": task_rows,
        }
        summary_row = historical_summary[label]
        for task in TASKS:
            if summary_row["tasks"][task]["sample_ids_sha256"] != task_rows[task]["sample_ids_sha256"]:
                raise RuntimeError(f"frozen sample manifest disagrees with E02 scores for {label}/{task}")
            if abs(float(summary_row["tasks"][task]["accuracy"]) - task_rows[task]["accuracy"]) > 1e-12:
                raise RuntimeError(f"cached historical prefix accuracy changed for {label}/{task}")
        records = {task: [] for task in TASKS}
        for task in TASKS:
            for doc_id, (sample, score) in enumerate(zip(task_rows[task]["sample_ids"], task_rows[task]["scores"])):
                records[task].append({"doc_id": doc_id, "sample_id": sample, "score": score})
        write_score_samples(out_dir / f"{label}_reused_samples.jsonl.gz", label, records)

    if any(old_rows["tau075_q0"]["tasks"][t]["sample_ids_sha256"] !=
           old_rows["tau075_add32"]["tasks"][t]["sample_ids_sha256"] for t in TASKS):
        raise RuntimeError("historical cached endpoints do not share exact frozen sample IDs")

    # Reconstruct both new tau=.60 states from the frozen Stage 1 codebook and patch.
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    weights = common.snapshot_qk(model, layers)
    codes075 = {layer: {key: common.make_affine_code(weights[layer][key], 128, 0.75)
                        for key in ("q", "k")} for layer in layers}
    states075 = e18.q0_states(codes075)
    if common.state_hash(codes075, states075) != q075_hash:
        raise RuntimeError("E01 tau=.75 Q0 reconstruction hash mismatch")
    codes060 = e18.assign_fixed_codebook(codes075, 0.60)
    states060 = e18.q0_states(codes060)
    if common.state_hash(codes060, states060) != q060_hash:
        raise RuntimeError("E18 tau=.60 Q0 state hash mismatch")
    patch_bundle = torch.load(e18_patch_path, map_location="cpu", weights_only=False)
    if patch_bundle.get("q0_state_sha256") != q060_hash:
        raise RuntimeError("E18 Addition32 patch has wrong tau=.60 Q0 parent hash")
    add060_states, changed = heldout.reconstruct_patch(codes060, states060, patch_bundle["patch"])
    add060_hash = common.state_hash(codes060, add060_states)
    if changed != 24 * 32 or add060_hash != add060_row["state_sha256"]:
        raise RuntimeError("tau=.60 Addition32 patch does not reconstruct its frozen Stage 1 state")
    audit = common.audit_all(codes060, add060_states)
    if audit["total_illegal_states"] != 0:
        raise RuntimeError("tau=.60 Addition32 patch contains illegal states")

    e02.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    if lm_eval.__version__ != "0.4.9":
        raise RuntimeError(f"lm-eval version mismatch: {lm_eval.__version__}")
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=BATCH_SIZE,
              max_length=MAX_LENGTH, add_bos_token=False)
    run_manifest = {
        "status": "running", "experiment": "E18-OPT-mini-downstream-development-check",
        "config": {"model": MODEL, "tasks": list(TASKS), "limit_per_task": LIMIT,
                   "num_fewshot": 0, "batch_size": BATCH_SIZE, "max_length": MAX_LENGTH,
                   "seed": SEED, "compute_dtype": "BF16"},
        "new_gradient_count": 0, "new_search_count": 0,
        "new_states": {"tau060_q0": q060_hash, "tau060_add32": add060_hash},
        "historical_states_reused": {"tau075_q0": q075_hash, "tau075_add32": add075_hash},
        "frozen_sample_ids_sha256": {task: frozen["tasks"][task]["ordered_sample_ids_sha256"] for task in TASKS},
        "input_sha256": input_hashes,
        "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
                        "transformers": __import__("transformers").__version__,
                        "lm_eval": lm_eval.__version__, "gpu": torch.cuda.get_device_name(device)},
        "completed_new_states": [], "started_at_unix": started,
    }
    atomic_json(out_dir / "run_manifest.json", run_manifest)
    new_rows = {}
    for endpoint, states, state_sha in (
        ("tau060_q0", states060, q060_hash),
        ("tau060_add32", add060_states, add060_hash),
    ):
        result_path = out_dir / f"{endpoint}.json"
        sample_path = out_dir / f"{endpoint}_samples.jsonl.gz"
        if result_path.exists() and sample_path.exists():
            cached = verify_completed_new_cache(result_path, sample_path, state_sha, frozen_ids)
            new_rows[endpoint] = cached
            run_manifest["completed_new_states"].append(endpoint)
            atomic_json(out_dir / "run_manifest.json", run_manifest)
            progress(f"reusing completed new-state evaluation {endpoint}")
            continue
        atomic_json(out_dir / f"{endpoint}.partial.json", {
            "status": "running", "state_sha256": state_sha,
            "frozen_sample_ids_sha256": run_manifest["frozen_sample_ids_sha256"],
        })
        common.apply_affine_patch(model, codes060, states)
        progress(f"evaluating {endpoint} on {list(TASKS)} x {LIMIT} frozen examples")
        with torch.no_grad():
            raw = lm_eval.simple_evaluate(
                model=lm, tasks=list(TASKS), num_fewshot=0, limit=LIMIT,
                log_samples=True, bootstrap_iters=1000,
                random_seed=SEED, numpy_random_seed=SEED,
                torch_random_seed=SEED, fewshot_random_seed=SEED,
            )
        sample_rows, metrics = collect_new_samples(raw, frozen_ids, endpoint)
        sample_meta = write_score_samples(sample_path, endpoint, sample_rows)
        for task in TASKS:
            metrics[task]["harness_result"] = raw.get("results", {}).get(task, {})
            metrics[task]["scores"] = [r["score"] for r in sample_rows[task]]
            metrics[task]["sample_ids"] = [r["sample_id"] for r in sample_rows[task]]
        payload = {
            "status": "complete", "endpoint": endpoint,
            "state_sha256": state_sha, "q0_parent_state_sha256": q060_hash,
            "tasks": metrics, "samples": sample_meta,
            "lm_eval_protocol": {"evaluator": "lm-evaluation-harness", "version": lm_eval.__version__,
                                 "tasks": list(TASKS), "num_fewshot": 0, "limit": LIMIT,
                                 "primary_metrics": PRIMARY, "batch_size": BATCH_SIZE,
                                 "max_length": MAX_LENGTH, "seed": SEED},
        }
        atomic_json(result_path, payload)
        partial = out_dir / f"{endpoint}.partial.json"
        if partial.exists(): partial.unlink()
        new_rows[endpoint] = payload
        run_manifest["completed_new_states"].append(endpoint)
        atomic_json(out_dir / "run_manifest.json", run_manifest)
        progress(f"completed {endpoint}: PIQA={metrics['piqa']['accuracy']:.4f}, ARC-Easy={metrics['arc_easy']['accuracy']:.4f}")
        del raw
        torch.cuda.empty_cache()

    state_results = {**old_rows, **new_rows}
    paired = paired_summary(state_results)
    result = {
        "status": "complete", "experiment": "E18-OPT mini downstream development check",
        "scope": "Only PIQA/ARC-Easy and four frozen states; not the original full Stage 2.",
        "protocol": run_manifest["config"], "state_results": state_results,
        "paired_comparisons": paired,
        "new_gradient_count": 0, "new_search_count": 0,
        "historical_cache_reuse": {"tau075_q0": True, "tau075_add32": True,
                                   "cache_source": str(E02_ROOT), "cached_full_split_prefix": LIMIT},
        "frozen_sample_ids_sha256": run_manifest["frozen_sample_ids_sha256"],
        "input_sha256": input_hashes,
        "scope_limits": [
            "Only the first 512 documents per task were compared; results are a development screen.",
            "No new gradients, search, threshold sweep, budget sweep, or model expansion.",
            "Small-sample differences are descriptive and do not confirm a general capability gain.",
        ],
        "elapsed_seconds": time.time() - started,
        "gpu": torch.cuda.get_device_name(device),
        "runner_sha256": provenance["runner_sha256"],
    }
    atomic_json(out_dir / "result.json", result)
    run_manifest.update({"status": "complete", "finished_at_unix": time.time(),
                         "completed_new_states": sorted(set(run_manifest["completed_new_states"])),
                         "elapsed_seconds": time.time() - started})
    atomic_json(out_dir / "run_manifest.json", run_manifest)
    progress(json.dumps({"status": "complete", "new_states": 2,
                         "historical_states_reused": 2,
                         "paired_comparisons": paired["macro"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
