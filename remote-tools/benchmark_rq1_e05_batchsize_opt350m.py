#!/usr/bin/env python3
"""Check whether batch-size 16 preserves E02 per-example accuracy outputs."""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e02_downstream_opt350m as downstream
import cegsp_rq1_e05_budget_curves_opt350m as e05


TASKS = tuple(downstream.TASKS)


def load_scores(path: Path, endpoint: str) -> dict[tuple[str, str], float]:
    scores = {}
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("endpoint") != endpoint:
                raise RuntimeError(f"wrong endpoint in {path}: {row.get('endpoint')}")
            key = (row["task"], str(row["sample_id"]))
            if key in scores:
                raise RuntimeError(f"duplicate per-example score: {key}")
            scores[key] = float(row["score"])
    return scores


def main() -> None:
    root = Path("/root/CEGSP")
    e01_dir = Path("/root/CEGSP/results/remote-runs/RQ1-E01-OPT350M-20261126-42087")
    heldout_path = Path("/root/CEGSP/results/remote-runs/RQ1-E01-HELDOUT-OPT350M-20261126-42087-r2/result.json")
    e02_dir = Path("/root/CEGSP/results/remote-runs/RQ1-E02-OPT350M-20261126-42034/full")
    out_dir = Path("/root/CEGSP/results/remote-runs/RQ1-E05-OPT350M-20261126-42034/batchsize_parity")
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = 20261126
    batch_size = 16
    set_seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("batch-size parity check requires CUDA BF16")
    device = torch.device("cuda:0")

    selection = json.loads((e01_dir / "result.json").read_text())
    heldout = json.loads(heldout_path.read_text())
    patches = torch.load(e01_dir / "sparse_patches.pt", map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained("facebook/opt-350m", use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        "facebook/opt-350m", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, local_files_only=True,
    ).to(device).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    weights = common.snapshot_qk(model, layers)
    codes = {layer: {key: common.make_affine_code(weights[layer][key], 128, 0.75)
                     for key in ("q", "k")} for layer in layers}
    q0_states = {layer: {key: code.T.clone() for key, code in mods.items()}
                 for layer, mods in codes.items()}
    q0_hash = common.state_hash(codes, q0_states)
    if q0_hash != selection.get("q0_state_sha256"):
        raise RuntimeError("reconstructed Q0 hash differs from frozen E01")

    selected = next(row for row in heldout["endpoints"]
                    if int(row["fit_sequence_offset"]) == 0 and row["method"] == "ternrefine_cpsr")
    cpsr_budget = int(selected["budget_per_layer"])
    cpsr_patch = patches["fit_windows"]["0"][f"ternrefine_cpsr/b{cpsr_budget}"]
    cpsr_states, cpsr_info = e05.reconstruct(codes, q0_states, cpsr_patch)
    cpsr_endpoint = "fit0_ternrefine_cpsr"
    cpsr_reference = json.loads((e02_dir / cpsr_endpoint / "lm_eval_result.json").read_text())
    if cpsr_info["state_sha256"] != cpsr_reference.get("state_info", {}).get("state_sha256"):
        raise RuntimeError("selected CPSR patch does not match the frozen E02 endpoint")

    downstream.patch_lm_eval_text_only_imports()
    from lm_eval.models.huggingface import HFLM
    import lm_eval

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size,
              max_length=2048, add_bos_token=False)
    args = SimpleNamespace(seed=seed, batch_size=batch_size, max_length=2048)
    states_to_check = [
        ("q0_quantized", q0_states, {"state_sha256": q0_hash, "q0_state_sha256": q0_hash,
            "changed_coordinates": 0, "additions": 0, "removals": 0}),
        (cpsr_endpoint, cpsr_states, cpsr_info),
    ]
    checks = {}
    started = time.time()
    for endpoint, states, state_info in states_to_check:
        result = e05.eval_new_state(
            lm_eval, lm, model, codes, states, state_info,
            out_dir / endpoint, endpoint, device, args,
        )
        reference_result = json.loads((e02_dir / endpoint / "lm_eval_result.json").read_text())
        reference_path = e02_dir / endpoint / "lm_eval_samples.jsonl.gz"
        actual_path = Path(result["samples_file"])
        reference_scores = load_scores(reference_path, endpoint)
        actual_scores = load_scores(actual_path, endpoint)
        same_ids = reference_scores.keys() == actual_scores.keys()
        differing = []
        if same_ids:
            differing = [key for key in actual_scores
                         if actual_scores[key] != reference_scores[key]]
        checks[endpoint] = {
            "batch_size_8_reference": reference_result["protocol"]["batch_size"],
            "batch_size_16_test": result["protocol"]["batch_size"],
            "sample_count": len(actual_scores),
            "same_sample_ids": same_ids,
            "exact_per_example_scores": same_ids and not differing,
            "mismatch_count": len(differing),
            "first_mismatches": [[task, sid, reference_scores[(task, sid)], actual_scores[(task, sid)]]
                                  for task, sid in differing[:5]],
            "aggregate_results_batch8": reference_result.get("results", {}),
            "aggregate_results_batch16": result.get("results", {}),
        }
    payload = {
        "status": "complete",
        "batch_size_8_vs_16_exact_parity": all(v["exact_per_example_scores"] for v in checks.values()),
        "states_checked": checks,
        "elapsed_sec": time.time() - started,
        "scope": "runtime-only parity check; no methods, patches, or budgets selected",
    }
    e05.write_json(out_dir / "batchsize_parity.json", payload)
    print(json.dumps({"status": payload["status"],
        "exact_parity": payload["batch_size_8_vs_16_exact_parity"],
        "states": {k: {"same_ids": v["same_sample_ids"], "exact": v["exact_per_example_scores"],
                       "mismatches": v["mismatch_count"]} for k, v in checks.items()},
        "elapsed_sec": payload["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
