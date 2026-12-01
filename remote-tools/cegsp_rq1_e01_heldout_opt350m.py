#!/usr/bin/env python3
"""Held-out confirmation for validation-selected RQ1-E01 OPT-350M patches."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import requests
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_q2_equal_budget_opt350m_a100 as common


METHODS = (
    "ternrefine_cpsr", "qgp_addition_only", "qgp_removal_only",
    "qgp_free_occupancy", "random_addition", "random_removal",
)


def sha256_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def joined_text(dataset) -> str:
    rows = [row["text"] for row in dataset if isinstance(row.get("text"), str) and row["text"].strip()]
    if not rows:
        raise RuntimeError("WikiText-2 test split has no nonempty text")
    return "\n".join(rows)


def make_test_batches(tokenizer, text: str, batch_size: int = 16, seq_len: int = 128):
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cpu()
    sequences = ids.numel() // (seq_len + 1)
    sequences = sequences // batch_size * batch_size
    if sequences < batch_size:
        raise RuntimeError("not enough WikiText-2 test tokens")
    used = ids[:sequences * (seq_len + 1)].contiguous()
    rows = used.view(sequences // batch_size, batch_size, seq_len + 1)
    batches = [batch.clone() for batch in rows.unbind(0)]
    return batches, {
        "dataset": "wikitext/wikitext-2-raw-v1",
        "split": "test",
        "sequence_count": sequences,
        "target_tokens": sequences * seq_len,
        "dropped_tail_tokens": int(ids.numel() - used.numel()),
        "token_ids_sha256": sha256_tensor(used),
    }


def build_c4_batches(tokenizer, seq_len: int, batch_size: int, n_batches: int, out_dir: Path):
    """Tokenize a fixed prefix of cached C4 validation Arrow or public rows API."""
    import pyarrow as pa
    import pyarrow.ipc as ipc

    cache_root = Path(os.environ.get(
        "HF_DATASETS_CACHE", str(Path.home() / ".cache/huggingface/datasets")
    ))
    needed = n_batches * batch_size * (seq_len + 1)
    chunks, count = [], 0
    paths = sorted(cache_root.glob("allenai___c4/**/c4-validation.arrow"))
    row_records = []
    c4_source = "cached_arrow"
    if paths:
        for path in paths:
            with pa.memory_map(str(path), "r") as source:
                try:
                    reader = ipc.open_file(source)
                    record_batches = (reader.get_batch(i) for i in range(reader.num_record_batches))
                except Exception:
                    source.seek(0)
                    reader = ipc.open_stream(source)
                    record_batches = iter(reader)
                for record_batch in record_batches:
                    for text in record_batch.column("text").to_pylist():
                        if not isinstance(text, str) or not text.strip():
                            continue
                        ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                        if ids.numel():
                            chunks.append(ids.cpu())
                            count += int(ids.numel())
                        if count >= needed:
                            break
                    if count >= needed:
                        break
            if count >= needed:
                break
    else:
        c4_source = "datasets_server_rows_api"
        offset = 0
        while count < needed:
            response = None
            for attempt in range(5):
                try:
                    response = requests.get(
                        "https://datasets-server.huggingface.co/rows",
                        params={"dataset": "allenai/c4", "config": "en",
                                "split": "validation", "offset": offset, "length": 100},
                        timeout=60,
                    )
                    response.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 4:
                        raise
                    time.sleep(2 + attempt)
            payload = response.json()
            records = payload.get("rows", [])
            if not records:
                raise RuntimeError(f"C4 rows API returned no rows at offset {offset}")
            for item in records:
                row = item.get("row", {})
                text = row.get("text", "")
                row_records.append({"row_idx": item.get("row_idx"), "text": text})
                if not isinstance(text, str) or not text.strip():
                    continue
                ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
                if ids.numel():
                    chunks.append(ids.cpu())
                    count += int(ids.numel())
            offset += len(records)
            if len(records) < 100 and count < needed:
                raise RuntimeError("C4 rows API ended before the registered token count")
    if count < needed:
        raise RuntimeError(f"insufficient cached C4 tokens: have={count}, need={needed}")
    tokens = torch.cat(chunks, dim=0)[:needed].contiguous()
    if row_records:
        raw_path = out_dir / "c4_validation_rows.jsonl"
        raw_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in row_records))
        raw_hash = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    else:
        raw_hash = None
    rows = tokens.view(n_batches, batch_size, seq_len + 1)
    return [row.clone() for row in rows.unbind(0)], {
        "source": c4_source, "raw_rows_saved": bool(row_records),
        "row_count_fetched": len(row_records), "first_row_idx": row_records[0]["row_idx"] if row_records else None,
        "last_row_idx": row_records[-1]["row_idx"] if row_records else None,
        "raw_rows_sha256": raw_hash,
    }


def reconstruct_patch(codes, q0_states, patch):
    states = {layer: {key: code.T.clone() for key, code in modules.items()}
              for layer, modules in codes.items()}
    changes = 0
    for layer_key, row in patch.items():
        layer_text, key = layer_key.split("/")
        layer = int(layer_text)
        code = codes[layer][key]
        state = states[layer][key]
        rows = row["rows"].tolist()
        cols = row["cols"].tolist()
        old_states = row["old_state"].tolist()
        new_states = row["new_state"].tolist()
        if not (len(rows) == len(cols) == len(old_states) == len(new_states)):
            raise RuntimeError(f"patch shape mismatch in {layer_key}")
        for r, c, old, new in zip(rows, cols, old_states, new_states):
            block, index = divmod(int(c), code.group_size)
            if int(state[int(r), block, index]) != int(old):
                raise RuntimeError(f"patch old-state mismatch at {layer_key}:{r},{c}")
            if int(new) not in (-1, 0, 1):
                raise RuntimeError(f"illegal ternary patch value at {layer_key}:{r},{c}")
            state[int(r), block, index] = int(new)
            changes += 1
    if common.state_hash(codes, q0_states) != common.state_hash(codes, {
        layer: {key: code.T for key, code in modules.items()} for layer, modules in codes.items()
    }):
        raise RuntimeError("internal Q0 state hash inconsistency")
    return states, changes


def evaluate_nll(model, batches, device):
    return common.evaluate_nll(model, batches, device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-run-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model", default="facebook/opt-350m")
    parser.add_argument("--c4-batches", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    started = time.time()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 is required")
    device = torch.device("cuda:0")

    selection_dir = Path(args.selection_run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    first_pass = json.loads((selection_dir / "result.json").read_text())
    patches = torch.load(selection_dir / "sparse_patches.pt", map_location="cpu", weights_only=False)
    if first_pass["status"] != "complete" or first_pass["endpoint_count"] != 129:
        raise RuntimeError("first-pass selection result is not the registered complete run")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    from datasets import load_dataset
    test_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    test_text = joined_text(test_ds)
    w2_batches, w2_meta = make_test_batches(tokenizer, test_text, args.batch_size, args.seq_len)
    c4_batches, c4_source_meta = build_c4_batches(
        tokenizer, args.seq_len, args.batch_size, args.c4_batches, out_dir
    )
    c4_tokens = torch.cat(c4_batches, dim=0).contiguous().view(-1)
    c4_meta = {
        "dataset": "allenai/c4",
        "config": "en",
        "split": "validation",
        "token_offset": 0,
        "batch_count": len(c4_batches),
        "batch_size": args.batch_size,
        "sequence_length": args.seq_len,
        "target_tokens": len(c4_batches) * args.batch_size * args.seq_len,
        "token_ids_sha256": sha256_tensor(c4_tokens),
        **c4_source_meta,
    }

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    weights = common.snapshot_qk(model, layers)
    codes = {layer: {key: common.make_affine_code(weights[layer][key], 128, 0.75)
                     for key in ("q", "k")} for layer in layers}
    q0_states = {layer: {key: code.T.clone() for key, code in modules.items()}
                 for layer, modules in codes.items()}
    q0_hash = common.state_hash(codes, q0_states)
    if q0_hash != first_pass["q0_state_sha256"] or q0_hash != patches["q0_state_sha256"]:
        raise RuntimeError("reconstructed Q0 hash differs from selection artifacts")

    common.apply_affine_patch(model, codes, q0_states)
    baseline = {
        "wikitext2_test_nll": evaluate_nll(model, w2_batches, device),
        "c4_validation_nll": evaluate_nll(model, c4_batches, device),
    }
    if not all(math.isfinite(x) for x in baseline.values()):
        raise RuntimeError("nonfinite Q0 held-out NLL")

    selected = []
    for run in first_pass["runs"]:
        fit = str(run["fit_sequence_offset"])
        for method in METHODS:
            candidates = [row for row in run["endpoints"] if row["method"] == method]
            if len(candidates) != 7:
                raise RuntimeError(f"expected seven selection endpoints for fit={fit}, method={method}")
            best = min(candidates, key=lambda row: (row["selection_nll"], row["changed_coordinates_per_layer"]))
            selected.append({
                "fit_sequence_offset": int(fit),
                "method": method,
                "budget_per_layer": int(best["changed_coordinates_per_layer"]),
                "selection_nll": float(best["selection_nll"]),
                "delta_selection_nll_vs_q0": float(best["delta_selection_nll_vs_q0"]),
                "expected_changed_coordinates": int(best["changed_coordinates"]),
                "expected_additions": int(best["additions"]),
                "expected_removals": int(best["removals"]),
            })

    endpoints = []
    for row in selected:
        fit = str(row["fit_sequence_offset"])
        patch_key = f"{row['method']}/b{row['budget_per_layer']}"
        patch = patches["fit_windows"][fit][patch_key]
        states, changed = reconstruct_patch(codes, q0_states, patch)
        if changed != row["expected_changed_coordinates"]:
            raise RuntimeError(f"changed count mismatch for fit={fit} {patch_key}")
        audit = common.audit_all(codes, states)
        if audit["total_illegal_states"] != 0 or not math.isfinite(audit["max_codebook_residual"]):
            raise RuntimeError(f"codebook legality failed for fit={fit} {patch_key}")
        violations = common.cardinality_violations(codes, states)
        if row["method"] == "ternrefine_cpsr" and violations != 0:
            raise RuntimeError("CPSR capacity invariant failed on reconstructed held-out patch")
        added = sum(int(new) != 0 and int(old) == 0
                    for x in patch.values() for old, new in zip(x["old_state"].tolist(), x["new_state"].tolist()))
        removed = sum(int(new) == 0 and int(old) != 0
                      for x in patch.values() for old, new in zip(x["old_state"].tolist(), x["new_state"].tolist()))
        if added != row["expected_additions"] or removed != row["expected_removals"]:
            raise RuntimeError(f"side-state accounting mismatch for fit={fit} {patch_key}")

        common.apply_affine_patch(model, codes, states)
        metrics = {
            "wikitext2_test_nll": evaluate_nll(model, w2_batches, device),
            "c4_validation_nll": evaluate_nll(model, c4_batches, device),
        }
        if not all(math.isfinite(x) for x in metrics.values()):
            raise RuntimeError(f"nonfinite held-out NLL for fit={fit} {patch_key}")
        endpoints.append({
            **row,
            "patch_key": patch_key,
            "reconstructed_changed_coordinates": changed,
            "additions": added,
            "removals": removed,
            "group_cardinality_changed_groups": violations,
            "codebook_illegal_states": audit["total_illegal_states"],
            "max_codebook_residual": audit["max_codebook_residual"],
            "state_sha256": common.state_hash(codes, states),
            "heldout_nll": metrics,
            "delta_heldout_nll_vs_q0": {key: metrics[key] - baseline[key] for key in metrics},
        })
        common.apply_affine_patch(model, codes, q0_states)

    result = {
        "status": "complete",
        "experiment": "RQ1-E01-OPT350M-heldout-confirmation",
        "scope": "validation-selected sparse patches from OPT-350M ordinary-affine Q/K pilot",
        "selection_run_dir": str(selection_dir),
        "config": vars(args),
        "selection_rule": "lowest validation NLL per fit window and method; ties choose smallest budget",
        "data": {"wikitext2_test": w2_meta, "c4_validation": c4_meta},
        "baseline_q0": baseline,
        "q0_state_sha256": q0_hash,
        "environment": {
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": __import__("transformers").__version__,
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        },
        "endpoints": endpoints,
        "endpoint_count": len(endpoints),
        "elapsed_seconds": time.time() - started,
        "finite": True,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    torch.save({"q0_state_sha256": q0_hash, "selected_endpoints": {
        f"fit{row['fit_sequence_offset']}/{row['patch_key']}": patches["fit_windows"][str(row["fit_sequence_offset"])][row["patch_key"]]
        for row in endpoints
    }}, out_dir / "selected_sparse_patches.pt")
    print(json.dumps({"status": "complete", "endpoint_count": len(endpoints),
                      "baseline_q0": baseline, "out_dir": str(out_dir),
                      "elapsed_seconds": result["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
