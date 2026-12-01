#!/usr/bin/env python3
"""Llama-2-7B ordinary-affine evaluation-point control.

This reviewer-facing runner mirrors the reported three-split Llama control:
the same ordinary-affine Q0 and the same legal Q/K CPSR candidate pool are
scored at the deployed quantized point and at the pre-quantization FP point.
It uses a fixed 16 relocations per decoder layer (512 total, 1024 changed
coordinates), with no reranking, refitting, QAT, or downstream selection.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from ternrefine.large_model_affine import (
    AffineCode,
    AffineEdit,
    apply_affine_patch,
    build_top_candidates,
    build_splits,
    collect_grads,
    eval_metrics,
    get_decoder_layers,
    make_affine_code,
    metric_delta,
    snapshot_qk,
    target_qk,
    evaluate_nll,
    with_ppl,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-dir", default="results/eval_point_llama2")
    p.add_argument("--fit-indices", default="0,17,33")
    p.add_argument("--fit-offsets", default="0,34816,67584")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--fit-batches", type=int, default=4)
    p.add_argument("--val-batches", type=int, default=4)
    p.add_argument("--w2-batches", type=int, default=4)
    p.add_argument("--c4-batches", type=int, default=4)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--threshold-factor", type=float, default=0.75)
    p.add_argument("--proposal-keep-per-module", type=int, default=8192)
    p.add_argument("--layer-balanced-k", type=int, default=16)
    p.add_argument("--relocations", type=int, default=512)
    p.add_argument("--grad-batches", type=int, default=1)
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--seed", type=int, default=20260916)
    return p.parse_args()


def parse_csv_ints(text: str) -> List[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def edit_id(edit: AffineEdit) -> Tuple[int, str, int, int, int, int, int, int]:
    return (
        int(edit.layer), str(edit.key), int(edit.row), int(edit.block),
        int(edit.donor), int(edit.receiver), int(edit.donor_sign),
        int(edit.receiver_sign),
    )


def serialize_edit(edit: AffineEdit) -> Dict[str, object]:
    return {
        "layer": int(edit.layer), "key": str(edit.key), "row": int(edit.row),
        "block": int(edit.block), "donor": int(edit.donor),
        "receiver": int(edit.receiver), "donor_sign": int(edit.donor_sign),
        "receiver_sign": int(edit.receiver_sign), "score": float(edit.score),
    }


def unique_pool(edits: Iterable[AffineEdit]) -> List[AffineEdit]:
    out: Dict[Tuple[object, ...], AffineEdit] = {}
    for edit in edits:
        out.setdefault(edit_id(edit), edit)
    return list(out.values())


def score_edit(code: AffineCode, grad: torch.Tensor, edit: AffineEdit) -> float:
    alpha = float(code.alpha[edit.row, edit.block, 0].item())
    return alpha * (
        float(grad[edit.row, edit.block, edit.donor].item()) * int(edit.donor_sign)
        - float(grad[edit.row, edit.block, edit.receiver].item()) * int(edit.receiver_sign)
    )


def ranked_pool(
    pool: Sequence[AffineEdit],
    codes: Dict[int, Dict[str, AffineCode]],
    grads: Dict[int, Dict[str, torch.Tensor]],
) -> List[AffineEdit]:
    scored: List[AffineEdit] = []
    for edit in pool:
        value = score_edit(codes[edit.layer][edit.key], grads[edit.layer][edit.key], edit)
        scored.append(AffineEdit(
            edit.layer, edit.key, edit.row, edit.block, edit.donor, edit.receiver,
            edit.donor_sign, edit.receiver_sign, float(value),
        ))
    scored.sort(key=lambda item: (-float(item.score), edit_id(item)))
    return scored


def select_layer_balanced(
    ranked: Sequence[AffineEdit],
    codes: Dict[int, Dict[str, AffineCode]],
    layers: Sequence[int],
    per_layer: int,
) -> Tuple[List[AffineEdit], Dict[int, Dict[str, torch.Tensor]]]:
    states = {
        layer: {key: code.T.clone() for key, code in layer_codes.items()}
        for layer, layer_codes in codes.items()
    }
    counts = {int(layer): 0 for layer in layers}
    selected: List[AffineEdit] = []
    for edit in ranked:
        layer = int(edit.layer)
        if counts.get(layer, 0) >= per_layer:
            continue
        code = codes[layer][edit.key]
        state = states[layer][edit.key]
        if not bool(code.valid[edit.row, edit.block, edit.donor]) or not bool(code.valid[edit.row, edit.block, edit.receiver]):
            continue
        if int(state[edit.row, edit.block, edit.donor]) != int(edit.donor_sign):
            continue
        if int(state[edit.row, edit.block, edit.receiver]) != 0:
            continue
        state[edit.row, edit.block, edit.donor] = 0
        state[edit.row, edit.block, edit.receiver] = int(edit.receiver_sign)
        selected.append(edit)
        counts[layer] += 1
        if all(counts[int(layer)] >= per_layer for layer in layers):
            break
    missing = {layer: per_layer - count for layer, count in counts.items() if count < per_layer}
    if missing:
        raise RuntimeError(f"layer-balanced selection could not fill the frozen budget: {missing}")
    return selected, states


def cardinality_violations(
    codes: Dict[int, Dict[str, AffineCode]],
    states: Dict[int, Dict[str, torch.Tensor]],
) -> int:
    violations = 0
    for layer, layer_codes in codes.items():
        for key, code in layer_codes.items():
            before = (code.T.abs() > 0).sum(dim=-1)
            after = (states[layer][key].abs() > 0).sum(dim=-1)
            violations += int((before != after).sum().item())
    return violations


def changed_coordinates(
    codes: Dict[int, Dict[str, AffineCode]],
    states: Dict[int, Dict[str, torch.Tensor]],
) -> int:
    return sum(
        int((states[layer][key] != code.T).sum().item())
        for layer, layer_codes in codes.items()
        for key, code in layer_codes.items()
    )


def patch_hash(edits: Sequence[AffineEdit]) -> str:
    payload = json.dumps([serialize_edit(edit) for edit in edits], sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def run_method(
    method: str,
    ranked: Sequence[AffineEdit],
    model: torch.nn.Module,
    codes: Dict[int, Dict[str, AffineCode]],
    layers: Sequence[int],
    args: argparse.Namespace,
    device: torch.device,
    fit: List[torch.Tensor],
    val: List[torch.Tensor],
    w2: List[torch.Tensor],
    c4: List[torch.Tensor],
    affine_metrics: Dict[str, float],
    affine_fit: float,
) -> Dict[str, object]:
    selected, states = select_layer_balanced(ranked, codes, layers, args.layer_balanced_k)
    if len(selected) != args.relocations:
        raise RuntimeError(f"{method} selected {len(selected)} relocations, expected {args.relocations}")
    if changed_coordinates(codes, states) != 2 * len(selected):
        raise RuntimeError(f"{method} did not produce two changed coordinates per relocation")
    apply_affine_patch(model, codes, states)
    metrics = eval_metrics(model, device, val, w2, c4)
    fit_nll = evaluate_nll(model, device, fit)
    finite = all(math.isfinite(float(v)) for v in metrics.values()) and math.isfinite(float(fit_nll))
    if not finite:
        raise RuntimeError(f"{method} produced non-finite metrics")
    result = {
        "method": method,
        "num_relocations": len(selected),
        "changed_coordinates": changed_coordinates(codes, states),
        "layer_balanced_k": args.layer_balanced_k,
        "per_layer_relocations": {str(layer): int(sum(int(e.layer) == int(layer) for e in selected)) for layer in layers},
        "patch_hash": patch_hash(selected),
        "selected_patch": [serialize_edit(edit) for edit in selected],
        "metrics": with_ppl(metrics),
        "fit_nll": float(fit_nll),
        "delta_fit_nll": float(fit_nll - affine_fit),
        "delta_vs_affine_nll": metric_delta(metrics, affine_metrics),
        "finite": finite,
        "cardinality_violations": cardinality_violations(codes, states),
    }
    if result["cardinality_violations"] != 0:
        raise RuntimeError(f"{method} violated groupwise cardinality")
    return result


def mean_std(rows: Sequence[Dict[str, object]], method: str, key: str) -> Dict[str, object]:
    values = [float(row["fixed_budget"][method]["delta_vs_affine_nll"][key]) for row in rows]
    return {
        "mean_delta_nll": float(np.mean(values)),
        "std_delta_nll": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "improved_count": int(sum(value < 0.0 for value in values)),
        "n": len(values),
    }


def main() -> None:
    args = parse_args()
    fit_indices = parse_csv_ints(args.fit_indices)
    fit_offsets = parse_csv_ints(args.fit_offsets)
    if len(fit_indices) != len(fit_offsets):
        raise ValueError("--fit-indices and --fit-offsets must have the same length")
    if args.group_size != 128 or args.layer_balanced_k != 16 or args.relocations != 512:
        raise ValueError("the frozen Llama control requires group=128, K=16/layer, and 512 relocations")
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("Llama evaluation-point control requires CUDA")
    device = torch.device("cuda")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    out = Path(args.out_dir) / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    split_rows: List[Dict[str, object]] = []

    for fit_index, fit_offset in zip(fit_indices, fit_offsets):
        split_dir = out / f"fit{fit_index}"
        split_dir.mkdir(parents=True, exist_ok=True)
        result_path = split_dir / "split_result.json"
        if result_path.exists():
            split_rows.append(json.loads(result_path.read_text()))
            log(f"resume: skip completed fit={fit_index} offset={fit_offset}")
            continue
        started = time.time()
        log(f"fit={fit_index} offset={fit_offset}: loading tokenizer and real evaluation data")
        tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        fit, val, w2, c4, data_source = build_splits(
            tokenizer, args.seq_len, args.batch_size, args.fit_batches, args.val_batches,
            args.w2_batches, args.c4_batches, fit_offset, allow_synthetic_fallback=False,
        )
        if any(str(value).startswith("deterministic-fallback") for value in data_source.values()):
            raise RuntimeError("formal Llama control refuses deterministic fallback data")
        model = AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=dtype, low_cpu_mem_usage=True, trust_remote_code=True,
        ).to(device)
        model.config.use_cache = False
        model.eval()
        layers = list(range(len(get_decoder_layers(model))))
        if len(layers) != 32:
            raise ValueError(f"frozen Llama-2-7B control expects 32 decoder layers, found {len(layers)}")
        log(f"fit={fit_index}: model ready, layers={len(layers)}, collecting FP-point gradient")
        fp_qk = snapshot_qk(model, layers)
        fp_metrics = eval_metrics(model, device, val, w2, c4)
        fp_fit = evaluate_nll(model, device, fit)
        fp_grads = collect_grads(model, fit, layers, device, args.grad_batches)
        codes = {
            layer: {key: make_affine_code(fp_qk[layer][key], args.group_size, args.threshold_factor) for key in ("q", "k")}
            for layer in layers
        }
        apply_affine_patch(model, codes)
        affine_metrics = eval_metrics(model, device, val, w2, c4)
        affine_fit = evaluate_nll(model, device, fit)
        q_grads = collect_grads(model, fit, layers, device, args.grad_batches)
        pool: List[AffineEdit] = []
        for layer in layers:
            pool.extend(build_top_candidates(codes, q_grads, layer, args.proposal_keep_per_module))
            pool.extend(build_top_candidates(codes, fp_grads, layer, args.proposal_keep_per_module))
        pool = unique_pool(pool)
        log(f"fit={fit_index}: shared Q/FP legal pool={len(pool)}, scoring both methods")
        q_ranked = ranked_pool(pool, codes, q_grads)
        fp_ranked = ranked_pool(pool, codes, fp_grads)
        fixed_budget = {
            "q_point": run_method("q_point", q_ranked, model, codes, layers, args, device, fit, val, w2, c4, affine_metrics, affine_fit),
            "fp_point": run_method("fp_point", fp_ranked, model, codes, layers, args, device, fit, val, w2, c4, affine_metrics, affine_fit),
        }
        split_result = {
            "status": "complete",
            "fit_index": int(fit_index),
            "fit_offset": int(fit_offset),
            "protocol": {
                "initializer": "ordinary_affine",
                "scope": "all 32 decoder layers, q_proj/k_proj only",
                "same_q0": True,
                "same_shared_candidate_pool": True,
                "candidate_pool": "union of legal Q-point and FP-point CPSR proposals",
                "gradient_evaluation_points": {"q_point": "deployed_affine_Q0", "fp_point": "pre_quantization_W_FP"},
                "action_space_changed_by_fp_baseline": False,
                "allocation": "layer_balanced",
                "layer_balanced_k": int(args.layer_balanced_k),
                "relocations": int(args.relocations),
                "changed_coordinates": int(args.relocations * 2),
                "no_reranking": True,
                "tie_breaking": "(-score, edit_id)",
                "no_refit": True,
                "downstream_selection": False,
                "grad_batches": int(args.grad_batches),
            },
            "data": {"source": data_source, "seq_len": args.seq_len, "batch_size": args.batch_size, "fit_batches": len(fit), "val_batches": len(val), "w2_batches": len(w2), "c4_batches": len(c4)},
            "fp_metrics": with_ppl(fp_metrics),
            "fp_fit_nll": float(fp_fit),
            "affine_baseline_metrics": with_ppl(affine_metrics),
            "affine_baseline_fit_nll": float(affine_fit),
            "candidate_pool_count": len(pool),
            "fixed_budget": fixed_budget,
            "timing_sec": time.time() - started,
        }
        result_path.write_text(json.dumps(split_result, indent=2, ensure_ascii=False))
        split_rows.append(split_result)
        (out / "partial_summary.json").write_text(json.dumps({"splits": split_rows}, indent=2, ensure_ascii=False))
        del model
        gc.collect()
        torch.cuda.empty_cache()
        log(f"fit={fit_index} complete in {time.time() - started:.1f}s")

    result = {
        "status": "complete",
        "experiment": "Llama-2-7B ordinary-affine evaluation-point control",
        "config": vars(args),
        "protocol": {
            "fit_indices": fit_indices,
            "fit_offsets": fit_offsets,
            "scope": "all 32 decoder layers, 64 Q/K modules",
            "shared_q_fp_pool": True,
            "layer_balanced_k": 16,
            "relocations": 512,
            "changed_coordinates": 1024,
            "selection_data_not_used_for_downstream": True,
        },
        "splits": [{k: v for k, v in row.items()} for row in split_rows],
        "aggregate": {
            method: {
                key: mean_std(split_rows, method, key)
                for key in ("val", "wikitext2_untouched", "c4_untouched")
            }
            for method in ("q_point", "fp_point")
        },
        "elapsed_sec": float(sum(float(row["timing_sec"]) for row in split_rows)),
    }
    out_path = out / "eval_point_llama2_result.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    log(f"wrote {out_path}")


if __name__ == "__main__":
    main()
