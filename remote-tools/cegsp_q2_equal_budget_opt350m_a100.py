#!/usr/bin/env python3
"""A100 Q2 run: profile TernRefine-APG and compare ReQuant at matched time.

The two refiners start from one frozen, group-128 affine ternary Q0 over every
OPT-350M attention Q/K projection.  APG selects only on WikiText-2 validation;
WikiText-2 test and a bounded C4 validation slice are evaluated after both
refinement states have been fixed.  ReQuant follows Algorithm 1 of the paper
on the same ternary grid (K=2, T<=4), with calibration-statistic construction
and discrete updates charged against the measured TernRefine wall-clock budget.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import requests
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from cegsp_e1_cross_model_apg import (
    AffineCode,
    AffineEdit,
    apply_affine_patch,
    apply_edits,
    audit_all,
    changed_coordinates,
    get_decoder_layers,
    make_affine_code,
    nonconflicting_prefix,
    restore_qk,
    set_weight,
    snapshot_qk,
    target_qk,
    with_ppl,
)


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def state_hash(codes: Dict[int, Dict[str, AffineCode]], states=None) -> str:
    h = hashlib.sha256()
    for layer in sorted(codes):
        for key in ("q", "k"):
            code = codes[layer][key]
            state = code.T if states is None else states[layer][key]
            h.update(f"L{layer}.{key}".encode())
            h.update(code.mu.contiguous().numpy().tobytes())
            h.update(code.alpha.contiguous().numpy().tobytes())
            h.update(state.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def cardinality_violations(codes, states) -> int:
    count = 0
    for layer, modules in codes.items():
        for key, code in modules.items():
            before = code.T.abs().sum(dim=-1)
            after = states[layer][key].abs().sum(dim=-1)
            count += int((before != after).sum().item())
    return count


def joined_text(dataset, field: str = "text") -> str:
    pieces = []
    for row in dataset:
        text = row.get(field, "")
        if isinstance(text, str) and text.strip():
            pieces.append(text)
    if not pieces:
        raise RuntimeError(f"dataset split has no non-empty {field!r} entries")
    return "\n".join(pieces)


def tokenize_batches(tokenizer, text: str, sequences: int, batch_size: int, seq_len: int, label: str):
    if sequences % batch_size:
        raise ValueError(f"{label}: sequences={sequences} must divide batch_size={batch_size}")
    ids = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    needed = sequences * (seq_len + 1)
    if ids.numel() < needed:
        raise RuntimeError(f"{label}: insufficient real tokens: have={ids.numel()}, need={needed}")
    rows = ids[:needed].view(sequences // batch_size, batch_size, seq_len + 1)
    return [row.clone().contiguous() for row in rows], int(ids.numel())


def get_data(tokenizer, args, out_dir: Path):
    # Explicit, disjoint source splits: train for fit, validation for APG,
    # test for the final WikiText-2 score.  No repeated-token or synthetic fallback.
    train_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    val_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    test_ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    train_text = joined_text(train_ds)
    val_text = joined_text(val_ds)
    test_text = joined_text(test_ds)

    fit, fit_total_tokens = tokenize_batches(
        tokenizer, train_text, args.fit_sequences, args.batch_size, args.seq_len, "fit/train"
    )
    val, val_total_tokens = tokenize_batches(
        tokenizer, val_text, args.selection_sequences, args.batch_size, args.seq_len, "selection/validation"
    )
    w2, w2_total_tokens = tokenize_batches(
        tokenizer, test_text, args.w2_sequences, args.batch_size, args.seq_len, "heldout/wikitext-test"
    )

    params = {
        "dataset": "allenai/c4",
        "config": "en",
        "split": "validation",
        "offset": args.c4_row_offset,
        "length": args.c4_rows,
    }
    cache_path = Path('/root/CEGSP/data') / f'c4-validation-{args.c4_row_offset}-{args.c4_rows}.json'
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        c4_payload = json.loads(cache_path.read_text())
    else:
        for attempt in range(5):
            try:
                response = requests.get("https://datasets-server.huggingface.co/rows", params=params, timeout=45)
                response.raise_for_status()
                c4_payload = response.json()
                cache_path.write_text(json.dumps(c4_payload))
                break
            except requests.RequestException:
                if attempt == 4:
                    raise
                time.sleep(2)
    c4_source_rows = c4_payload.get("rows", [])
    c4_text = "\n".join(
        row.get("row", {}).get("text", "")
        for row in c4_source_rows
        if isinstance(row.get("row", {}).get("text", ""), str)
    )
    if not c4_text.strip():
        raise RuntimeError("C4 validation rows endpoint returned no text")
    c4_ids = tokenizer(c4_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0]
    c4_sequences_actual = min(args.c4_sequences, int(c4_ids.numel()) // (args.seq_len + 1))
    if c4_sequences_actual < 1:
        raise RuntimeError(f"heldout/c4-validation: insufficient real tokens: have={c4_ids.numel()}, need={args.seq_len+1}")
    if c4_sequences_actual < args.c4_sequences:
        log(f"C4 prefix provides {c4_sequences_actual} complete sequences, fewer than requested {args.c4_sequences}; use the full real-token sequences without padding/repetition")
    c4_token_rows = c4_ids[: c4_sequences_actual * (args.seq_len + 1)].view(c4_sequences_actual, args.seq_len + 1)
    if c4_sequences_actual % args.batch_size == 0:
        c4 = list(c4_token_rows.view(c4_sequences_actual // args.batch_size, args.batch_size, args.seq_len + 1).unbind(0))
    else:
        c4 = [c4_token_rows.contiguous()]
    c4_total_tokens = int(c4_ids.numel())
    c4_target_tokens = c4_sequences_actual * args.seq_len

    token_dir = out_dir / "token_ids.pt"
    torch.save({"fit": fit, "validation": val, "wikitext_test": w2, "c4_validation": c4}, token_dir)
    manifest = {
        "source_splits": {
            "fit": "wikitext/wikitext-2-raw-v1:train",
            "apg_selection": "wikitext/wikitext-2-raw-v1:validation",
            "heldout_wikitext": "wikitext/wikitext-2-raw-v1:test",
            "heldout_c4": params,
            "c4_endpoint": "https://datasets-server.huggingface.co/rows",
        },
        "wikitext_rows": {"train": len(train_ds), "validation": len(val_ds), "test": len(test_ds)},
        "text_sha256": {
            "train": sha256_bytes(train_text.encode()),
            "validation": sha256_bytes(val_text.encode()),
            "test": sha256_bytes(test_text.encode()),
            "c4_validation_sample": sha256_bytes(c4_text.encode()),
        },
        "tokenized_input_tokens": {
            "fit_unique": args.fit_sequences * args.seq_len,
            "apg_validation_per_eval": args.selection_sequences * args.seq_len,
            "wikitext_test": args.w2_sequences * args.seq_len,
            "c4_validation": c4_target_tokens,
        },
        "available_source_tokens": {
            "train": fit_total_tokens,
            "validation": val_total_tokens,
            "test": w2_total_tokens,
            "c4_concatenated": c4_total_tokens,
        },
        "c4_rows_returned": len(c4_source_rows),
        "c4_requested_sequences": args.c4_sequences,
        "c4_actual_sequences": c4_sequences_actual,
        "c4_actual_target_tokens": c4_target_tokens,
        "c4_recovery_provenance": c4_payload.get('_provenance'),
        "token_ids_sha256": sha256_file(token_dir),
        "token_ids_file": str(token_dir),
    }
    (out_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return fit, val, w2, c4, manifest


@torch.no_grad()
def evaluate_nll(model, batches: Iterable[torch.Tensor], device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for batch in batches:
        x = batch[:, :-1].to(device, non_blocking=True)
        y = batch[:, 1:].to(device, non_blocking=True)
        logits = model(input_ids=x, use_cache=False).logits.float()
        total_loss += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").item())
        total_tokens += int(y.numel())
    if total_tokens == 0:
        raise RuntimeError("cannot evaluate an empty split")
    return total_loss / total_tokens


def phase_begin(device):
    torch.cuda.synchronize(device)
    start_allocated = torch.cuda.memory_allocated(device)
    start_reserved = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    return {
        "clock": time.perf_counter(),
        "start_allocated_bytes": start_allocated,
        "start_reserved_bytes": start_reserved,
    }


def phase_end(name, start, device):
    torch.cuda.synchronize(device)
    peak_allocated = torch.cuda.max_memory_allocated(device)
    peak_reserved = torch.cuda.max_memory_reserved(device)
    end_allocated = torch.cuda.memory_allocated(device)
    end_reserved = torch.cuda.memory_reserved(device)
    gib = 1024**3
    return {
        "phase": name,
        "seconds": time.perf_counter() - start["clock"],
        "start_allocated_gib": start["start_allocated_bytes"] / gib,
        "start_reserved_gib": start["start_reserved_bytes"] / gib,
        "peak_allocated_gib": peak_allocated / gib,
        "peak_reserved_gib": peak_reserved / gib,
        "incremental_peak_allocated_gib": max(0, peak_allocated - start["start_allocated_bytes"]) / gib,
        "incremental_peak_reserved_gib": max(0, peak_reserved - start["start_reserved_bytes"]) / gib,
        "end_allocated_gib": end_allocated / gib,
        "end_reserved_gib": end_reserved / gib,
    }


def collect_one_gradient(model, batch: torch.Tensor, layers: Sequence[int], device: torch.device):
    old_flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    refs = {}
    for layer in layers:
        refs[layer] = target_qk(model, int(layer))
        for ref in refs[layer].values():
            ref.module.weight.requires_grad_(True)
    model.zero_grad(set_to_none=True)
    model.train(False)
    # Gradient checkpointing recomputes layer activations during the backward
    # pass, so the full-batch (16-sequence) gradient is bit-identical to a plain
    # backward while peak activation memory is bounded to ~one layer.  This is
    # what keeps the gradient stage under a 24GB budget for 7B/8B models without
    # changing the mean gradient in any way.
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    x = batch[:, :-1].to(device)
    y = batch[:, 1:].to(device)
    logits = model(input_ids=x, use_cache=False).logits.float()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    loss_value = float(loss.detach().item())
    model.gradient_checkpointing_disable()
    grads = {}
    for layer in layers:
        grads[layer] = {}
        for key, ref in refs[layer].items():
            grad = ref.module.weight.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError(f"missing/nonfinite QGP gradient at layer={layer}, key={key}")
            grads[layer][key] = grad.detach().float().cpu().clone()
    model.zero_grad(set_to_none=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(old_flags[name])
    return grads, loss_value


def score_qgp_all_modules(codes, grads, layers, top_k_per_module, device, chunk_modules: int = 8, allocation_log=None):
    """Score same-shaped Q/K projections in chunked GPU batches.

    Group-query attention can give Q and K different row counts.  Grouping by
    tensor shape keeps the fast stacked path while supporting those models.
    Each shape group is processed in chunks of ``chunk_modules`` modules so the
    peak memory is bounded instead of materializing the full FP32 stack of every
    module at once.  The ternary state and receiver sign stay int8; only the
    gradient and the two per-coordinate score arrays are FP32.  Results are
    bit-identical to the single-stack path because top-k is per-module (dim=1)
    with no cross-module reduction.
    """
    pools: Dict[int, List[AffineEdit]] = {layer: [] for layer in layers}
    shape_groups = {}
    for layer in layers:
        for key in ("q", "k"):
            shape_groups.setdefault(tuple(codes[layer][key].T.shape), []).append((layer, key))

    gib = 1024**3
    previous_peak = torch.cuda.max_memory_allocated(device) if allocation_log is not None else 0

    def capture_allocation(stage, tensors, shape_group, chunk_start, module_order, chunk):
        nonlocal previous_peak
        if allocation_log is None:
            return
        torch.cuda.synchronize(device)
        current = torch.cuda.memory_allocated(device)
        reserved = torch.cuda.memory_reserved(device)
        peak = torch.cuda.max_memory_allocated(device)
        peak_reserved = torch.cuda.max_memory_reserved(device)

        def describe(value):
            if torch.is_tensor(value):
                return {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                    "numel": value.numel(),
                    "bytes": value.numel() * value.element_size(),
                }
            if isinstance(value, (list, tuple)):
                items = [describe(item) for item in value]
                tensor_items = [item for item in items if item is not None]
                if not tensor_items:
                    return {"count": len(value), "bytes": 0}
                return {
                    "count": len(value),
                    "bytes": sum(item["bytes"] for item in tensor_items),
                    "first_item": tensor_items[0],
                }
            return None

        allocation_log.append({
            "shape_group": list(shape_group),
            "chunk_start": chunk_start,
            "chunk_size": len(chunk),
            "modules": [[int(layer), str(key)] for layer, key in chunk],
            "stage": stage,
            "live_tensors": {name: describe(value) for name, value in tensors.items()},
            "current_allocated_bytes": current,
            "current_reserved_bytes": reserved,
            "peak_allocated_bytes": peak,
            "peak_reserved_bytes": peak_reserved,
            "new_peak_since_previous_capture": peak > previous_peak,
            "new_peak_allocated_bytes": max(0, peak - previous_peak),
        })
        previous_peak = max(previous_peak, peak)

    for shape_group, module_order in shape_groups.items():
        for chunk_start in range(0, len(module_order), chunk_modules):
            chunk = module_order[chunk_start:chunk_start + chunk_modules]
            ts, alphas, grad_groups, valids, rsigns = [], [], [], [], []
            module_shapes = []
            capture_allocation("chunk_start", {}, shape_group, chunk_start, module_order, chunk)
            for layer, key in chunk:
                code = codes[layer][key]
                rows, blocks, group = code.T.shape
                module_shapes.append((rows, blocks, group, code.original_shape[1]))
                ts.append(code.T.to(device=device))  # int8
                alphas.append(code.alpha.to(device=device, dtype=torch.float32))
                valids.append(code.valid.to(device=device))
                # Receiver sign is a coordinate-wise property of the original FP
                # weight relative to its group mean; compute it once per chunk
                # and discard the FP32 padded weight immediately.
                fp = code.fp_padded.to(device=device, dtype=torch.float32)
                rsign = torch.where((fp - code.mu.to(device=device, dtype=torch.float32)) >= 0, 1, -1).to(torch.int8)
                capture_allocation(
                    "per_module_fp32_reference_to_int8_receiver_sign",
                    {"fp_padded_fp32": fp, "receiver_sign_int8": rsign},
                    shape_group, chunk_start, module_order, chunk,
                )
                rsigns.append(rsign)
                del fp
                g = torch.zeros_like(code.fp_padded, dtype=torch.float32, device=device)
                if allocation_log is None:
                    g.view(rows, -1)[:, :code.original_shape[1]] = grads[layer][key].to(device=device, dtype=torch.float32)
                else:
                    grad_gpu = grads[layer][key].to(device=device, dtype=torch.float32)
                    g.view(rows, -1)[:, :code.original_shape[1]] = grad_gpu
                    capture_allocation(
                        "per_module_fp32_gradient_copy_into_padded_buffer",
                        {"gradient_source_cpu": grads[layer][key], "gradient_copy_gpu": grad_gpu, "padded_gradient_gpu": g},
                        shape_group, chunk_start, module_order, chunk,
                    )
                    del grad_gpu
                grad_groups.append(g)
            capture_allocation(
                "per_module_gpu_inputs_built",
                {"T_list": ts, "alpha_list": alphas, "valid_list": valids,
                 "gradient_list": grad_groups, "receiver_sign_list": rsigns},
                shape_group, chunk_start, module_order, chunk,
            )
            T = torch.stack(ts)
            capture_allocation("stack_T", {"T_list": ts, "T": T}, shape_group, chunk_start, module_order, chunk)
            alpha = torch.stack(alphas)
            capture_allocation("stack_alpha", {"alpha_list": alphas, "alpha": alpha}, shape_group, chunk_start, module_order, chunk)
            valid = torch.stack(valids)
            capture_allocation("stack_valid", {"valid_list": valids, "valid": valid}, shape_group, chunk_start, module_order, chunk)
            grad = torch.stack(grad_groups)
            capture_allocation("stack_grad", {"gradient_list": grad_groups, "grad": grad}, shape_group, chunk_start, module_order, chunk)
            receiver_sign = torch.stack(rsigns)
            capture_allocation("stack_receiver_sign", {"receiver_sign_list": rsigns, "receiver_sign": receiver_sign}, shape_group, chunk_start, module_order, chunk)
            if allocation_log is None:
                active = (T != 0) & valid
                inactive = (T == 0) & valid
            else:
                nonzero_mask = T != 0
                capture_allocation("T_nonzero_mask", {"nonzero_mask": nonzero_mask}, shape_group, chunk_start, module_order, chunk)
                active = nonzero_mask & valid
                del nonzero_mask
                capture_allocation("active_mask", {"active": active}, shape_group, chunk_start, module_order, chunk)
                zero_mask = T == 0
                capture_allocation("T_zero_mask", {"zero_mask": zero_mask}, shape_group, chunk_start, module_order, chunk)
                inactive = zero_mask & valid
                del zero_mask
                capture_allocation("inactive_mask", {"inactive": inactive}, shape_group, chunk_start, module_order, chunk)
            capture_allocation("active_inactive_masks", {"active": active, "inactive": inactive}, shape_group, chunk_start, module_order, chunk)
            if allocation_log is None:
                donor_values = (alpha * grad * T).masked_fill(~active, -torch.inf)
            else:
                donor_product = alpha * grad * T
                capture_allocation("donor_product_fp32", {"donor_product": donor_product}, shape_group, chunk_start, module_order, chunk)
                donor_mask = ~active
                capture_allocation("donor_mask_complement", {"donor_mask": donor_mask}, shape_group, chunk_start, module_order, chunk)
                donor_values = donor_product.masked_fill(donor_mask, -torch.inf)
                del donor_product, donor_mask
            capture_allocation("donor_values", {"donor_values": donor_values}, shape_group, chunk_start, module_order, chunk)
            donor_score, donor_index = donor_values.max(dim=-1)
            capture_allocation("donor_argmax", {"donor_score": donor_score, "donor_index": donor_index}, shape_group, chunk_start, module_order, chunk)
            if allocation_log is None:
                receiver_values = (-alpha * grad * receiver_sign.float()).masked_fill(~inactive, -torch.inf)
            else:
                neg_alpha = -alpha
                capture_allocation("receiver_neg_alpha", {"neg_alpha": neg_alpha}, shape_group, chunk_start, module_order, chunk)
                receiver_product_1 = neg_alpha * grad
                del neg_alpha
                capture_allocation("receiver_neg_alpha_times_grad", {"receiver_product_1": receiver_product_1}, shape_group, chunk_start, module_order, chunk)
                receiver_sign_fp32 = receiver_sign.float()
                capture_allocation("receiver_sign_fp32_temporary", {"receiver_sign_int8": receiver_sign, "receiver_sign_fp32": receiver_sign_fp32}, shape_group, chunk_start, module_order, chunk)
                receiver_product_2 = receiver_product_1 * receiver_sign_fp32
                del receiver_product_1, receiver_sign_fp32
                capture_allocation("receiver_product_fp32", {"receiver_product_2": receiver_product_2}, shape_group, chunk_start, module_order, chunk)
                receiver_mask = ~inactive
                capture_allocation("receiver_mask_complement", {"receiver_mask": receiver_mask}, shape_group, chunk_start, module_order, chunk)
                receiver_values = receiver_product_2.masked_fill(receiver_mask, -torch.inf)
                del receiver_product_2, receiver_mask
            capture_allocation("receiver_values", {"receiver_values": receiver_values}, shape_group, chunk_start, module_order, chunk)
            receiver_score, receiver_index = receiver_values.max(dim=-1)
            capture_allocation("receiver_argmax", {"receiver_score": receiver_score, "receiver_index": receiver_index}, shape_group, chunk_start, module_order, chunk)
            group_scores = donor_score + receiver_score
            group_scores = group_scores.masked_fill(alpha.squeeze(-1) == 0, -torch.inf)
            flat_scores = group_scores.flatten(start_dim=1)
            capture_allocation("group_and_flat_scores", {"group_scores": group_scores, "flat_scores": flat_scores}, shape_group, chunk_start, module_order, chunk)
            keep = min(top_k_per_module, flat_scores.shape[1])
            top_values, top_indices = torch.topk(flat_scores, k=keep, dim=1)
            capture_allocation("topk", {"top_values": top_values, "top_indices": top_indices}, shape_group, chunk_start, module_order, chunk)
            torch.cuda.synchronize(device)

            values_cpu = top_values.cpu()
            indices_cpu = top_indices.cpu()
            donor_cpu = donor_index.cpu()
            receiver_cpu = receiver_index.cpu()
            sign_cpu = T.cpu()
            receiver_sign_cpu = receiver_sign.cpu()
            capture_allocation(
                "cpu_candidate_copies",
                {"values_cpu": values_cpu, "indices_cpu": indices_cpu, "donor_cpu": donor_cpu,
                 "receiver_cpu": receiver_cpu, "sign_cpu": sign_cpu, "receiver_sign_cpu": receiver_sign_cpu},
                shape_group, chunk_start, module_order, chunk,
            )
            for m, (layer, key) in enumerate(chunk):
                rows, blocks, _group, _cols = module_shapes[m]
                for rank in range(keep):
                    score = float(values_cpu[m, rank].item())
                    if not math.isfinite(score):
                        continue
                    flat = int(indices_cpu[m, rank].item())
                    row, block = flat // blocks, flat % blocks
                    donor = int(donor_cpu[m, row, block].item())
                    receiver = int(receiver_cpu[m, row, block].item())
                    pools[layer].append(
                        AffineEdit(
                            layer=int(layer), key=str(key), row=row, block=block, donor=donor,
                            receiver=receiver, donor_sign=int(sign_cpu[m, row, block, donor].item()),
                            receiver_sign=int(receiver_sign_cpu[m, row, block, receiver].item()), score=score,
                        )
                    )
            del T, alpha, valid, grad, receiver_sign, donor_values, receiver_values, group_scores, flat_scores
            del top_values, top_indices, donor_index, receiver_index, donor_score, receiver_score
            del ts, alphas, grad_groups, valids, rsigns, values_cpu, indices_cpu, donor_cpu, receiver_cpu, sign_cpu, receiver_sign_cpu
            capture_allocation(
                "chunk_temporaries_released",
                {"active_mask_still_referenced": active, "inactive_mask_still_referenced": inactive,
                 "last_gradient_alias": g, "last_receiver_sign_alias": rsign},
                shape_group, chunk_start, module_order, chunk,
            )
    return pools


def choose_fixed_rankings(layer_pools, layers, max_k):
    rankings = {}
    for layer in layers:
        pool = sorted(layer_pools[layer], key=lambda e: (-e.score, e.key, e.row, e.block))
        rankings[layer] = nonconflicting_prefix(pool, max_k)
    return rankings


def save_states(codes, states, path: Path):
    torch.save(
        {"states": {int(layer): {str(key): value.detach().cpu().to(torch.int8) for key, value in modules.items()} for layer, modules in states.items()},
         "state_hash": state_hash(codes, states)},
        path,
    )


def capture_qk_inputs(model, batches, layers, device):
    captured = {(int(layer), key): [] for layer in layers for key in ("q", "k")}
    hooks = []
    for layer in layers:
        refs = target_qk(model, int(layer))
        for key, ref in refs.items():
            def hook(_module, args, _layer=int(layer), _key=str(key)):
                if not args or args[0].ndim != 3:
                    raise RuntimeError(f"invalid activation input at L{_layer}.{_key}")
                captured[(_layer, _key)].append(args[0].detach().float().reshape(-1, args[0].shape[-1]).cpu())
            hooks.append(ref.module.register_forward_pre_hook(hook))
    try:
        model.eval()
        with torch.no_grad():
            for batch in batches:
                model(input_ids=batch[:, :-1].to(device), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {key: torch.cat(chunks, dim=0).contiguous() for key, chunks in captured.items()}


def build_requant_stats(model, fit, codes, fp_qk, layers, device):
    restore_qk(model, fp_qk)
    x = capture_qk_inputs(model, fit, layers, device)
    apply_affine_patch(model, codes)
    xe = capture_qk_inputs(model, fit, layers, device)
    order = [(layer, key) for layer in layers for key in ("q", "k")]
    x_gpu = torch.stack([x[(layer, key)].to(device=device, dtype=torch.float32) for layer, key in order])
    xe_gpu = torch.stack([xe[(layer, key)].to(device=device, dtype=torch.float32) for layer, key in order])
    denom = float(x_gpu.shape[1])
    H = torch.bmm(xe_gpu.transpose(1, 2), xe_gpu) / denom
    B = torch.bmm((xe_gpu - x_gpu).transpose(1, 2), xe_gpu) / denom
    W = torch.stack([fp_qk[layer][key].to(device=device, dtype=torch.float32) for layer, key in order])
    mus, alphas, states = [], [], []
    for layer, key in order:
        code = codes[layer][key]
        rows, blocks, group = code.T.shape
        mus.append(code.mu.expand(-1, -1, group).reshape(rows, -1).to(device=device, dtype=torch.float32))
        alphas.append(code.alpha.expand(-1, -1, group).reshape(rows, -1).to(device=device, dtype=torch.float32))
        states.append(code.T.reshape(rows, -1).to(device=device, dtype=torch.int8))
    mu = torch.stack(mus)
    alpha = torch.stack(alphas)
    T = torch.stack(states)
    q = mu + alpha * T.float()
    G = 2.0 * (torch.bmm(W - q, H) - torch.bmm(W, B))
    torch.cuda.synchronize(device)
    return {"order": order, "X": x, "Xe": xe, "H": H, "B": B, "W": W, "mu": mu,
            "alpha": alpha, "T": T, "q": q, "G": G, "tokens_per_module": int(x_gpu.shape[1])}


def requant_budgeted_updates(stats, budget_sec, args, device):
    """Vectorized rows/modules, sequential columns; checkpoint only legal grid states."""
    start = time.perf_counter()
    T, alpha, q, G, H = stats["T"], stats["alpha"], stats["q"], stats["G"], stats["H"]
    modules, rows, dim = T.shape
    choices = torch.tensor([-1, 0, 1], dtype=torch.float32, device=device)
    accepted_total = torch.zeros((), dtype=torch.int64, device=device)
    objective_delta = torch.zeros((), dtype=torch.float64, device=device)
    completed_columns = [0 for _ in range(args.requant_sweeps)]
    completed_blocks = 0
    stopped_for_budget = False
    stop_reason = "paper_sweep_limit"
    max_block_sec = 0.0
    for sweep in range(args.requant_sweeps):
        for j0 in range(0, dim, args.rq_block_columns):
            elapsed = time.perf_counter() - start
            safety = max(args.budget_safety_sec, max_block_sec * 2.0)
            if elapsed + safety >= budget_sec:
                stopped_for_budget = True
                stop_reason = "budget_guard_before_legal_column_block"
                break
            block_start = time.perf_counter()
            j1 = min(dim, j0 + args.rq_block_columns)
            for j in range(j0, j1):
                old = T[:, :, j].float()
                scale = alpha[:, :, j]
                grad_j = G[:, :, j]
                d = scale.unsqueeze(-1) * (choices.view(1, 1, 3) - old.unsqueeze(-1))
                changes = -d * grad_j.unsqueeze(-1) + d.square() * H[:, j, j].view(modules, 1, 1)
                same = choices.view(1, 1, 3) == old.unsqueeze(-1)
                changes = changes.masked_fill(same, torch.inf)
                best_change, best_idx = changes.min(dim=-1)
                accept = best_change < 0.0
                new_state = choices[best_idx]
                delta = torch.where(accept, scale * (new_state - old), torch.zeros_like(old))
                T[:, :, j] = torch.where(accept, new_state, old).to(torch.int8)
                q[:, :, j].add_(delta)
                G.sub_(2.0 * delta.unsqueeze(-1) * H[:, j, :].unsqueeze(1))
                accepted_total.add_(accept.sum())
                objective_delta.add_(best_change.masked_fill(~accept, 0.0).double().sum())
            torch.cuda.synchronize(device)
            block_sec = time.perf_counter() - block_start
            max_block_sec = max(max_block_sec, block_sec)
            completed_blocks += 1
            completed_columns[sweep] += j1 - j0
            elapsed = time.perf_counter() - start
            if elapsed >= budget_sec:
                stopped_for_budget = True
                stop_reason = "budget_reached_after_legal_column_block"
                break
        if stopped_for_budget:
            break
    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    return {
        "update_seconds": elapsed,
        "sweeps_completed_or_partial": sum(1 for n in completed_columns if n == dim),
        "columns_completed_per_sweep": completed_columns,
        "completed_legal_column_blocks": completed_blocks,
        "accepted_coordinate_updates": int(accepted_total.item()),
        "quadratic_objective_delta_sum": float(objective_delta.item()),
        "remaining_update_budget_seconds": float(budget_sec),
        "budget_stopped": stopped_for_budget,
        "stop_reason": stop_reason,
        "largest_column_block_seconds": max_block_sec,
    }


def run_requant(model, fit, codes, fp_qk, layers, args, device, out_dir, budget_sec):
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    stats = build_requant_stats(model, fit, codes, fp_qk, layers, device)
    stats_elapsed = time.perf_counter() - start
    torch.cuda.synchronize(device)
    stats_profile = {
        "seconds": stats_elapsed,
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / (1024**3),
        "unique_calibration_tokens": stats["tokens_per_module"],
        "forward_token_evaluations": 2 * stats["tokens_per_module"],
        "modules": len(stats["order"]),
    }
    remaining = max(0.0, budget_sec - stats_elapsed)
    torch.cuda.reset_peak_memory_stats(device)
    update = requant_budgeted_updates(stats, budget_sec - stats_elapsed, args, device) if remaining > 0 else {
        "update_seconds": 0.0, "sweeps_completed_or_partial": 0,
        "columns_completed_per_sweep": [0 for _ in range(args.requant_sweeps)],
        "completed_legal_column_blocks": 0, "accepted_coordinate_updates": 0,
        "quadratic_objective_delta_sum": 0.0, "budget_seconds_for_updates_including_stats": max(0.0, budget_sec-stats_elapsed),
        "budget_stopped": True, "stop_reason": "statistics_preparation_exceeded_total_budget", "largest_column_block_seconds": 0.0,
    }
    update_profile = {
        "seconds": update["update_seconds"],
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
        "peak_reserved_gib": torch.cuda.max_memory_reserved(device) / (1024**3),
    }
    # Method budget stops after statistics and discrete updates; exporting the
    # chosen legal state and writing artifacts are common reporting overhead.
    actual = time.perf_counter() - start
    states = {layer: {key: codes[layer][key].T.clone() for key in ("q", "k")} for layer in layers}
    for index, (layer, key) in enumerate(stats["order"]):
        states[layer][key] = stats["T"][index].reshape_as(codes[layer][key].T).detach().cpu().to(torch.int8)
    state_file = out_dir / "requant_state.pt"
    save_states(codes, states, state_file)
    total_profile = {
        "refinement_seconds": actual,
        "budget_seconds": budget_sec,
        "within_budget": actual <= budget_sec,
        "budget_tolerance_sec": args.budget_tolerance_sec,
        "statistics": stats_profile,
        "updates": update_profile,
        "update_trace": update,
        "state_hash": state_hash(codes, states),
        "state_file": str(state_file),
        "changed_coordinates": changed_coordinates(codes, states),
        "cardinality_violations": cardinality_violations(codes, states),
        "audit": audit_all(codes, states),
        "algorithm": {
            "source": "ReQuant Algorithm 1, arXiv:2608.07019v1",
            "grid": "fixed groupwise affine ternary Q=mu+alpha*T, T in {-1,0,+1}; mu/alpha frozen",
            "K": args.requant_neighbor_k,
            "T_max": args.requant_sweeps,
            "acceptance": "exact quadratic delta < 0",
            "coordinate_order": "sweep -> input coordinate; all output rows and all Q/K modules vectorized together",
            "selection": "no validation-based checkpoint selection in vanilla ReQuant; time budget truncates only at legal coordinate-block boundaries",
            "official_author_code": False,
        },
    }
    del stats
    return states, total_profile


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="/root/CEGSP/models/opt-350m")
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-dir", default="/root/CEGSP/results/remote-runs")
    p.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--fit-sequences", type=int, default=16)
    p.add_argument("--selection-sequences", type=int, default=32)
    p.add_argument("--w2-sequences", type=int, default=32)
    p.add_argument("--c4-sequences", type=int, default=16)
    p.add_argument("--c4-rows", type=int, default=32)
    p.add_argument("--c4-row-offset", type=int, default=0)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--threshold-factor", type=float, default=0.75)
    p.add_argument("--apg-ks", default="1,2,4,8,16,32,64")
    p.add_argument("--top-k-per-module", type=int, default=256)
    p.add_argument("--requant-sweeps", type=int, default=4)
    p.add_argument("--requant-neighbor-k", type=int, default=2)
    p.add_argument("--rq-block-columns", type=int, default=4)
    p.add_argument("--budget-safety-sec", type=float, default=0.05)
    p.add_argument("--budget-tolerance-sec", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=20261110)
    return p.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    if args.requant_neighbor_k != 2 or args.requant_sweeps != 4:
        raise ValueError("ReQuant paper setting is fixed to K=2, T=4")
    if args.group_size != 128:
        raise ValueError("the preregistered shared initializer uses group_size=128")
    if args.dtype == "bf16" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("requested bf16 but the selected GPU does not support it")
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    layers = list(range(24))
    out_dir = Path(args.out_dir) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    log(f"run_id={args.run_id} gpu={torch.cuda.get_device_name(0)} torch={torch.__version__} cuda={torch.version.cuda}")

    setup_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    fit, val, w2, c4, data_manifest = get_data(tokenizer, args, out_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=dtype, low_cpu_mem_usage=True, use_safetensors=False
    ).to(device)
    model.config.use_cache = False
    model.eval()
    if len(get_decoder_layers(model)) != len(layers):
        raise RuntimeError("OPT layer count differs from the frozen 24-layer protocol")
    setup_sec = time.perf_counter() - setup_start
    log(f"loaded model and real data; setup_sec={setup_sec:.2f}; fit={args.fit_sequences*args.seq_len} val={args.selection_sequences*args.seq_len} tokens/eval")

    # One shared affine ternary Q0; common setup is reported separately and
    # excluded from both refinement budgets.
    q0_start = time.perf_counter()
    fp_qk = snapshot_qk(model, layers)
    codes = {
        layer: {key: make_affine_code(fp_qk[layer][key], args.group_size, args.threshold_factor) for key in ("q", "k")}
        for layer in layers
    }
    q0_states = {layer: {key: code.T.clone() for key, code in codes[layer].items()} for layer in layers}
    q0_hash = state_hash(codes, q0_states)
    apply_affine_patch(model, codes, q0_states)
    q0_sec = time.perf_counter() - q0_start
    q0_state_file = out_dir / "q0_state.pt"
    save_states(codes, q0_states, q0_state_file)
    log(f"shared Q0 created; q0_sec={q0_sec:.2f}; q0_hash={q0_hash}")

    # TernRefine profiling: one quantized-point gradient; fixed QGP ranking;
    # layer-balanced conflict-free prefixes; APG validation only.
    phase_rows = []
    start = phase_begin(device)
    grads, fit_nll = collect_one_gradient(model, fit[0], layers, device)
    phase_rows.append(phase_end("gradient_collection", start, device))
    log(f"gradient stage done; fit_nll={fit_nll:.8f}; seconds={phase_rows[-1]['seconds']:.3f}")

    start = phase_begin(device)
    layer_pools = score_qgp_all_modules(codes, grads, layers, args.top_k_per_module, device)
    phase_rows.append(phase_end("qgp_scoring", start, device))

    start = phase_begin(device)
    apg_ks = [int(x) for x in args.apg_ks.split(",") if x.strip()]
    if sorted(set(apg_ks)) != apg_ks or any(k <= 0 for k in apg_ks):
        raise ValueError("APG K values must be unique, positive, and increasing")
    rankings = choose_fixed_rankings(layer_pools, layers, max(apg_ks))
    candidate_counts = {str(layer): {"scored": len(layer_pools[layer]), "eligible": len(rankings[layer])} for layer in layers}
    phase_rows.append(phase_end("candidate_selection", start, device))
    del grads, layer_pools

    start = phase_begin(device)
    q0_val_nll = evaluate_nll(model, val, device)
    best_val_nll = q0_val_nll
    selected_k = 0
    selected_states = {layer: {key: value.clone() for key, value in q0_states[layer].items()} for layer in layers}
    apg_curve = [{
        "K_per_layer": 0,
        "relocations": 0,
        "changed_coordinates": 0,
        "val_nll": q0_val_nll,
        "val_ppl": math.exp(q0_val_nll),
        "validation_tokens": args.selection_sequences * args.seq_len,
        "seconds": None,
        "status": "Q0_baseline",
    }]
    for k in apg_ks:
        eval_start = time.perf_counter()
        edits = []
        for layer in layers:
            edits.extend(rankings[layer][:k])
        edits.sort(key=lambda e: (-e.score, e.layer, e.key, e.row, e.block))
        states = apply_edits(codes, edits)
        apply_affine_patch(model, codes, states)
        val_nll = evaluate_nll(model, val, device)
        torch.cuda.synchronize(device)
        row = {
            "K_per_layer": k,
            "relocations": len(edits),
            "changed_coordinates": 2 * len(edits),
            "val_nll": val_nll,
            "val_ppl": math.exp(val_nll),
            "validation_tokens": args.selection_sequences * args.seq_len,
            "seconds": time.perf_counter() - eval_start,
        }
        improved = math.isfinite(val_nll) and val_nll < best_val_nll
        row["improved_vs_previous_selected"] = improved
        apg_curve.append(row)
        log(f"APG K={k}: val_nll={val_nll:.8f} relocations={len(edits)} seconds={row['seconds']:.3f}")
        if improved:
            selected_k = k
            best_val_nll = val_nll
            selected_states = {layer: {key: value.clone() for key, value in states[layer].items()} for layer in layers}
        else:
            row["stop_reason"] = "first_non_improvement"
            break
    apply_affine_patch(model, codes, q0_states)
    phase_rows.append(phase_end("apg_validation", start, device))
    ternrefine_total_sec = sum(row["seconds"] for row in phase_rows if row["phase"] in {
        "gradient_collection", "qgp_scoring", "candidate_selection", "apg_validation"
    })
    ternrefine_state_file = out_dir / "ternrefine_state.pt"
    save_states(codes, selected_states, ternrefine_state_file)
    ternrefine_profile = {
        "phases": phase_rows,
        "refinement_seconds": ternrefine_total_sec,
        "phase_sum_definition": "gradient + QGP scoring + fixed candidate selection + Q0/K APG validation; shared model/Q0/data loading and final W2/C4 evaluation excluded",
        "apg_curve": apg_curve,
        "selected_K_per_layer": selected_k,
        "selected_validation_nll": best_val_nll,
        "validation_unique_tokens_per_forward": args.selection_sequences * args.seq_len,
        "validation_forward_count": len(apg_curve),
        "cumulative_validation_token_evaluations": len(apg_curve) * args.selection_sequences * args.seq_len,
        "candidate_counts_by_layer": candidate_counts,
        "state_hash": state_hash(codes, selected_states),
        "state_file": str(ternrefine_state_file),
        "changed_coordinates": changed_coordinates(codes, selected_states),
        "audit": audit_all(codes, selected_states),
    }
    log(f"TernRefine total refinement budget={ternrefine_total_sec:.3f}s; selected K={selected_k}")

    # Free gradient/candidate temporaries before the ReQuant calibration and
    # update stages.  ReQuant starts again from the exact Q0 state.
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    apply_affine_patch(model, codes, q0_states)
    requant_states, requant_profile = run_requant(
        model, fit, codes, fp_qk, layers, args, device, out_dir, ternrefine_total_sec
    )
    log(f"ReQuant elapsed={requant_profile['refinement_seconds']:.3f}s budget={ternrefine_total_sec:.3f}s within={requant_profile['within_budget']}")

    # Final holdout evaluation only after each method's chosen state is fixed.
    eval_results = {}
    final_states = {"q0": q0_states, "ternrefine_apg": selected_states, "requant_budgeted": requant_states}
    for name, states in final_states.items():
        apply_affine_patch(model, codes, states)
        w2_nll = evaluate_nll(model, w2, device)
        c4_nll = evaluate_nll(model, c4, device)
        eval_results[name] = {
            "wikitext2_test": {"nll": w2_nll, "ppl": math.exp(w2_nll), "tokens": args.w2_sequences * args.seq_len},
            "c4_validation_sample": {"nll": c4_nll, "ppl": math.exp(c4_nll), "tokens": args.c4_sequences * args.seq_len},
        }
    q0_metrics = eval_results["q0"]
    for name in ("ternrefine_apg", "requant_budgeted"):
        eval_results[name]["delta_nll_vs_q0"] = {
            dataset: eval_results[name][dataset]["nll"] - q0_metrics[dataset]["nll"]
            for dataset in ("wikitext2_test", "c4_validation_sample")
        }

    integrity = {
        "same_q0_hash": q0_hash == state_hash(codes, q0_states),
        "ternrefine_starts_from_q0": True,
        "requant_starts_from_q0": True,
        "fit_train_validation_test_disjoint_by_dataset_split": True,
        "apg_selection_uses_only_wikitext_validation": True,
        "heldout_wikitext_c4_not_used_for_selection": True,
        "synthetic_or_repeated_data_fallback": False,
        "ternrefine_legal_states": int(ternrefine_profile["audit"]["total_illegal_states"]) == 0,
        "requant_legal_states": int(requant_profile["audit"]["total_illegal_states"]) == 0,
        "requant_budget_match_with_tolerance": bool(requant_profile["within_budget"]),
        "requant_cardinality_not_matched": True,
    }
    model_weight_files = [Path(args.model) / p for p in ("model.safetensors", "pytorch_model.bin") if (Path(args.model) / p).exists()]
    result = {
        "run_id": args.run_id,
        "status": "complete",
        "experiment": "OPT-350M TernRefine APG profiling and matched wall-clock ReQuant comparison",
        "config": vars(args),
        "environment": {
            "python": os.sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
            "transformers": __import__("transformers").__version__, "datasets": __import__("datasets").__version__,
            "gpu": torch.cuda.get_device_name(0), "gpu_properties": str(torch.cuda.get_device_properties(0)),
            "model_type": model.config.model_type, "model_commit": getattr(model.config, "_commit_hash", None),
            "weight_files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in model_weight_files],
        },
        "protocol": {
            "common_initializer": "OPT-350M BF16 weights; all 24 decoder layers Q/K; groupwise affine Q=mu+alpha*T; group=128; threshold_factor=0.75; frozen mu/alpha",
            "ternrefine": "one averaged CE gradient over one 16-sequence fit batch; GPU-parallel QGP scoring; fixed ranking; K={1,2,4,8,16,32,64} legal relocations per layer; validation first non-improvement",
            "requant": "paper Algorithm 1 on same ternary grid; K=2, T<=4; exact quadratic update; all 24 decoder layers Q/K; calibration and updates charged to TernRefine wall time",
            "compute_budget": "single A100 GPU wall-clock seconds; common Q0/model/data setup and final W2/C4 evaluation excluded from both refinement budgets",
            "equivalence_limit": "same initialization and wall budget; ReQuant is unconstrained in group cardinality, so this is not a cardinality-matched comparison",
        },
        "data": data_manifest,
        "shared_q0": {
            "state_hash": q0_hash, "state_file": str(q0_state_file), "initializer_seconds_excluded_from_budget": q0_sec,
            "audit": audit_all(codes, q0_states),
        },
        "setup_seconds_excluded_from_budget": setup_sec,
        "ternrefine_apg": ternrefine_profile,
        "requant_budgeted": requant_profile,
        "final_heldout_metrics": eval_results,
        "integrity": integrity,
        "integrity_pass": all(v for k, v in integrity.items() if k != "synthetic_or_repeated_data_fallback") and not integrity["synthetic_or_repeated_data_fallback"],
        "model_layer_count": len(get_decoder_layers(model)),
    }
    result_path = out_dir / "q2_equal_budget_result.json"
    result_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    summary = {
        "run_id": args.run_id,
        "result": str(result_path),
        "gpu": torch.cuda.get_device_name(0),
        "shared_q0_hash": q0_hash,
        "ternrefine_budget_sec": ternrefine_total_sec,
        "requant_actual_sec": requant_profile["refinement_seconds"],
        "requant_within_budget": requant_profile["within_budget"],
        "selected_k": selected_k,
        "heldout_metrics": eval_results,
        "integrity": integrity,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    log(f"RESULT {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
