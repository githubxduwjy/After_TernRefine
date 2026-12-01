#!/usr/bin/env python3
"""RQ1-E04: quantized-point LM/task gradients, frozen candidates, task selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e01_occupancy_opt350m as e01


TASKS = ("hellaswag", "piqa")
METHODS = (
    ("ternrefine_cpsr", "cpsr"),
    ("qgp_addition_only", "addition"),
    ("qgp_removal_only", "removal"),
    ("qgp_free_occupancy", "free"),
    ("random_addition", "random_addition"),
    ("random_removal", "random_removal"),
)
BUDGETS = (8, 16, 32, 64, 128)
SAMPLE_SIZES = (128, 256)
OBJECTIVES = ("lm", "task")


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tensor_hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def action_signature(actions):
    return sorted((int(a["layer"]), str(a["key"]), int(a["row"]), int(a["block"]),
                   int(a["index"]), int(a["old"]), int(a["new"])) for a in actions)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--selection-result", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="facebook/opt-350m")
    p.add_argument("--seed", type=int, default=20261127)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--task-batch-docs", type=int, default=4)
    return p.parse_args()


def task_example(task, doc: dict[str, Any], row_index: int) -> dict[str, Any]:
    context = task.doc_to_text(doc)
    choices = task.doc_to_choice(doc)
    label = int(task.doc_to_target(doc))
    if not isinstance(context, str) or not choices or not 0 <= label < len(choices):
        raise RuntimeError(f"invalid multiple-choice training row task={task.config.task} row={row_index}")
    return {"row_index": int(row_index), "context": context,
            "choices": [str(x) for x in choices], "label": label}


def nested_task_samples(task, seed: int):
    docs = list(task.training_docs())
    if len(docs) < 512:
        raise RuntimeError(f"task {task.config.task} has only {len(docs)} training examples")
    salt = 0 if task.config.task == "hellaswag" else 1009
    order = list(range(len(docs)))
    random.Random(seed + salt).shuffle(order)
    calibration = [task_example(task, docs[idx], idx) for idx in order[:256]]
    selection = [task_example(task, docs[idx], idx) for idx in order[256:512]]
    return calibration, selection, {
        "train_rows": len(docs), "permutation_seed": seed + salt,
        "calibration_row_indices_sha256": hashlib.sha256(
            json.dumps(order[:256], separators=(",", ":")).encode()).hexdigest(),
        "selection_row_indices_sha256": hashlib.sha256(
            json.dumps(order[256:512], separators=(",", ":")).encode()).hexdigest(),
        "calibration_row_indices": order[:256],
        "selection_row_indices": order[256:512],
        "calibration_selection_disjoint": not set(order[:256]) & set(order[256:512]),
    }


def encode_pair(tokenizer, context: str, continuation: str, max_length: int):
    n_spaces = len(context) - len(context.rstrip())
    if n_spaces:
        continuation = context[-n_spaces:] + continuation
        context = context[:-n_spaces]
    whole = tokenizer.encode(context + continuation, add_special_tokens=False)
    prefix = tokenizer.encode(context, add_special_tokens=False)
    cont = whole[len(prefix):]
    if not cont:
        raise RuntimeError("empty continuation after canonical HFLM tokenization")
    if len(cont) > max_length:
        raise RuntimeError(f"continuation length {len(cont)} exceeds max_length={max_length}")
    combined = (prefix + cont)[-(max_length + 1):]
    input_ids = combined[:-1]
    if len(input_ids) < len(cont):
        raise RuntimeError("context truncation removed continuation prediction positions")
    return input_ids, cont


def encode_example(tokenizer, example, max_length):
    rows = []
    for choice in example["choices"]:
        rows.append(encode_pair(tokenizer, example["context"], choice, max_length))
    return rows


def padded_batch(encoded_rows, pad_id: int, device):
    lengths = [len(x[0]) for x in encoded_rows]
    maxlen = max(lengths)
    ids = torch.full((len(encoded_rows), maxlen), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((len(encoded_rows), maxlen), dtype=torch.long, device=device)
    for i, (inp, _) in enumerate(encoded_rows):
        ids[i, :len(inp)] = torch.tensor(inp, dtype=torch.long, device=device)
        mask[i, :len(inp)] = 1
    return ids, mask, lengths


def score_encoded_batch(model, encoded_examples, labels, pad_id, device):
    flat = [row for rows in encoded_examples for row in rows]
    ids, mask, lengths = padded_batch(flat, pad_id, device)
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits.float()
    all_scores = []
    pos = 0
    for rows in encoded_examples:
        scores = []
        for _ in rows:
            input_ids, continuation = flat[pos]
            length = lengths[pos]
            count = len(continuation)
            start = length - count
            target = torch.tensor(continuation, dtype=torch.long, device=device)
            selected_logits = logits[pos, start:length]
            score = F.log_softmax(selected_logits, dim=-1).gather(1, target[:, None]).sum() / count
            scores.append(score)
            pos += 1
        all_scores.append(torch.stack(scores))
    losses = [F.cross_entropy(scores[None, :], torch.tensor([label], device=device))
              for scores, label in zip(all_scores, labels)]
    return all_scores, losses


def configure_qk_grad(model, layers):
    old = {name: p.requires_grad for name, p in model.named_parameters()}
    for p in model.parameters():
        p.requires_grad_(False)
    refs = {}
    for layer in layers:
        refs[layer] = common.target_qk(model, layer)
        for ref in refs[layer].values():
            ref.module.weight.requires_grad_(True)
    return old, refs


def pull_qk_grads(refs):
    grads = {}
    for layer, modules in refs.items():
        grads[layer] = {}
        for key, ref in modules.items():
            grad = ref.module.weight.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError(f"missing/nonfinite Q/K task gradient at layer={layer}, key={key}")
            grads[layer][key] = grad.detach().float().cpu().clone()
    return grads


def clear_qk_grads(refs):
    for modules in refs.values():
        for ref in modules.values():
            ref.module.weight.grad = None


def task_gradients(model, tokenizer, task, examples, layers, device,
                   max_length, batch_docs):
    """Accumulate per-example choice CE gradients for nested 128/256 samples."""
    old_flags, refs = configure_qk_grad(model, layers)
    model.eval()
    model.zero_grad(set_to_none=True)
    snapshots = {}
    first_half = None
    for start in range(0, len(examples), batch_docs):
        batch = examples[start:start + batch_docs]
        encoded = [encode_example(tokenizer, row, max_length) for row in batch]
        _, losses = score_encoded_batch(model, encoded, [r["label"] for r in batch],
                                        tokenizer.pad_token_id, device)
        torch.stack(losses).sum().backward()
        done = start + len(batch)
        if done == 128:
            first_half = pull_qk_grads(refs)
            snapshots[128] = {l: {k: v / 128.0 for k, v in mods.items()}
                              for l, mods in first_half.items()}
            clear_qk_grads(refs)
        if done == 256:
            second_half = pull_qk_grads(refs)
            snapshots[256] = {l: {k: (first_half[l][k] + second_half[l][k]) / 256.0
                                  for k in ("q", "k")} for l in layers}
        if done % 32 == 0:
            print(f"[E04] task-gradient task={task.config.task} examples={done}/256", flush=True)
    for name, p in model.named_parameters():
        p.requires_grad_(old_flags[name])
    return snapshots


def lm_gradients(model, train_ids, layers, device):
    """Nested 128/256 WikiText token-CE gradients starting at sequence 1024."""
    seq_len = 128
    start = 1024 * (seq_len + 1)
    token_rows = train_ids[start:start + 256 * (seq_len + 1)].view(256, seq_len + 1)
    old_flags, refs = configure_qk_grad(model, layers)
    model.eval()
    model.zero_grad(set_to_none=True)
    first_grads = None
    snapshots = {}
    processed = 0
    micro = 8
    for i in range(0, 256, micro):
        batch = token_rows[i:i + micro]
        x = batch[:, :-1].to(device)
        y = batch[:, 1:].to(device)
        logits = model(input_ids=x, use_cache=False).logits.float()
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum").backward()
        processed += len(batch)
        if processed == 128:
            first_grads = pull_qk_grads(refs)
            snapshots[128] = {l: {k: v / (128 * seq_len) for k, v in mods.items()}
                              for l, mods in first_grads.items()}
            clear_qk_grads(refs)
        if processed == 256:
            second_grads = pull_qk_grads(refs)
            snapshots[256] = {l: {k: (first_grads[l][k] + second_grads[l][k]) / (256 * seq_len)
                                  for k in ("q", "k")} for l in layers}
        if processed % 32 == 0:
            print(f"[E04] LM-gradient sequences={processed}/256", flush=True)
    for name, p in model.named_parameters():
        p.requires_grad_(old_flags[name])
    return snapshots, tensor_hash(token_rows.contiguous())


@torch.no_grad()
def evaluate_task_loss(model, tokenizer, examples, pad_id, device, max_length, batch_docs):
    model.eval()
    losses, correct = [], []
    for start in range(0, len(examples), batch_docs):
        batch = examples[start:start + batch_docs]
        encoded = [encode_example(tokenizer, row, max_length) for row in batch]
        scores, batch_losses = score_encoded_batch(
            model, encoded, [r["label"] for r in batch], pad_id, device)
        losses.extend(float(x.item()) for x in batch_losses)
        correct.extend(int(int(s.argmax().item()) == int(row["label"]))
                       for s, row in zip(scores, batch))
    return {"cross_entropy": sum(losses) / len(losses),
            "accuracy": sum(correct) / len(correct), "n": len(losses)}


def grad_hash(grads):
    h = hashlib.sha256()
    for layer in sorted(grads):
        for key in ("q", "k"):
            h.update(f"L{layer}.{key}".encode())
            h.update(grads[layer][key].contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    args = parse_args()
    if args.task_batch_docs <= 0 or 128 % args.task_batch_docs:
        raise ValueError("--task-batch-docs must be a positive divisor of 128")
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("RQ1-E04 requires CUDA BF16")
    device = torch.device("cuda:0")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "manifest.json").exists():
        raise FileExistsError(f"refusing to overwrite existing E04 run: {out_dir}")
    selection_result = json.loads(Path(args.selection_result).read_text())
    if selection_result.get("status") != "complete" or selection_result.get("endpoint_count") != 129:
        raise RuntimeError("E01 selection result is not the frozen complete 129-endpoint artifact")

    from lm_eval.tasks import TaskManager
    task_dict = TaskManager(verbosity="ERROR").load_task_or_group(list(TASKS))
    task_samples, task_meta = {}, {}
    for name in TASKS:
        task_samples[name], selection, meta = nested_task_samples(task_dict[name], args.seed)
        task_meta[name] = meta
        task_meta[name]["selection_rows_sha256"] = hashlib.sha256(
            json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        task_samples[name] = (task_samples[name], selection)

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    q_weights = common.snapshot_qk(model, layers)
    codes = {layer: {key: common.make_affine_code(q_weights[layer][key], 128, 0.75)
                     for key in ("q", "k")} for layer in layers}
    q0_states = {layer: {key: code.T.clone() for key, code in mods.items()}
                 for layer, mods in codes.items()}
    q0_hash = common.state_hash(codes, q0_states)
    if q0_hash != selection_result.get("q0_state_sha256"):
        raise RuntimeError("reconstructed Q0 hash differs from frozen E01")
    common.apply_affine_patch(model, codes, q0_states)

    train_ds = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    train_text = common.joined_text(train_ds)
    train_ids = tokenizer(train_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cpu()
    lm_snapshots, lm_token_hash = lm_gradients(model, train_ids, layers, device)
    lm_hashes = {n: grad_hash(lm_snapshots[n]) for n in SAMPLE_SIZES}

    manifest = {
        "status": "running", "experiment": "RQ1-E04-LM-vs-task-gradient-OPT350M",
        "config": vars(args), "q0_state_sha256": q0_hash,
        "selection_result_sha256": sha256_file(Path(args.selection_result)),
        "model": args.model, "tasks": list(TASKS), "objectives": list(OBJECTIVES),
        "sample_sizes": list(SAMPLE_SIZES), "budgets": list(BUDGETS),
        "methods": [m for m, _ in METHODS], "gradient_hashes_lm": lm_hashes,
        "lm_calibration": {"dataset": "wikitext/wikitext-2-raw-v1:train",
            "sequence_offset": 1024, "sequence_length": 128,
            "nested_token_ids_sha256": lm_token_hash},
        "task_data": task_meta,
        "environment": {"torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": __import__("transformers").__version__,
            "lm_eval": __import__("lm_eval").__version__,
            "gpu": torch.cuda.get_device_name(device)},
        "expected_conditions": len(TASKS) * len(OBJECTIVES) * len(SAMPLE_SIZES),
        "completed_conditions": [], "started_at_unix": time.time(),
        "registered_selection_rule": "minimum task-selection CE over B=0,8,16,32,64,128; ties choose smaller B",
    }
    write_json(out_dir / "manifest.json", manifest)
    random_signatures = {}
    random_state_hashes = {}
    for task_name in TASKS:
        task_obj = task_dict[task_name]
        calib_256, selection_examples = task_samples[task_name]
        for sample_size in SAMPLE_SIZES:
            for objective in OBJECTIVES:
                condition = f"{task_name}/{objective}/n{sample_size}"
                condition_dir = out_dir / task_name / objective / f"n{sample_size}"
                condition_dir.mkdir(parents=True, exist_ok=True)
                start_time = time.time()
                if objective == "lm":
                    grads = lm_snapshots[sample_size]
                else:
                    grads = task_gradients(model, tokenizer, task_obj,
                        calib_256[:sample_size], layers, device,
                        args.max_length, args.task_batch_docs)[sample_size]
                ghash = grad_hash(grads)
                pools = e01.build_group_pools(codes, grads, layers)
                salt = (0 if task_name == "hellaswag" else 1009) * 10 + sample_size
                random_prefix = e01.make_random_prefixes(
                    pools, codes, grads, max(BUDGETS), salt, args.seed)
                candidate_bundle = {}
                candidate_records = []
                # A single Q0 selection score represents B=0 for every method.
                common.apply_affine_patch(model, codes, q0_states)
                baseline_score = evaluate_task_loss(model, tokenizer, selection_examples,
                    tokenizer.pad_token_id, device, args.max_length, args.task_batch_docs)
                for method, mode in METHODS:
                    candidate_records.append({"method": method, "budget_per_layer": 0,
                        "selection_cross_entropy": baseline_score["cross_entropy"],
                        "selection_accuracy": baseline_score["accuracy"], "n_selection": baseline_score["n"],
                        "state_sha256": q0_hash, "changed_coordinates": 0,
                        "additions": 0, "removals": 0})
                    for budget in BUDGETS:
                        if mode == "cpsr":
                            actions = e01.mark_cpsr_pairs(e01.qgp_actions(pools, mode, budget))
                        elif mode in ("addition", "removal", "free"):
                            actions = e01.qgp_actions(pools, mode, budget)
                        else:
                            actions = e01.random_actions(random_prefix, mode, budget)
                        states = e01.build_states(codes, actions)
                        changed = common.changed_coordinates(codes, states)
                        if changed != budget * len(layers):
                            raise RuntimeError(f"wrong patch size {condition}/{method}/b{budget}: {changed}")
                        audit = common.audit_all(codes, states)
                        if audit["total_illegal_states"]:
                            raise RuntimeError(f"illegal state at {condition}/{method}/b{budget}")
                        if mode == "cpsr" and common.cardinality_violations(codes, states):
                            raise RuntimeError(f"CPSR cardinality violation at {condition}/b{budget}")
                        state_hash = common.state_hash(codes, states)
                        if mode in ("random_addition", "random_removal"):
                            sig = action_signature(actions)
                            key = (task_name, sample_size, method, budget)
                            prior = random_signatures.get(key)
                            if prior is not None and prior != sig:
                                raise RuntimeError(f"random patch is not shared across objectives: {key}")
                            random_signatures[key] = sig
                            prior_hash = random_state_hashes.get(key)
                            if prior_hash is not None and prior_hash != state_hash:
                                raise RuntimeError(f"random deployed state changed across objectives: {key}")
                            random_state_hashes[key] = state_hash
                        common.apply_affine_patch(model, codes, states)
                        scores = evaluate_task_loss(model, tokenizer, selection_examples,
                            tokenizer.pad_token_id, device, args.max_length, args.task_batch_docs)
                        common.apply_affine_patch(model, codes, q0_states)
                        candidate_bundle[f"{method}/b{budget}"] = e01.compress_patch(actions, codes)
                        adds = sum(a["old"] == 0 and a["new"] != 0 for a in actions)
                        removes = sum(a["old"] != 0 and a["new"] == 0 for a in actions)
                        candidate_records.append({"method": method, "budget_per_layer": budget,
                            "selection_cross_entropy": scores["cross_entropy"],
                            "selection_accuracy": scores["accuracy"], "n_selection": scores["n"],
                            "state_sha256": state_hash, "changed_coordinates": changed,
                            "additions": adds, "removals": removes,
                            "group_cardinality_changed_groups": common.cardinality_violations(codes, states),
                            "max_codebook_residual": audit["max_codebook_residual"]})
                selected = []
                for method, _ in METHODS:
                    rows = [r for r in candidate_records if r["method"] == method]
                    best = min(rows, key=lambda r: (r["selection_cross_entropy"], r["budget_per_layer"]))
                    selected.append({**best, "method": method,
                                     "endpoint": f"{task_name}_{objective}_n{sample_size}_{method}"})
                torch.save({"q0_state_sha256": q0_hash,
                    "candidate_patches": candidate_bundle,
                    "selected": {r["endpoint"]: candidate_bundle.get(
                        f"{r['method']}/b{r['budget_per_layer']}", {}) for r in selected}},
                    condition_dir / "patches.pt")
                condition_result = {
                    "status": "complete", "condition": condition,
                    "target_task": task_name, "objective": objective,
                    "calibration_size": sample_size, "gradient_sha256": ghash,
                    "lm_gradient_sha256": lm_hashes[sample_size],
                    "task_calibration_indices_sha256": task_meta[task_name]["calibration_row_indices_sha256"],
                    "selection_indices_sha256": task_meta[task_name]["selection_row_indices_sha256"],
                    "q0_state_sha256": q0_hash, "selection_examples": len(selection_examples),
                    "candidate_results": candidate_records, "selected_endpoints": selected,
                    "patches_sha256": sha256_file(condition_dir / "patches.pt"),
                    "elapsed_sec": time.time() - start_time,
                }
                write_json(condition_dir / "result.json", condition_result)
                manifest["completed_conditions"].append(condition)
                write_json(out_dir / "manifest.json", manifest)
                print(json.dumps({"condition": condition, "gradient_sha256": ghash,
                    "selected": [{"method": r["method"], "budget": r["budget_per_layer"],
                                  "selection_ce": r["selection_cross_entropy"]} for r in selected],
                    "elapsed_sec": condition_result["elapsed_sec"]}, ensure_ascii=False), flush=True)
    manifest["status"] = "complete"
    manifest["completed_at_unix"] = time.time()
    write_json(out_dir / "manifest.json", manifest)
    print(json.dumps({"status": "complete", "conditions": len(manifest["completed_conditions"]),
                      "out_dir": str(out_dir)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
