#!/usr/bin/env python3
"""RQ1-E01 pilot: independent additions/removals under frozen affine ternary Q0.

This is a one-backward, layer-balanced OPT-350M mechanism pilot.  It evaluates
all registered changed-coordinate budgets without APG early stopping and keeps
only sparse ternary-state patches.  It does not claim to reproduce official
PT2 initialization or deployment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_q2_equal_budget_opt350m_a100 as common


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="facebook/opt-350m")
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-dir", default="/root/CEGSP/results/remote-runs")
    p.add_argument("--fit-sequence-offsets", default="0,17,33")
    p.add_argument("--fit-sequences", type=int, default=16)
    p.add_argument("--selection-sequences", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--budgets", default="2,4,8,16,32,64,128")
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--threshold-factor", type=float, default=0.75)
    p.add_argument("--seed", type=int, default=20261126)
    return p.parse_args()


def parse_csv_ints(text: str) -> list[int]:
    values = [int(value.strip()) for value in text.split(",") if value.strip()]
    if not values or any(value < 0 for value in values):
        raise ValueError(f"invalid nonnegative integer list: {text}")
    return values


def sha256_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def sha256_qweights(weights) -> str:
    digest = hashlib.sha256()
    for layer in sorted(weights):
        for key in ("q", "k"):
            digest.update(f"L{layer}.{key}".encode())
            digest.update(weights[layer][key].contiguous().numpy().tobytes())
    return digest.hexdigest()


def sequence_batches(
    ids: torch.Tensor,
    sequence_offset: int,
    sequence_count: int,
    batch_size: int,
    seq_len: int,
    label: str,
) -> list[torch.Tensor]:
    if sequence_count % batch_size:
        raise ValueError(f"{label}: sequence_count must divide batch_size")
    start = sequence_offset * (seq_len + 1)
    end = start + sequence_count * (seq_len + 1)
    if end > ids.numel():
        raise RuntimeError(f"{label}: need token range [{start},{end}), available={ids.numel()}")
    rows = ids[start:end].view(sequence_count, seq_len + 1)
    return [batch.contiguous() for batch in rows.view(-1, batch_size, seq_len + 1).unbind(0)]


def load_registered_data(tokenizer, fit_offsets, args, out_dir: Path):
    train_ds = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    val_ds = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    train_text = common.joined_text(train_ds)
    val_text = common.joined_text(val_ds)
    train_ids = tokenizer(train_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cpu()
    val_ids = tokenizer(val_text, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cpu()

    fit_windows = {}
    for offset in fit_offsets:
        fit = sequence_batches(
            train_ids, offset, args.fit_sequences, args.batch_size, args.seq_len,
            f"WikiText-2 train fit offset {offset}",
        )
        fit_tokens = fit[0].contiguous().view(-1)
        fit_windows[str(offset)] = {
            "batches": fit,
            "token_ids_sha256": sha256_tensor(fit_tokens),
            "sequence_interval_in_train": [offset, offset + args.fit_sequences - 1],
            "target_tokens": args.fit_sequences * args.seq_len,
        }

    selection = sequence_batches(
        val_ids, 0, args.selection_sequences, args.batch_size, args.seq_len,
        "WikiText-2 validation selection",
    )
    selection_tokens = torch.cat(selection, dim=0).contiguous().view(-1)
    manifest = {
        "dataset": "wikitext/wikitext-2-raw-v1",
        "fit_split": "train",
        "selection_split": "validation",
        "fit_windows": {
            key: {name: value for name, value in row.items() if name != "batches"}
            for key, row in fit_windows.items()
        },
        "fit_windows_pairwise_disjoint": True,
        "selection_sequence_interval": [0, args.selection_sequences - 1],
        "selection_target_tokens": args.selection_sequences * args.seq_len,
        "selection_token_ids_sha256": sha256_tensor(selection_tokens),
        "train_text_sha256": hashlib.sha256(train_text.encode()).hexdigest(),
        "validation_text_sha256": hashlib.sha256(val_text.encode()).hexdigest(),
        "train_rows": len(train_ds),
        "validation_rows": len(val_ds),
        "tokenizer": tokenizer.name_or_path,
    }
    (out_dir / "data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return fit_windows, selection, manifest


def collect_one_qpoint_gradient(model, batch: torch.Tensor, layers: list[int], device):
    """One ordinary autograd backward; only Q/K weights receive gradients."""
    original_flags = {name: parameter.requires_grad for name, parameter in model.named_parameters()}
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    refs = {}
    for layer in layers:
        refs[layer] = common.target_qk(model, layer)
        for ref in refs[layer].values():
            ref.module.weight.requires_grad_(True)

    model.eval()
    model.zero_grad(set_to_none=True)
    x = batch[:, :-1].to(device)
    y = batch[:, 1:].to(device)
    logits = model(input_ids=x, use_cache=False).logits.float()
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss_value = float(loss.detach().item())
    loss.backward()

    grads = {}
    for layer in layers:
        grads[layer] = {}
        for key, ref in refs[layer].items():
            grad = ref.module.weight.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError(f"missing/nonfinite QGP gradient at layer={layer}, module={key}")
            grads[layer][key] = grad.detach().float().cpu().clone()
    model.zero_grad(set_to_none=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(original_flags[name])
    return grads, loss_value


def build_group_pools(codes, grads, layers):
    """Return per-layer best add/remove candidates for every eligible group."""
    pools = {}
    for layer in layers:
        groups = []
        for key in ("q", "k"):
            code = codes[layer][key]
            rows, blocks, group_size = code.T.shape
            cols = code.original_shape[1]
            grad = torch.zeros_like(code.fp_padded, dtype=torch.float32)
            grad.view(rows, -1)[:, :cols] = grads[layer][key].detach().float().cpu()
            state = code.T
            valid = code.valid
            alpha = code.alpha.expand_as(state)
            side_sign = torch.where(code.fp_padded - code.mu >= 0, 1, -1).to(torch.int8)
            alpha_ok = alpha > 0

            add_scores = (-grad * alpha * side_sign.float()).masked_fill(
                ~(valid & (state == 0) & alpha_ok), -float("inf")
            )
            remove_scores = (grad * alpha * state.float()).masked_fill(
                ~(valid & (state != 0) & alpha_ok), -float("inf")
            )
            add_values, add_indices = add_scores.max(dim=-1)
            remove_values, remove_indices = remove_scores.max(dim=-1)
            add_counts = ((state == 0) & valid & alpha_ok).sum(dim=-1).reshape(-1).tolist()
            remove_counts = ((state != 0) & valid & alpha_ok).sum(dim=-1).reshape(-1).tolist()

            add_values = add_values.reshape(-1).tolist()
            add_indices = add_indices.reshape(-1).tolist()
            remove_values = remove_values.reshape(-1).tolist()
            remove_indices = remove_indices.reshape(-1).tolist()
            signs = side_sign
            old_states = state
            for flat_group, (add_score, add_index, remove_score, remove_index) in enumerate(
                zip(add_values, add_indices, remove_values, remove_indices)
            ):
                row, block = divmod(flat_group, blocks)
                addition = None
                removal = None
                if math.isfinite(add_score):
                    index = int(add_index)
                    addition = {
                        "layer": layer, "key": key, "row": row, "block": block,
                        "index": index, "old": 0, "new": int(signs[row, block, index]),
                        "kind": "addition", "score": float(add_score),
                    }
                if math.isfinite(remove_score):
                    index = int(remove_index)
                    removal = {
                        "layer": layer, "key": key, "row": row, "block": block,
                        "index": index, "old": int(old_states[row, block, index]), "new": 0,
                        "kind": "removal", "score": float(remove_score),
                    }
                if addition is None and removal is None:
                    continue
                group_row = {
                    "layer": layer, "key": key, "row": row, "block": block,
                    "add": addition, "remove": removal,
                    "add_count": int(add_counts[flat_group]),
                    "remove_count": int(remove_counts[flat_group]),
                }
                if addition is not None and removal is not None:
                    group_row["pair_score"] = addition["score"] + removal["score"]
                if addition is not None and removal is not None:
                    best = addition if addition["score"] >= removal["score"] else removal
                else:
                    best = addition if addition is not None else removal
                group_row["free"] = best
                groups.append(group_row)

        def candidate_key(candidate):
            return (-float(candidate["score"]), candidate["key"], candidate["row"], candidate["block"])

        additions = sorted((group for group in groups if group["add"] is not None),
                           key=lambda group: candidate_key(group["add"]))
        removals = sorted((group for group in groups if group["remove"] is not None),
                          key=lambda group: candidate_key(group["remove"]))
        free = sorted(groups, key=lambda group: candidate_key(group["free"]))
        pairs = sorted((group for group in groups if "pair_score" in group),
                       key=lambda group: (-group["pair_score"], group["key"], group["row"], group["block"]))
        pools[layer] = {
            "groups": groups,
            "addition": additions,
            "removal": removals,
            "free": free,
            "pair": pairs,
        }
    return pools


def make_random_prefixes(pools, codes, grads, max_budget: int, fit_offset: int, seed: int):
    prefixes = {"random_addition": {}, "random_removal": {}}
    for layer, pool in pools.items():
        for method, kind, salt in (
            ("random_addition", "add", 101),
            ("random_removal", "remove", 211),
        ):
            rng = random.Random(seed + fit_offset * 1_000_003 + layer * 1009 + salt)
            eligible = []
            for group in pool["groups"]:
                count = group[f"{kind}_count"]
                if count <= 0 or group[kind] is None:
                    continue
                u = max(rng.random(), 1e-15)
                # Exponential race gives weighted sampling without replacement;
                # the weight is the number of legal coordinates in the group.
                eligible.append((-math.log(u) / count, group))
            eligible.sort(key=lambda row: (row[0], row[1]["key"], row[1]["row"], row[1]["block"]))
            if len(eligible) < max_budget:
                raise RuntimeError(f"random {kind} pool too small in layer {layer}: {len(eligible)}")

            chosen_groups = eligible[:max_budget]
            actions = []
            for _, group in chosen_groups:
                code = codes[layer][group["key"]]
                state = code.T[group["row"], group["block"]]
                valid = code.valid[group["row"], group["block"]]
                alpha = code.alpha[group["row"], group["block"], 0]
                if kind == "add":
                    allowed = (state == 0) & valid & (alpha > 0)
                else:
                    allowed = (state != 0) & valid & (alpha > 0)
                choices = torch.nonzero(allowed, as_tuple=False).reshape(-1).tolist()
                index = int(rng.choice(choices))
                col = group["block"] * code.group_size + index
                old = int(state[index])
                if kind == "add":
                    sign = 1 if float(code.fp_padded[group["row"], group["block"], index] -
                                      code.mu[group["row"], group["block"], 0]) >= 0 else -1
                    new = sign
                    score = -float(alpha) * float(grads[layer][group["key"]][group["row"], col]) * sign
                else:
                    new = 0
                    score = float(alpha) * float(grads[layer][group["key"]][group["row"], col]) * old
                actions.append({
                    "layer": layer, "key": group["key"], "row": group["row"],
                    "block": group["block"], "index": index, "old": old, "new": new,
                    "kind": "addition" if kind == "add" else "removal", "score": score,
                })
            prefixes[method][layer] = actions
    return prefixes


def qgp_actions(pools, mode: str, budget: int):
    actions = []
    for layer, pool in pools.items():
        if mode == "cpsr":
            selected = pool["pair"][: budget // 2]
            if len(selected) != budget // 2:
                raise RuntimeError(f"insufficient CPSR pairs for layer {layer}, budget {budget}")
            for group in selected:
                actions.extend((group["remove"], group["add"]))
        elif mode == "addition":
            selected = pool["addition"][:budget]
            if len(selected) != budget:
                raise RuntimeError(f"insufficient addition candidates for layer {layer}, budget {budget}")
            actions.extend(group["add"] for group in selected)
        elif mode == "removal":
            selected = pool["removal"][:budget]
            if len(selected) != budget:
                raise RuntimeError(f"insufficient removal candidates for layer {layer}, budget {budget}")
            actions.extend(group["remove"] for group in selected)
        elif mode == "free":
            selected = pool["free"][:budget]
            if len(selected) != budget:
                raise RuntimeError(f"insufficient free-occupancy candidates for layer {layer}, budget {budget}")
            actions.extend(group["free"] for group in selected)
        else:
            raise ValueError(mode)
    return actions


def random_actions(prefixes, mode: str, budget: int):
    return [action for layer in sorted(prefixes[mode]) for action in prefixes[mode][layer][:budget]]


def build_states(codes, actions):
    states = {layer: {key: code.T.clone() for key, code in modules.items()}
              for layer, modules in codes.items()}
    actions_by_group = {}
    for action in actions:
        group_key = (action["layer"], action["key"], action["row"], action["block"])
        actions_by_group.setdefault(group_key, []).append(action)

    for group_key, group_actions in actions_by_group.items():
        if len(group_actions) > 1:
            legal_pair = (
                len(group_actions) == 2
                and {action["kind"] for action in group_actions} == {"addition", "removal"}
                and all(action.get("allow_pair") is True for action in group_actions)
            )
            if not legal_pair:
                raise RuntimeError(f"more than one independent operation in group {group_key}")

    for action in actions:
        group_key = (action["layer"], action["key"], action["row"], action["block"])
        state = states[action["layer"]][action["key"]]
        current = int(state[action["row"], action["block"], action["index"]])
        if current != int(action["old"]):
            raise RuntimeError(f"stale/colliding edit at {group_key}, index={action['index']}")
        state[action["row"], action["block"], action["index"]] = int(action["new"])
    return states


def mark_cpsr_pairs(actions):
    by_group = {}
    for action in actions:
        key = (action["layer"], action["key"], action["row"], action["block"])
        by_group.setdefault(key, []).append(action)
    for group_actions in by_group.values():
        if len(group_actions) != 2 or {row["kind"] for row in group_actions} != {"addition", "removal"}:
            raise RuntimeError("CPSR must contain exactly one addition and one removal per selected group")
        for action in group_actions:
            action["allow_pair"] = True
    return actions


def compress_patch(actions, codes):
    packed = {}
    for action in actions:
        layer, key = action["layer"], action["key"]
        code = codes[layer][key]
        packed_key = f"{layer}/{key}"
        row = packed.setdefault(packed_key, {"rows": [], "cols": [], "old_state": [],
                                              "new_state": [], "qgp_score": [], "kind": []})
        row["rows"].append(action["row"])
        row["cols"].append(action["block"] * code.group_size + action["index"])
        row["old_state"].append(action["old"])
        row["new_state"].append(action["new"])
        row["qgp_score"].append(action["score"])
        row["kind"].append(1 if action["kind"] == "addition" else -1)
    for row in packed.values():
        row["rows"] = torch.tensor(row["rows"], dtype=torch.int32)
        row["cols"] = torch.tensor(row["cols"], dtype=torch.int32)
        row["old_state"] = torch.tensor(row["old_state"], dtype=torch.int8)
        row["new_state"] = torch.tensor(row["new_state"], dtype=torch.int8)
        row["qgp_score"] = torch.tensor(row["qgp_score"], dtype=torch.float32)
        row["kind"] = torch.tensor(row["kind"], dtype=torch.int8)
    return packed


def summarize_endpoint(model, device, codes, q0_states, q0_deployed, actions, states,
                       method, budget, baseline_nll, selection, runtime):
    changed = common.changed_coordinates(codes, states)
    expected = 0 if method == "baseline" else budget * len(codes)
    if changed != expected:
        raise RuntimeError(f"changed-coordinate count {changed} != expected {expected} ({method}, {budget})")
    audit = common.audit_all(codes, states)
    violations = common.cardinality_violations(codes, states)
    if audit["total_illegal_states"] != 0 or not math.isfinite(audit["max_codebook_residual"]):
        raise RuntimeError(f"illegal/nonfinite ternary state for {method}, budget={budget}")
    if method == "cpsr" and violations != 0:
        raise RuntimeError(f"CPSR violated group capacity: {violations}")

    for layer, modules in codes.items():
        for key, code in modules.items():
            if not torch.equal(code.T, q0_states[layer][key]):
                raise RuntimeError("frozen Q0 side labels were modified")

    added = sum(action["old"] == 0 and action["new"] != 0 for action in actions)
    removed = sum(action["old"] != 0 and action["new"] == 0 for action in actions)
    if method != "baseline" and added + removed != changed:
        raise RuntimeError("addition/removal accounting does not equal state-coordinate count")
    if method == "cpsr" and (added != removed or added * 2 != changed):
        raise RuntimeError("CPSR additions and removals must be exactly paired")

    deployed_norm_sq = 0.0
    deployed_changed = 0
    module_dtype = next(model.parameters()).dtype
    for action in actions:
        layer, key = action["layer"], action["key"]
        code = codes[layer][key]
        col = action["block"] * code.group_size + action["index"]
        mu = code.mu[action["row"], action["block"], 0]
        alpha = code.alpha[action["row"], action["block"], 0]
        old_deployed = (mu + alpha * float(action["old"])).to(module_dtype).float()
        new_deployed = (mu + alpha * float(action["new"])).to(module_dtype).float()
        # Compare against the actual Q0 storage value in case a codebook value
        # lies exactly on a BF16 rounding boundary.
        old_actual = q0_deployed[layer][key][action["row"], col]
        delta = float(new_deployed.item() - old_actual.item())
        deployed_norm_sq += delta * delta
        deployed_changed += int(delta != 0.0)

    qgp_scores = [float(action["score"]) for action in actions]
    if actions:
        negative_count = sum(score < 0 for score in qgp_scores)
        negative_fraction = negative_count / len(qgp_scores)
        score_sum = sum(qgp_scores)
    else:
        negative_count = 0
        negative_fraction = 0.0
        score_sum = 0.0

    common.apply_affine_patch(model, codes, states)
    selection_nll = common.evaluate_nll(model, selection, device)
    if not math.isfinite(selection_nll):
        raise RuntimeError(f"nonfinite selection NLL for {method}, budget={budget}")
    return {
        "method": method,
        "changed_coordinates_per_layer": 0 if method == "baseline" else budget,
        "changed_coordinates": changed,
        "additions": added,
        "removals": removed,
        "delta_side_state_count": added - removed,
        "group_cardinality_changed_groups": violations,
        "groupwise_capacity_preserved": violations == 0,
        "codebook_illegal_states": audit["total_illegal_states"],
        "max_codebook_residual": audit["max_codebook_residual"],
        "qgp_score_sum": score_sum,
        "negative_qgp_coordinate_fraction": negative_fraction,
        "negative_qgp_coordinate_count": negative_count,
        "deployed_perturbation_norm_sq": deployed_norm_sq,
        "deployed_weight_changed_coordinates": deployed_changed,
        "selection_nll": selection_nll,
        "delta_selection_nll_vs_q0": selection_nll - baseline_nll,
        "state_sha256": common.state_hash(codes, states),
        "runtime_seconds": runtime,
    }


def atomic_json(path: Path, payload):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    temp.replace(path)


def main() -> None:
    args = parse_args()
    fit_offsets = parse_csv_ints(args.fit_sequence_offsets)
    budgets = parse_csv_ints(args.budgets)
    if len(set(fit_offsets)) != len(fit_offsets) or len(set(budgets)) != len(budgets):
        raise ValueError("fit offsets and budgets must be unique")
    if budgets != sorted(budgets) or any(value <= 0 or value % 2 for value in budgets):
        raise ValueError("budgets must be positive, even, and increasing")
    if args.group_size != 128:
        raise ValueError("the preregistered pilot fixes group size at 128")
    if args.fit_sequences % args.batch_size or args.selection_sequences % args.batch_size:
        raise ValueError("fit/selection sequence counts must divide batch_size")
    started = time.time()
    set_seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is required by the preregistered configuration")
    device = torch.device("cuda:0")

    out_dir = Path(args.out_dir) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True, local_files_only=True)
    fit_windows, selection, data_manifest = load_registered_data(tokenizer, fit_offsets, args, out_dir)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, local_files_only=True
    ).to(device).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    q_weights = common.snapshot_qk(model, layers)
    codes = {
        layer: {key: common.make_affine_code(q_weights[layer][key], args.group_size, args.threshold_factor)
                for key in ("q", "k")}
        for layer in layers
    }
    q0_states = {layer: {key: code.T.clone() for key, code in modules.items()}
                 for layer, modules in codes.items()}
    q0_hash = common.state_hash(codes, q0_states)
    common.apply_affine_patch(model, codes, q0_states)
    q0_deployed = common.snapshot_qk(model, layers)

    result = {
        "status": "running",
        "experiment": "RQ1-E01-independent-side-state-manipulation",
        "scope": "OPT-350M ordinary-affine Q/K pilot; not official PT2 initialization",
        "config": vars(args),
        "data": data_manifest,
        "q0_state_sha256": q0_hash,
        "q0_deployed_weight_sha256": sha256_qweights(q0_deployed),
        "model_config": model.config.to_dict(),
        "environment": {
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": __import__("transformers").__version__,
            "gpu": torch.cuda.get_device_name(device),
            "gpu_total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
        },
        "layer_count": len(layers),
        "scope_modules": ["q_proj", "k_proj"],
        "backward_count_per_fit_window": 1,
        "data_roles": {"fit": "WikiText-2 train", "selection": "WikiText-2 validation"},
        "runs": [],
    }
    partial_path = out_dir / "partial_results.json"
    final_path = out_dir / "result.json"
    patch_bundle = {"q0_state_sha256": q0_hash, "fit_windows": {}}

    for fit_offset in fit_offsets:
        fit = fit_windows[str(fit_offset)]["batches"]
        common.apply_affine_patch(model, codes, q0_states)
        baseline_nll = common.evaluate_nll(model, selection, device)
        grads, fit_loss = collect_one_qpoint_gradient(model, fit[0], layers, device)
        gradient_hasher = hashlib.sha256()
        for layer in layers:
            for key in ("q", "k"):
                gradient_hasher.update(grads[layer][key].contiguous().numpy().tobytes())
        pools = build_group_pools(codes, grads, layers)
        random_prefix = make_random_prefixes(pools, codes, grads, max(budgets), fit_offset, args.seed)

        run_record = {
            "fit_sequence_offset": fit_offset,
            "fit_token_ids_sha256": fit_windows[str(fit_offset)]["token_ids_sha256"],
            "fit_nll_at_q0": fit_loss,
            "gradient_sha256": gradient_hasher.hexdigest(),
            "q0_selection_nll": baseline_nll,
            "endpoints": [],
        }
        run_patches = {}
        baseline_record = {
            "method": "baseline", "changed_coordinates_per_layer": 0,
            "changed_coordinates": 0, "additions": 0, "removals": 0,
            "delta_side_state_count": 0, "group_cardinality_changed_groups": 0,
            "groupwise_capacity_preserved": True, "codebook_illegal_states": 0,
            "max_codebook_residual": 0.0, "qgp_score_sum": 0.0,
            "negative_qgp_coordinate_fraction": 0.0, "negative_qgp_coordinate_count": 0,
            "deployed_perturbation_norm_sq": 0.0, "deployed_weight_changed_coordinates": 0,
            "selection_nll": baseline_nll, "delta_selection_nll_vs_q0": 0.0,
            "state_sha256": q0_hash, "runtime_seconds": 0.0,
        }
        run_record["endpoints"].append(baseline_record)

        for budget in budgets:
            for method, mode in (
                ("ternrefine_cpsr", "cpsr"),
                ("qgp_addition_only", "addition"),
                ("qgp_removal_only", "removal"),
                ("qgp_free_occupancy", "free"),
            ):
                actions = qgp_actions(pools, mode, budget)
                if mode == "cpsr":
                    actions = mark_cpsr_pairs(actions)
                states = build_states(codes, actions)
                endpoint_start = time.perf_counter()
                record = summarize_endpoint(
                    model, device, codes, q0_states, q0_deployed, actions, states,
                    method, budget, baseline_nll, selection, time.perf_counter() - endpoint_start,
                )
                # Runtime includes patch application/evaluation; update after the timed call.
                record["runtime_seconds"] = time.perf_counter() - endpoint_start
                run_record["endpoints"].append(record)
                run_patches[f"{method}/b{budget}"] = compress_patch(actions, codes)

            for method in ("random_addition", "random_removal"):
                actions = random_actions(random_prefix, method, budget)
                states = build_states(codes, actions)
                endpoint_start = time.perf_counter()
                record = summarize_endpoint(
                    model, device, codes, q0_states, q0_deployed, actions, states,
                    method, budget, baseline_nll, selection, time.perf_counter() - endpoint_start,
                )
                record["runtime_seconds"] = time.perf_counter() - endpoint_start
                run_record["endpoints"].append(record)
                run_patches[f"{method}/b{budget}"] = compress_patch(actions, codes)

            result["runs"] = [*result["runs"]]
            if not result["runs"] or result["runs"][-1]["fit_sequence_offset"] != fit_offset:
                result["runs"].append(run_record)
            atomic_json(partial_path, result)

        patch_bundle["fit_windows"][str(fit_offset)] = run_patches
        torch.save(patch_bundle, out_dir / "sparse_patches.partial.pt")
        del grads, pools, random_prefix
        torch.cuda.empty_cache()

    result["status"] = "complete"
    result["elapsed_seconds"] = time.time() - started
    result["endpoint_count"] = sum(len(run["endpoints"]) for run in result["runs"])
    result["first_pass_evaluated_metric"] = "selection_nll_only"
    result["heldout_wikitext_c4_or_downstream_evaluated"] = False
    torch.save(patch_bundle, out_dir / "sparse_patches.pt")
    atomic_json(final_path, result)
    print(json.dumps({
        "status": result["status"], "run_id": args.run_id,
        "out": str(final_path), "endpoint_count": result["endpoint_count"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
