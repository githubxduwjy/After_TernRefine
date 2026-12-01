#!/usr/bin/env python3
"""E17-D cross-module gradient validity audit on frozen E17-A states."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

import cegsp_rq1_e17a as e17
import cegsp_rq1_e16_objective as e16
import cegsp_rq1_e16_stage1 as stage1
import cegsp_rq1_e14_gradient_audit as core

PROJ = e17.PROJECTIONS
DEVICE = e17.DEVICE
PRECISION_STATES = ("q0", "qk_r128", "vo_r128", "mlp_r128", "full_r128")
FIT_STEP_FRACTION = 0.10


def atomic(path: Path, payload):
    e16.atomic_json(path, payload)


def tensor_stats(value):
    if not torch.is_tensor(value) or not value.is_floating_point():
        return {"dtype": str(getattr(value, "dtype", None))}
    finite = torch.isfinite(value)
    return {
        "dtype": str(value.dtype), "shape": list(value.shape),
        "finite": int(finite.sum()), "nonfinite": int((~finite).sum()),
        "nan": int(torch.isnan(value).sum()), "inf": int(torch.isinf(value).sum()),
        "max_abs_finite": float(value[finite].abs().max()) if bool(finite.any()) else None,
    }


def first_tensor(output):
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and output:
        return first_tensor(output[0])
    return None


def probe_forward(model, ids, *, local_fp32_down=False):
    events, handles = [], []
    target = "model.layers.30.mlp.down_proj"
    down = {}

    def observe(name, module):
        def hook(_module, inputs, output):
            value = first_tensor(output)
            if value is not None and value.is_floating_point() and not events:
                if not bool(torch.isfinite(value).all()):
                    events.append({"module": name, **tensor_stats(value)})
            if name == target:
                x = inputs[0]
                down["input"] = tensor_stats(x)
                down["output"] = tensor_stats(value)
                if local_fp32_down:
                    allow = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = False
                    try:
                        z = F.linear(x.float(), module.weight.float(),
                                     module.bias.float() if module.bias is not None else None)
                        cast = z.to(torch.float16)
                        down["fp32_local_same_fp16_input_weight"] = tensor_stats(z)
                        down["fp32_values_above_fp16_max"] = int((z.abs() > 65504.0).sum())
                        down["fp16_cast_inf_from_fp32_local"] = int(torch.isinf(cast).sum())
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = allow
        return hook

    for name, module in model.named_modules():
        if (name.startswith("model.layers.")
                and (name.count(".") == 2 or name.endswith("_proj"))):
            handles.append(module.register_forward_hook(observe(name, module)))
    try:
        with torch.inference_mode():
            logits = model(input_ids=ids[:, :-1], use_cache=False).logits
            logits_stats = tensor_stats(logits)
            if logits_stats["nonfinite"]:
                loss = None
            else:
                loss = float(F.cross_entropy(logits.float().flatten(0, 1), ids[:, 1:].flatten()))
    finally:
        for handle in handles:
            handle.remove()
    return {"loss": loss, "first_nonfinite_observed": events[0] if events else None,
            "logits": logits_stats, "down_proj": down or None}


def eval_loss(model, ids):
    ids = ids.to(DEVICE)
    with torch.inference_mode():
        logits = model(input_ids=ids[:, :-1], use_cache=False).logits
        if not bool(torch.isfinite(logits).all()):
            return None
        return float(F.cross_entropy(logits.float().flatten(0, 1), ids[:, 1:].flatten()))


def eval_fit_loss(model, sequences, pad_token_id):
    ids, mask, lengths = e16.pad_batch(sequences, pad_token_id, DEVICE)
    with torch.inference_mode():
        logits = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
        targets = ids[:, 1:]
        valid = mask[:, 1:].bool()
        token_losses = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction="none")
        token_losses = token_losses.view_as(targets)
        selected = token_losses[valid]
        if not bool(torch.isfinite(selected).all()):
            return None
        return float(selected.mean())


def native_delta_scalar(module, row, encoded_col):
    block, offset = divmod(int(encoded_col), e17.GROUP)
    code = int(module.t[int(row), block, offset])
    mu = module.mu[int(row), block, 0]
    alpha = module.alpha[int(row), block, 0]
    before = (mu + alpha * torch.tensor(code, dtype=torch.float32)).to(module.weight.dtype).float()
    after = mu.to(module.weight.dtype).float()
    return code, float(after - before)


def precision_path(model, book, dtype):
    if dtype == torch.float16:
        return {"dtype": "torch.float16", "weight_cast": "none"}
    changed, total, max_diff = 0, 0, 0.0
    old_weight_to_module = {id(module.weight): module for module in book.modules.values()}
    for module in book.modules.values():
        original = module.weight.detach()
        roundtrip = original.to(dtype).to(torch.float16)
        delta = (original != roundtrip)
        changed += int(delta.sum())
        total += original.numel()
        max_diff = max(max_diff, float((original.float() - roundtrip.float()).abs().max()))
    model.to(dtype=dtype)
    layers = e16.orig.p1.get_decoder_layers(model)
    for (layer, proj), item in book.modules.items():
        item.weight = e16.orig.p1.module_by_name(layers[layer], PROJ[proj]).weight
    no_op_after_cast = {}
    for tag, sparse in list(book.sparse.items()):
        converted = [(old_weight_to_module[id(w)].weight, i, j, v0.to(dtype), v1.to(dtype))
                     for w, i, j, v0, v1 in sparse]
        no_op_after_cast[tag] = sum(int(torch.equal(v0, v1)) for _, _, _, v0, v1 in converted)
        book.sparse[tag] = converted
    return {
        "dtype": str(dtype), "weight_cast": "FP16 decoded checkpoint values cast to target dtype",
        "q0_weight_values_changed_after_cast_back_to_fp16": changed,
        "q0_weight_value_count": total,
        "fraction_changed": changed / total if total else 0.0,
        "max_abs_weight_roundtrip_difference": max_diff,
        "no_op_patch_coordinates_by_state_hash_after_cast": no_op_after_cast,
    }


def build_roles(book, endpoints, historical):
    roles = {"q0": book.q0}
    for name in ("qk_r128", "vo_r128", "mlp_r128", "full_r128"):
        row = endpoints[name]
        tag = book.register(row["actions"], require_removal=True)
        if tag != row["tag"] or row["changed"] != len(row["actions"]):
            raise RuntimeError(f"frozen E17-A endpoint identity mismatch: {name}")
        roles[name] = tag
    for name in ("free128", "removal_sdc"):
        row = historical[name]
        tag = book.register(row["actions"], require_removal=name != "free128")
        if tag != row["tag"]:
            raise RuntimeError(f"frozen E16-B reference identity mismatch: {name}")
        roles[name] = tag
    return roles


def audit_actions(book, endpoint_rows):
    checks, projection_permutation = 0, {}
    seen = set()
    for arm, row in endpoint_rows.items():
        for action in row["actions"]:
            layer, proj, r, c, old, new, score = action
            key = (int(layer), proj)
            module = book.modules[key]
            block, offset = divmod(int(c), e17.GROUP)
            actual_col = int(module.perm[int(c)])
            coord = (int(layer), proj, int(r), int(actual_col))
            if coord in seen:
                continue
            seen.add(coord)
            code, delta = native_delta_scalar(module, r, c)
            mu = module.mu[int(r), block, 0]
            alpha = module.alpha[int(r), block, 0]
            before = (mu + alpha * torch.tensor(code, dtype=torch.float32)).to(module.weight.dtype)
            if (code != int(old) or int(new) != 0 or not bool(alpha > 0)
                    or not math.isfinite(float(score)) or not delta
                    or not torch.equal(module.weight[int(r), actual_col].detach().cpu(), before.detach().cpu())):
                raise RuntimeError(f"gradient/codeword/SSR/deployed-delta audit failed: {arm}/{coord}")
            if int(module.perm[torch.argsort(module.perm)[int(actual_col)]]) != actual_col:
                raise RuntimeError(f"SSR inverse mapping audit failed: {coord}")
            checks += 1
            projection_permutation[proj] = projection_permutation.get(proj, 0) + int(actual_col != int(c))
    return {"unique_coordinates_checked": checks,
            "nonidentity_ssr_coordinates_checked_by_projection": projection_permutation,
            "score_formula_source": "cegsp_rq1_e17a.rank_module: grad.index_select(1, perm), then native_transition delta, then /(-128)",
            "scope_limit": "The full gradient tensor was not saved by E17-A; this audit verifies saved action-to-codeword/SSR/deployed-delta consistency and later compares frozen scores with finite differences."}


def candidate_sample(endpoint_rows):
    by_proj_layer = {}
    duplicates = 0
    for row in endpoint_rows.values():
        for action in row["actions"]:
            layer, proj, r, c, old, new, score = action
            key = (int(layer), proj, int(r), int(c))
            slot = (proj, int(layer))
            if slot not in by_proj_layer:
                by_proj_layer[slot] = {}
            if key in by_proj_layer[slot]:
                duplicates += 1
                if abs(by_proj_layer[slot][key][6] - float(score)) > 1e-6:
                    raise RuntimeError(f"frozen score mismatch for duplicated coordinate {key}")
            else:
                by_proj_layer[slot][key] = [int(layer), proj, int(r), int(c), int(old), int(new), float(score)]
    selected, available = {}, {}
    for proj in PROJ:
        per_layer = []
        for (p, layer), choices in by_proj_layer.items():
            if p != proj:
                continue
            best = sorted(choices.values(), key=lambda a: (-a[6], a[0], a[2], a[3]))[0]
            per_layer.append(best)
        per_layer.sort(key=lambda a: (-a[6], a[0], a[2], a[3]))
        available[proj] = len(per_layer)
        selected[proj] = per_layer[:8]
    return selected, {"candidate_unique_layers_by_projection": available,
                      "deduplicated_repeated_arm_occurrences": duplicates,
                      "sampling": "highest frozen pilot1 score per layer across QK/VO/MLP/Full endpoint actions, then top 8 distinct layers per projection"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "pilot", "source", "e17a", "out", "plan"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    e16.set_seed(20261130)
    started = time.perf_counter()

    audit, frozen, historical, provenance = e17.read_inputs(args.root, args.pilot, args.source)
    endpoints_path = args.e17a / "pilot1_endpoints.json"
    endpoint_obj = e16.read_json(endpoints_path)
    endpoint_rows = endpoint_obj["endpoints"]
    plan_sha = e16.SHA(args.plan)
    dependency_paths = {
        "e17a_runner": Path(e17.__file__),
        "e16_objective": Path(e16.__file__),
        "e16_stage1": Path(stage1.__file__),
        "e14_gradient_audit": Path(core.__file__),
        "e10_sdc": Path(core.e10.__file__),
        "e09_projection": Path(core.e09.__file__),
        "llama_replication": Path(core.orig.__file__),
    }
    hashes = {
        "plan": plan_sha, "runner": e16.SHA(Path(__file__)),
        "e17a_endpoints": e16.SHA(endpoints_path),
        "e17a_diagnostics": e16.SHA(args.e17a / "language_nll_diagnostics.json"),
        "e17a_frozen_manifest": e16.SHA(args.e17a / "e17a_frozen_endpoints.json"),
        "e16a_selector_scores": provenance["e16a_selector_sha256"],
        "e16a_stage1_cache": e16.SHA(args.source / "stage1/stage1_task_scores.jsonl.gz"),
        **{name: e16.SHA(path) for name, path in dependency_paths.items()},
    }
    expected_prov = {"q0": provenance["q0"], "source_provenance": provenance, "inputs": hashes,
                     "protocol": "E17D-cross-module-gradient-validity-v1"}
    prov_path = args.out / "e17d_provenance.json"
    previous_prov = e16.read_json(prov_path)
    if previous_prov is not None:
        stable_old = {k: v for k, v in previous_prov.items() if k != "runner_revision_history"}
        stable_new = {k: v for k, v in expected_prov.items() if k != "runner_revision_history"}
        stable_old["inputs"] = {k: v for k, v in previous_prov["inputs"].items() if k != "runner"}
        stable_new["inputs"] = {k: v for k, v in expected_prov["inputs"].items() if k != "runner"}
        if stable_old != stable_new:
            raise RuntimeError("E17-D resume inputs/protocol changed")
        history = list(previous_prov.get("runner_revision_history", []))
        if previous_prov["inputs"]["runner"] != expected_prov["inputs"]["runner"]:
            backup = args.out / f"e17d_provenance_revision_{len(history)+1}.json"
            if not backup.exists():
                atomic(backup, previous_prov)
            history.append(previous_prov["inputs"]["runner"])
        if history:
            expected_prov["runner_revision_history"] = history
    else:
        history = []
    atomic(prov_path, expected_prov)

    model, tokenizer, book = e17.load_model_and_book(audit, provenance["q0"])
    roles = build_roles(book, endpoint_rows, historical["pilot1"])
    mapping = audit_actions(book, endpoint_rows)
    mapping["state_hashes"] = roles
    mapping["frozen_candidate_count_by_arm"] = {k: len(v["actions"]) for k, v in endpoint_rows.items()}
    atomic(args.out / "mapping_audit.json", mapping)

    sequences, held = e17.load_windows(audit, frozen)
    # Fixed, shared sequence IDs: W2 index 0 is a finite control in the old MLP ledger,
    # W2 index 1 is its first failing witness, and C4 index 0 is a failing witness.
    probes = {"w2": [0, 1], "c4": [0]}
    precision_file = args.out / "precision_comparison.json"
    precision_doc = e16.read_json(precision_file, {"rows": {}, "conversions": {}, "metadata": {
        "probes": probes, "states": PRECISION_STATES,
        "existing_diagnostic_sha256": hashes["e17a_diagnostics"]}})
    if precision_doc["metadata"].get("existing_diagnostic_sha256") != hashes["e17a_diagnostics"]:
        raise RuntimeError("existing E17-A diagnostic input changed")

    def evaluate_precision(name, dtype):
        nonlocal model, book, roles
        del model, book
        torch.cuda.empty_cache()
        model, tokenizer, book = e17.load_model_and_book(audit, provenance["q0"])
        roles = build_roles(book, endpoint_rows, historical["pilot1"])
        conversion = precision_path(model, book, dtype)
        precision_doc.setdefault("conversions", {})[name] = conversion
        atomic(precision_file, precision_doc)
        print(f"E17D precision={name} conversion={conversion}", flush=True)
        for state in PRECISION_STATES:
            tag = roles[state]
            for corpus, indices in probes.items():
                for index in indices:
                    key = f"{name}/{state}/{corpus}/{index}"
                    if key in precision_doc["rows"]:
                        continue
                    ids = held[corpus][index].to(DEVICE)
                    with book.applied(tag, verify=True):
                        result = probe_forward(model, ids,
                                                local_fp32_down=(dtype == torch.float16))
                    precision_doc["rows"][key] = {
                        "state": state, "state_hash": tag, "precision": name,
                        "precision_conversion": conversion,
                        "corpus": corpus, "sequence_index": index,
                        "sequence_sha256": e16.orig.fingerprint(ids.cpu()),
                        "result": result,
                    }
                    atomic(precision_file, precision_doc)
                    print(f"E17D precision {name} {state} {corpus}[{index}] "
                          f"finite={result['logits']['nonfinite']==0} "
                          f"first={None if result['first_nonfinite_observed'] is None else result['first_nonfinite_observed']['module']}",
                          flush=True)

    evaluate_precision("fp16", torch.float16)
    evaluate_precision("bf16", torch.bfloat16)

    # Numerical subset/complement localization uses only native FP16 and frozen MLP actions.
    subset_file = args.out / "subset_complement.json"
    subset_doc = e16.read_json(subset_file, {"rows": {}, "metadata": {
        "sizes": [1, 2, 4, 8, 16, 32, 64, 128],
        "ordering": "descending frozen pilot1 QGP score; stable coordinate tie-break",
        "inputs": {"w2": 1, "c4": 0}}})
    del model, book
    torch.cuda.empty_cache()
    model, tokenizer, book = e17.load_model_and_book(audit, provenance["q0"])
    roles = build_roles(book, endpoint_rows, historical["pilot1"])
    mlp_actions = sorted(endpoint_rows["mlp_r128"]["actions"],
                         key=lambda a: (-float(a[6]), int(a[0]), str(a[1]), int(a[2]), int(a[3])))
    size_values = subset_doc["metadata"]["sizes"]
    subset_specs = []
    for k in size_values:
        prefix = mlp_actions[:k]
        complement = mlp_actions[k:]
        subset_specs.append((f"prefix_{k}", prefix))
        subset_specs.append((f"complement_of_prefix_{k}", complement))
    subset_tag_cache = {}
    for label, actions in subset_specs:
        tag = book.register(actions, require_removal=True)
        subset_tag_cache.setdefault(tag, []).append(label)
        if tag not in subset_doc["rows"]:
            subset_doc["rows"][tag] = {"state_hash": tag, "changed": len(actions), "labels": [], "sequences": {}}
        row = subset_doc["rows"][tag]
        for corpus, index in (("w2", 1), ("c4", 0)):
            sequence_key = f"{corpus}/{index}"
            if sequence_key not in row["sequences"]:
                reuse_state = ("q0" if tag == roles["q0"] else
                               "mlp_r128" if tag == roles["mlp_r128"] else None)
                if reuse_state is not None:
                    source_key = f"fp16/{reuse_state}/{corpus}/{index}"
                    result = dict(precision_doc["rows"][source_key]["result"])
                    result["reused_from"] = "precision_comparison.json"
                else:
                    ids = held[corpus][index].to(DEVICE)
                    with book.applied(tag, verify=True):
                        result = probe_forward(model, ids)
                row["sequences"][sequence_key] = result
                atomic(subset_file, subset_doc)
        print(f"E17D subset {label} n={len(actions)} "
              f"w2finite={row['sequences']['w2/1']['logits']['nonfinite']==0} "
              f"c4finite={row['sequences']['c4/0']['logits']['nonfinite']==0}", flush=True)
        subset_doc["rows"][tag]["labels"] = sorted(set(subset_doc["rows"][tag].get("labels", []) + [label]))
        atomic(subset_file, subset_doc)

    # Single-edit gradient probes: frozen scores only, no backward pass.
    sample_file = args.out / "single_edit_audit.json"
    sample_doc = e16.read_json(sample_file, {"rows": {}, "metadata": {
        "fit_window": "pilot1", "heldout_sequences": {"w2": 0, "c4": 0},
        "fit_step_fraction": FIT_STEP_FRACTION, "candidate_sampling": None}})
    del model, book
    torch.cuda.empty_cache()
    model, tokenizer, book = e17.load_model_and_book(audit, provenance["q0"])
    roles = build_roles(book, endpoint_rows, historical["pilot1"])
    samples, sample_meta = candidate_sample(endpoint_rows)
    sample_doc["metadata"]["candidate_sampling"] = sample_meta
    fit_sequences = sequences["pilot1"]
    w2_ref, c4_ref = held["w2"][0].to(DEVICE), held["c4"][0].to(DEVICE)
    fit_base = eval_fit_loss(model, fit_sequences, tokenizer.pad_token_id)
    w2_base = eval_loss(model, w2_ref)
    c4_base = eval_loss(model, c4_ref)
    sample_doc["metadata"].update({"baseline_fit_nll": fit_base,
                                   "baseline_w2_sequence0_nll": w2_base,
                                   "baseline_c4_sequence0_nll": c4_base,
                                   "samples_planned": {k: len(v) for k, v in samples.items()}})
    atomic(sample_file, sample_doc)
    p1 = e16.orig.p1
    for proj in PROJ:
        for ordinal, action in enumerate(samples[proj], 1):
            layer, _, row_idx, encoded_col, old, new, score = action
            coord_key = f"{proj}/{layer}/{row_idx}/{encoded_col}"
            if coord_key in sample_doc["rows"]:
                continue
            tag = book.register([action], require_removal=True)
            module = book.modules[(int(layer), proj)]
            block, offset = divmod(int(encoded_col), e17.GROUP)
            physical_col = int(module.perm[int(encoded_col)])
            before = (module.mu[int(row_idx), block, 0]
                      + module.alpha[int(row_idx), block, 0] * torch.tensor(int(old), dtype=torch.float32)).to(module.weight.dtype)
            after = module.mu[int(row_idx), block, 0].to(module.weight.dtype)
            actual_delta = float(after.float() - before.float())
            if (not torch.equal(module.weight[int(row_idx), physical_col].detach().cpu(), before.detach().cpu())
                    or native_delta_scalar(module, row_idx, encoded_col)[1] != actual_delta):
                raise RuntimeError(f"single-edit deployed delta mismatch {coord_key}")
            with book.applied(tag, verify=True):
                fit_edit = eval_fit_loss(model, fit_sequences, tokenizer.pad_token_id)
                w2_edit = eval_loss(model, w2_ref)
                c4_edit = eval_loss(model, c4_ref)

            failure_probes = {}
            if fit_edit is None or w2_edit is None or c4_edit is None:
                with book.applied(tag, verify=True):
                    if fit_edit is None:
                        failure_probes["fit"] = [
                            probe_forward(model, torch.tensor(seq, dtype=torch.long, device=DEVICE).unsqueeze(0))
                            for seq in fit_sequences
                        ]
                    if w2_edit is None:
                        failure_probes["w2_sequence0"] = probe_forward(model, w2_ref)
                    if c4_edit is None:
                        failure_probes["c4_sequence0"] = probe_forward(model, c4_ref)

            epsilon = FIT_STEP_FRACTION * actual_delta
            target = p1.module_by_name(p1.get_decoder_layers(model)[int(layer)], PROJ[proj])
            def small_step_hook(_module, inputs, output):
                x = inputs[0]
                # Re-evaluate this linear operation in FP32 from its exact FP16
                # inputs/weights, add epsilon*x[col] to the chosen output row,
                # then return to the native FP16 activation dtype.
                allow = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    y = F.linear(x.float(), _module.weight.float(),
                                 _module.bias.float() if _module.bias is not None else None)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = allow
                y[..., int(row_idx)] += epsilon * x[..., physical_col].float()
                return y.to(output.dtype)

            handle = target.register_forward_hook(small_step_hook)
            try:
                fit_step = eval_fit_loss(model, fit_sequences, tokenizer.pad_token_id)
            finally:
                handle.remove()
            # Use an epsilon-zero replay through the same local FP32 linear path
            # to factor out its baseline rounding from the finite difference.
            def zero_step_hook(_module, inputs, output):
                x = inputs[0]
                allow = torch.backends.cuda.matmul.allow_tf32
                torch.backends.cuda.matmul.allow_tf32 = False
                try:
                    y = F.linear(x.float(), _module.weight.float(),
                                 _module.bias.float() if _module.bias is not None else None)
                finally:
                    torch.backends.cuda.matmul.allow_tf32 = allow
                return y.to(output.dtype)
            handle = target.register_forward_hook(zero_step_hook)
            try:
                fit_step_base = eval_fit_loss(model, fit_sequences, tokenizer.pad_token_id)
            finally:
                handle.remove()
            empirical_slope = ((fit_step - fit_step_base) / epsilon
                               if fit_step is not None and fit_step_base is not None and epsilon else None)
            inferred_gradient = -float(score) / actual_delta if actual_delta else None
            sample_doc["rows"][coord_key] = {
                "projection": proj, "layer": int(layer), "row": int(row_idx),
                "encoded_col": int(encoded_col), "physical_weight_col_after_ssr": physical_col,
                "old_code": int(old), "new_code": int(new),
                "weight_before_fp16": float(before), "weight_after_fp16": float(after),
                "actual_deployed_delta": actual_delta,
                "frozen_first_order_gain_per_token": float(score),
                "gradient_per_token_inferred_from_saved_score": inferred_gradient,
                "single_edit_state_hash": tag,
                "nonfinite_failure_probes": failure_probes,
                "fit_nll_baseline_native": fit_base, "fit_nll_single_edit": fit_edit,
                "fit_actual_gain_per_token": fit_base - fit_edit if fit_base is not None and fit_edit is not None else None,
                "fit_first_order_realization_ratio": ((fit_base - fit_edit) / float(score)
                    if fit_base is not None and fit_edit is not None and float(score) else None),
                "w2_sequence0_nll_baseline": w2_base, "w2_sequence0_nll_single_edit": w2_edit,
                "w2_sequence0_gain": w2_base - w2_edit if w2_base is not None and w2_edit is not None else None,
                "c4_sequence0_nll_baseline": c4_base, "c4_sequence0_nll_single_edit": c4_edit,
                "c4_sequence0_gain": c4_base - c4_edit if c4_base is not None and c4_edit is not None else None,
                "small_step_fraction_of_actual_delta": FIT_STEP_FRACTION,
                "small_step_epsilon": epsilon, "fit_nll_step_base_fp32_linear_replay": fit_step_base,
                "fit_nll_small_step": fit_step,
                "empirical_small_step_dL_dweight": empirical_slope,
                "small_step_gain_per_full_delta_fraction": fit_step_base - fit_step
                if fit_step_base is not None and fit_step is not None else None,
                "small_step_realization_ratio": ((fit_step_base - fit_step) / (FIT_STEP_FRACTION * float(score))
                    if fit_step_base is not None and fit_step is not None and float(score) else None),
                "predicted_small_step_gain": FIT_STEP_FRACTION * float(score),
            }
            atomic(sample_file, sample_doc)
            print(f"E17D single {proj} {ordinal}/{len(samples[proj])} layer={layer} "
                  f"score={float(score):.6g} fit_gain={sample_doc['rows'][coord_key]['fit_actual_gain_per_token']} "
                  f"w2={sample_doc['rows'][coord_key]['w2_sequence0_gain']} "
                  f"c4={sample_doc['rows'][coord_key]['c4_sequence0_gain']}", flush=True)

    e16.atomic_json(args.out / "run_profile.json", {
        "elapsed_seconds": time.perf_counter() - started,
        "gpu": torch.cuda.get_device_name(0), "runner_sha256": e16.SHA(Path(__file__)),
        "precision_rows": len(precision_doc["rows"]),
        "subset_states": len(subset_doc["rows"]),
        "single_edit_rows": len(sample_doc["rows"]),
    })
    print("E17D audit complete", flush=True)


if __name__ == "__main__":
    main()
