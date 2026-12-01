#!/usr/bin/env python3
"""E06 matched-edit energy diagnostic on the frozen E01 affine Q0."""

import argparse
import hashlib
import json
import math
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import analyze_rq1_e05_budget_curves_opt350m as e05_analysis
import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e01_heldout_opt350m as heldout
import cegsp_rq1_e01_occupancy_opt350m as e01
import cegsp_rq1_e02_downstream_opt350m as downstream
import cegsp_rq1_e04_evaluate_opt350m as e04
import cegsp_rq1_e05_budget_curves_opt350m as e05

FITS = (0, 17, 33)
BUDGETS = (8, 32, 64)
METHODS = ("group", "layer", "free", "relative", "absolute")
MEASURE_BUDGET = 32
LAM = 1.0
DEVICE = torch.device("cuda:0")
CHOICES = ((0,), (2,), (0, 1), (2, 3), (0, 2))


def read(path):
    return json.loads(path.read_text())


def decode(patch):
    for key, packed in patch.items():
        layer, proj = key.split("/")
        for r, c, old, new, score in zip(
                *(packed[field].tolist() for field in ("rows", "cols", "old_state", "new_state", "qgp_score")),
                strict=True):
            yield (int(layer), proj, r, c, old, new, score)


def build_patch(codes, occupancy, actions, budget):
    states = {l: {p: code.T.clone() for p, code in mods.items()} for l, mods in codes.items()}
    modules = defaultdict(list)
    net, edits = Counter(), Counter()
    add_count = 0
    scores = []
    for layer, proj, row, col, old, new, score in actions:
        if ((old == 0) == (new == 0) or old not in (-1, 0, 1) or new not in (-1, 0, 1)
                or not math.isfinite(score)):
            raise RuntimeError("invalid ternary action")
        gid = (layer, proj, row, col // 128)
        net[gid] += 1 if old == 0 else -1
        edits[gid] += 1
        add_count += old == 0
        scores.append(score)
        modules[layer, proj].append((row, col, old, new))
    layers = Counter(l for l, *_ in actions)
    if actions and layers != dict.fromkeys(codes, budget):
        raise RuntimeError("not at exact per-layer budget")
    for (layer, proj), rows in modules.items():
        r, c, old, new = torch.tensor(rows, dtype=torch.long).T
        code = codes[layer][proj]
        state = states[layer][proj].view(code.T.shape[0], -1)
        if c.max() >= code.original_shape[1] or torch.unique(r * state.shape[1] + c).numel() != len(rows):
            raise RuntimeError("invalid or repeated patch coordinate")
        if not torch.equal(state[r, c].long(), old):
            raise RuntimeError("patch old labels disagree with Q0")
        z = code.fp_padded.view_as(state)[r, c] - code.mu.expand_as(code.T).reshape_as(state)[r, c]
        if torch.any((new != 0) & (new != torch.where(z >= 0, 1, -1))):
            raise RuntimeError("patch violates frozen signs")
        state[r, c] = new.to(state.dtype)

    relative = absolute = norm = 0.0
    local = []
    for (layer, proj, row, block), n in edits.items():
        k_array, a2_array = occupancy[layer, proj]
        k, a2 = int(k_array[row, block]), float(a2_array[row, block])
        delta = net[layer, proj, row, block]
        adds = (n + delta) // 2
        local.append([layer, proj, row, block, k, a2, adds, n - adds])
        relative += (delta / max(k, 1)) ** 2
        absolute += (a2 * delta) ** 2
        norm += a2 * n
    result = {
        "changed": len(actions), "additions": add_count, "removals": len(actions) - add_count,
        "net": sum(net.values()), "abs_local": sum(abs(x) for x in net.values()),
        "relative_drift": relative, "absolute_drift": absolute, "norm_sq": norm,
        "concentration": sum(n * n for n in edits.values()), "groups_touched": len(edits),
        "predicted_gain": math.fsum(scores), "state_sha256": common.state_hash(codes, states),
    }
    return states, result, local


def candidate_tables(codes, grads):
    """Rows are layer-local groups in Q-then-K order; columns are A1/A2/D1/D2."""
    out = {}
    for layer, mods in codes.items():
        blocks = []
        for proj, code in mods.items():
            grad = torch.zeros_like(code.fp_padded)
            grad.reshape(grad.shape[0], -1)[:, :code.original_shape[1]] = grads[layer][proj]
            alpha = code.alpha
            state = code.T
            sign = torch.where(code.fp_padded - code.mu >= 0, 1, -1)
            good = code.valid & (alpha > 0)
            add = (-grad * alpha * sign).masked_fill(~(good & (state == 0)), -torch.inf)
            rem = (grad * alpha * state).masked_fill(~(good & (state != 0)), -torch.inf)
            ids = [v.argsort(dim=-1, descending=True, stable=True)[..., :2] for v in (add, rem)]
            scores = torch.cat([v.gather(-1, i) for v, i in zip((add, rem), ids)], dim=-1)
            blocks.append((scores.reshape(-1, 4).numpy(), torch.cat(ids, dim=-1).reshape(-1, 4).numpy(),
                           state.abs().sum(-1).reshape(-1).numpy(),
                           alpha.double().square().reshape(-1).numpy()))
        out[layer] = tuple(np.concatenate(x, axis=0) for x in zip(*blocks))
    return out


def top(values, n):
    return np.argsort(-values, kind="stable")[:n]


def soft_dp(scores, cost, budget):
    """Exact grouped cardinality DP, with deterministic ties."""
    a, a2, d, d2 = scores.T
    singles = np.column_stack((a - cost, d - cost))
    doubles = np.column_stack((a + a2 - 4*cost, d + d2 - 4*cost, a + d))
    i1, i2 = singles.argmax(axis=1), doubles.argmax(axis=1)
    v1 = singles[np.arange(len(a)), i1]
    v2 = doubles[np.arange(len(a)), i2]
    # With <= B occupied groups, any chosen group outside its top B list can
    # be replaced at equal cardinality by an unoccupied member of that list.
    eligible = np.union1d(top(v1, budget), top(v2, budget))
    dp = np.full(budget + 1, -np.inf, dtype=float)
    dp[0] = 0
    trace = np.zeros((len(eligible), budget + 1), dtype=np.int8)
    for n, gid in enumerate(eligible):
        new = dp.copy()
        for edits, value in ((1, v1[gid]), (2, v2[gid])):
            proposal = dp[:-edits] + value
            better = proposal > new[edits:]
            new[edits:][better] = proposal[better]
            trace[n, edits:][better] = edits
        dp = new
    if not np.isfinite(dp[budget]):
        raise RuntimeError("soft objective is infeasible")
    chosen = []
    remaining = budget
    for n in reversed(range(len(eligible))):
        gid = eligible[n]
        edits = trace[n, remaining]
        if edits:
            option = i1[gid] if edits == 1 else i2[gid] + 2
            chosen.extend((gid, idx) for idx in CHOICES[option])
            remaining -= edits
    if remaining:
        raise RuntimeError("DP reconstruction did not reach zero budget")
    return chosen


def balanced_dp(scores, budget):
    """Exact layer-wide A=D with a two-coordinate cap in each group."""
    a, a2, d, d2 = scores.T
    values = np.column_stack((a, d, a + a2, d + d2, a + d))
    counts = ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1))
    eligible = np.unique(np.concatenate([top(col, budget) for col in values.T]))
    n = budget // 2 + 1
    dp = np.full((n, n), -np.inf)
    dp[0, 0] = 0
    trace = np.full((len(eligible), n, n), -1, dtype=np.int8)
    for step, group in enumerate(eligible):
        new = dp.copy()
        for opt, (da, dd) in enumerate(counts):
            proposal = dp[:n-da, :n-dd] + values[group, opt]
            better = proposal > new[da:, dd:]
            new[da:, dd:][better] = proposal[better]
            trace[step, da:, dd:][better] = opt
        dp = new
    if not np.isfinite(dp[-1, -1]):
        raise RuntimeError("layer-conserved objective is infeasible")
    left_a = left_d = n - 1
    selected = []
    for step in reversed(range(len(eligible))):
        opt = trace[step, left_a, left_d]
        if opt >= 0:
            selected.extend((eligible[step], slot) for slot in CHOICES[opt])
            left_a -= counts[opt][0]
            left_d -= counts[opt][1]
    if left_a or left_d:
        raise RuntimeError("layer-conserved DP reconstruction failed")
    return selected


def exceeds_group_cap(selected):
    return any(n > 2 for n in Counter(g for g, _ in selected).values())


def choose_actions(codes, tables, method, budget):
    out = []
    total_penalty = 0.0
    for layer, (scores, indices, k, alpha2) in tables.items():
        if method == "group":
            gids = top(scores[:, 0] + scores[:, 2], budget // 2)
            selected = [(g, idx) for g in gids for idx in (0, 2)]
        elif method == "layer":
            selected = []
            for offset in (0, 2):
                flat = scores[:, offset:offset+2].reshape(-1)
                selected.extend((j // 2, j % 2 + offset) for j in top(flat, budget // 2))
            if exceeds_group_cap(selected):
                selected = balanced_dp(scores, budget)
        elif method == "free":
            selected = [divmod(j, 4) for j in top(scores.reshape(-1), budget)]
            if exceeds_group_cap(selected):
                selected = soft_dp(scores, np.zeros(len(k)), budget)
        else:
            positive = scores[scores > 0]
            if positive.size < 32:
                raise RuntimeError("not enough positive scores to normalize lambda")
            scale = positive[top(positive, 32)].mean()
            k_clip = np.maximum(k, 8)
            weight = ((np.median(k_clip) / k_clip)**2 if method == "relative" else
                      (alpha2 / np.median(alpha2[alpha2 > 0]))**2)
            cost = LAM * scale * weight
            selected = soft_dp(scores, cost, budget)
            counts = Counter()
            for group, slot in selected:
                counts[group] += 1 if slot < 2 else -1
            total_penalty += math.fsum(cost[g] * v*v for g, v in counts.items())

        qgroups = codes[layer]["q"].T.shape[0] * codes[layer]["q"].T.shape[1]
        before = len(out)
        for group, slot in selected:
            proj, local_gid = ("q", group) if group < qgroups else ("k", group - qgroups)
            code = codes[layer][proj]
            r, block = divmod(int(local_gid), code.T.shape[1])
            ix = int(indices[group, slot])
            old = int(code.T[r, block, ix])
            new = (1 if code.fp_padded[r, block, ix] >= code.mu[r, block, 0] else -1) if slot < 2 else 0
            out.append((layer, proj, r, block*128+ix, old, new, float(scores[group, slot])))
        if len(out) - before != budget:
            raise RuntimeError("solver returned unexpected edit count")
    return out, total_penalty


def reuse_index(root, e02, anchor):
    manifest = read(root / "manifest.json")
    if (manifest["status"] != "complete" or len(manifest["completed_endpoints"]) != 130
            or manifest["q0_state_sha256"] != anchor["q0_state_sha256"]
            or manifest["e02_manifest_sha256"] != common.sha256_file(e02 / "manifest.json")):
        raise RuntimeError("E05 manifest provenance fails")
    result = {}
    for name in manifest["completed_endpoints"]:
        mapping = read(root / "endpoints" / f"{name}.json")
        if not mapping["complete"]:
            raise RuntimeError("E05 incomplete endpoint mapping")
        if name == "fit0_baseline":
            source = read(root / "sources" / "q0_quantized.json")
            for sha in ("source_result_sha256", "source_samples_sha256"):
                mapping[sha] = source[sha]
        result.setdefault(mapping["state_sha256"], mapping)
    return result


def reuse_sample(root, e02, mapping, out, key):
    source_result, source_samples = e05_analysis.result_path_for(root, e02, mapping)
    prev = read(source_result)
    if prev["status"] != "complete" or prev["samples_sha256"] != common.sha256_file(source_samples):
        raise RuntimeError(f"reused sample checksum mismatch {key}")
    if mapping.get("state_sha256") is not None and prev["state_info"]["state_sha256"] != mapping["state_sha256"]:
        raise RuntimeError(f"reused model state mismatch {key}")
    if mapping.get("source_result_sha256") and common.sha256_file(source_result) != mapping["source_result_sha256"]:
        raise RuntimeError(f"reused result checksum mismatch {key}")
    if mapping.get("source_samples_sha256") and common.sha256_file(source_samples) != mapping["source_samples_sha256"]:
        raise RuntimeError(f"reuse mapping checksum mismatch {key}")
    dst = out / "states" / key
    dst.mkdir(parents=True, exist_ok=True)
    for src in (source_result, source_samples):
        shutil.copy2(src, dst / src.name)
    return {"source": mapping["source_type"], "source_endpoint": mapping["source_endpoint"],
            "source_result_sha256": common.sha256_file(source_result)}


def main():
    parser = argparse.ArgumentParser()
    for arg in ("e01", "e01-heldout", "e02", "e05", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    parser.add_argument("--resume-candidates", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    set_seed(20261126)
    torch.backends.cuda.matmul.allow_tf32 = True
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("E06 requires CUDA BF16")
    frozen = read(args.e01 / "result.json")
    held = read(args.e01_heldout / "result.json")
    e05_manifest = read(args.e05 / "manifest.json")
    input_hashes = {name: common.sha256_file(path) for name, path in {
        "e01": args.e01 / "result.json", "patches": args.e01 / "sparse_patches.pt",
        "heldout": args.e01_heldout / "result.json", "e05": args.e05 / "manifest.json"}.items()}
    if (frozen["endpoint_count"] != 129 or held["status"] != "complete" or
            any(e05_manifest[key] != input_hashes[name] for key, name in (
                ("e01_selection_sha256", "e01"), ("e01_sparse_patches_sha256", "patches"),
                ("e01_heldout_sha256", "heldout")))):
        raise RuntimeError("E01/E05 provenance mismatch")
    patches = torch.load(args.e01 / "sparse_patches.pt", map_location="cpu", weights_only=True)
    reusable = reuse_index(args.e05, args.e02, frozen)
    model_name = frozen["config"]["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    windows, selection, data = e01.load_registered_data(tokenizer, FITS, SimpleNamespace(**frozen["config"]), args.out)
    if data != frozen["data"]:
        raise RuntimeError("registered E01 data differs")
    test = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    w2, w2_meta = heldout.make_test_batches(tokenizer, heldout.joined_text(test), 16, 128)
    c4, c4_meta = e04.build_c4_from_frozen_rows(tokenizer, args.e01_heldout / "c4_validation_rows.jsonl",
                                                128, 16, 128, held["data"]["c4_validation"])
    for label, meta in (("wikitext2_test", w2_meta), ("c4_validation", c4_meta)):
        if meta["token_ids_sha256"] != held["data"][label]["token_ids_sha256"]:
            raise RuntimeError(f"held-out token hash mismatch {label}")
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True, local_files_only=True).to(DEVICE).eval()
    model.config.use_cache = False
    layers = list(range(len(common.get_decoder_layers(model))))
    weights = common.snapshot_qk(model, layers)
    codes = {l: {p: common.make_affine_code(w, 128, .75) for p, w in mods.items()} for l, mods in weights.items()}
    del weights
    occupancy = {(l, p): (code.T.abs().sum(-1).numpy(), code.alpha[..., 0].double().square().numpy())
                 for l, mods in codes.items() for p, code in mods.items()}
    q0_hash = common.state_hash(codes)
    if q0_hash != frozen["q0_state_sha256"] or q0_hash != patches["q0_state_sha256"]:
        raise RuntimeError("Q0 ternary hash mismatch")
    common.apply_affine_patch(model, codes)
    if e01.sha256_qweights(common.snapshot_qk(model, layers)) != frozen["q0_deployed_weight_sha256"]:
        raise RuntimeError("Q0 deployed hash mismatch")
    manifest = {"status": "mechanism", "source_sha256": common.sha256_file(Path(__file__)),
                "inputs": input_hashes, "q0": q0_hash, "lambda": LAM, "budgets": BUDGETS,
                "downstream_budget": MEASURE_BUDGET, "fit_offsets": FITS, "methods": METHODS,
                "environment": {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
                                "cuda": torch.version.cuda, "lm_eval": __import__("lm_eval").__version__}}
    if args.resume_candidates:
        prior = read(args.out / "manifest.json")
        if prior["inputs"] != input_hashes or prior["q0"] != q0_hash:
            raise RuntimeError("cannot resume candidates for changed inputs")
    downstream.write_json(args.out / "manifest.json", manifest)
    selection0 = common.evaluate_nll(model, selection, DEVICE)
    baseline_by_fit = {r["fit_sequence_offset"]: r for r in frozen["runs"]}
    fit0 = {f: common.evaluate_nll(model, windows[str(f)]["batches"], DEVICE) for f in FITS}
    a_rows, a_groups = [], {}
    if args.resume_candidates:
        a_rows = read(args.out / "historical.json")
    for fit in (() if args.resume_candidates else FITS):
        run = baseline_by_fit[fit]
        if abs(selection0 - run["q0_selection_nll"]) > 2e-5 or abs(fit0[fit] - run["fit_nll_at_q0"]) > 2e-5:
            raise RuntimeError("E01 Q0 NLL parity failed")
        for row in run["endpoints"]:
            budget, method = row["changed_coordinates_per_layer"], row["method"]
            name = f"fit{fit}_{method}" + (f"_b{budget}" if budget else "")
            mapping = read(args.e05 / "endpoints" / f"{name}.json")
            if not mapping["complete"] or mapping["state_sha256"] != row["state_sha256"]:
                raise RuntimeError(f"E05 not aligned with E01: {name}")
            actions = list(decode(patches["fit_windows"][str(fit)][f"{method}/b{budget}"])) if budget else []
            states, stats, groups = build_patch(codes, occupancy, actions, budget)
            if (stats["state_sha256"] != row["state_sha256"] or stats["changed"] != row["changed_coordinates"]
                    or not math.isclose(stats["predicted_gain"], row["qgp_score_sum"], rel_tol=2e-6, abs_tol=2e-8)):
                raise RuntimeError(f"historical reconstruction mismatch: {name}")
            common.apply_affine_patch(model, codes, states)
            fit_delta = common.evaluate_nll(model, windows[str(fit)]["batches"], DEVICE) - fit0[fit]
            sel_delta = row["delta_selection_nll_vs_q0"]
            a_rows.append({"endpoint": name, "fit": fit, "method": method, "budget": budget, **stats,
                           "fit_delta": fit_delta, "selection_delta": sel_delta,
                           "fit_residual": fit_delta + stats["predicted_gain"],
                           "selection_residual": sel_delta + stats["predicted_gain"]})
            a_groups[name] = groups
        print(f"E06-A fit={fit} historical endpoints={len(a_rows)}", flush=True)
    if not args.resume_candidates:
        downstream.write_json(args.out / "historical.json", a_rows)
        downstream.write_json(args.out / "historical_groups.json", a_groups)
    if len(a_rows) != 129:
        raise RuntimeError("incomplete E06-A grid")

    b_rows, b_patches, b_groups, timings = [], {}, {}, []
    for fit in FITS:
        common.apply_affine_patch(model, codes)
        cache = args.out / f"fit{fit}_candidate_cache.npz"
        table_fields = ("scores", "indices", "k", "alpha2")
        if args.resume_candidates:
            with np.load(cache, allow_pickle=False) as saved:
                tables = {l: tuple(saved[f"L{l}_{field}"] for field in table_fields) for l in layers}
            for l, (_, _, k0, a0) in tables.items():
                for values, index in ((k0, 0), (a0, 1)):
                    expected = np.concatenate([occupancy[l, p][index].reshape(-1) for p in ("q", "k")])
                    if not np.array_equal(values, expected):
                        raise RuntimeError("cached candidate groups differ from Q0")
            timings.append({"fit": fit, "e01_gradient_match": True if fit in (0, 17) else None,
                            "gradient_seconds": None, "pool_seconds": None, "peak_allocated": None,
                            "backward_calls": 1, "backward_calls_this_attempt": 0,
                            "candidate_cache_sha256": common.sha256_file(cache)})
        else:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            grads, fit_loss = e01.collect_one_qpoint_gradient(model, windows[str(fit)]["batches"][0], layers, DEVICE)
            grad_seconds = time.perf_counter() - start
            gradient_hash = hashlib.sha256()
            for layer in layers:
                for proj in ("q", "k"):
                    gradient_hash.update(grads[layer][proj].contiguous().numpy().tobytes())
            if abs(fit_loss - fit0[fit]) > 2e-5:
                raise RuntimeError(f"fitting evaluation parity failed {fit}")
            start = time.perf_counter()
            tables = candidate_tables(codes, grads)
            del grads
            pool_seconds = time.perf_counter() - start
            np.savez_compressed(cache, **{f"L{l}_{key}": x for l, arr in tables.items()
                                         for key, x in zip(table_fields, arr)})
            timings.append({"fit": fit, "gradient_sha256": gradient_hash.hexdigest(),
                            "e01_gradient_match": gradient_hash.hexdigest() == baseline_by_fit[fit]["gradient_sha256"],
                            "gradient_seconds": grad_seconds, "pool_seconds": pool_seconds,
                            "peak_allocated": torch.cuda.max_memory_allocated(), "backward_calls": 1,
                            "backward_calls_this_attempt": 1, "candidate_cache_sha256": common.sha256_file(cache)})
        scored = {}
        for budget in BUDGETS:
            for method in METHODS:
                start = time.perf_counter()
                actions, penalty = choose_actions(codes, tables, method, budget)
                solve_seconds = time.perf_counter() - start
                name = f"fit{fit}_{method}_b{budget}"
                states, stats, groups = build_patch(codes, occupancy, actions, budget)
                audit = common.audit_all(codes, states)
                if (audit["total_illegal_states"] != 0 or audit["max_codebook_residual"] != 0
                        or max(g[-2] + g[-1] for g in groups) > 2):
                    raise RuntimeError(f"failed codebook/cap invariants {name}")
                if method == "group" and stats["abs_local"] != 0:
                    raise RuntimeError("group capacity invariant violated")
                if method == "layer":
                    nets = Counter()
                    for layer, _, _, _, _, _, a, d in groups:
                        nets[layer] += a - d
                    if any(nets.values()):
                        raise RuntimeError("layer capacity invariant violated")
                state_key = stats["state_sha256"]
                if state_key not in scored:
                    common.apply_affine_patch(model, codes, states)
                    scored[state_key] = (common.evaluate_nll(model, windows[str(fit)]["batches"], DEVICE) - fit0[fit],
                                         common.evaluate_nll(model, selection, DEVICE) - selection0)
                fit_delta, sel_delta = scored[state_key]
                b_rows.append({"endpoint": name, "fit": fit, "method": method, "budget": budget, **stats,
                               "fit_delta": fit_delta, "selection_delta": sel_delta,
                               "fit_residual": fit_delta + stats["predicted_gain"],
                               "selection_residual": sel_delta + stats["predicted_gain"],
                               "penalty": penalty, "solve_seconds": solve_seconds, "audit": audit})
                b_patches[name], b_groups[name] = actions, groups
        print(f"E06-B frozen fit={fit} endpoints={len(b_rows)} gradient_parity={timings[-1]['e01_gradient_match']}", flush=True)
    downstream.write_json(args.out / "interventions.json", b_rows)
    downstream.write_json(args.out / "intervention_groups.json", b_groups)
    downstream.write_json(args.out / "intervention_patches.json", b_patches)
    manifest.update(status="downstream", timings=timings, a_count=len(a_rows), b_count=len(b_rows),
                    b_patch_sha256=common.sha256_file(args.out / "intervention_patches.json"), evaluations={})
    downstream.write_json(args.out / "manifest.json", manifest)
    downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8, max_length=2048, add_bos_token=False)
    manifest["evaluations"]["bf16_reference"] = reuse_sample(args.e05, args.e02, reusable[None], args.out, "bf16_reference")
    manifest["evaluations"][q0_hash] = reuse_sample(args.e05, args.e02, reusable[q0_hash], args.out, q0_hash)
    w2_q0 = held["baseline_q0"]["wikitext2_test_nll"]
    c4_q0 = held["baseline_q0"]["c4_validation_nll"]
    held_states = {row["state_sha256"]: row for row in held["endpoints"]}
    for row in b_rows:
        if row["budget"] != MEASURE_BUDGET:
            continue
        key = row["state_sha256"]
        if key in manifest["evaluations"]:
            continue
        if key in reusable:
            meta = reuse_sample(args.e05, args.e02, reusable[key], args.out, key)
        else:
            states, _, _ = build_patch(codes, occupancy, b_patches[row["endpoint"]], row["budget"])
            result = e05.eval_new_state(lm_eval, lm, model, codes, states, row, args.out / "states" / key,
                                        key, DEVICE, SimpleNamespace(seed=20261126, batch_size=8, max_length=2048))
            meta = {"source": "e06", "evaluation_seconds": result["elapsed_sec"]}
        if key in held_states:
            w2_nll, c4_nll = (held_states[key]["heldout_nll"][field]
                              for field in ("wikitext2_test_nll", "c4_validation_nll"))
        else:
            states, _, _ = build_patch(codes, occupancy, b_patches[row["endpoint"]], row["budget"])
            common.apply_affine_patch(model, codes, states)
            w2_nll, c4_nll = common.evaluate_nll(model, w2, DEVICE), common.evaluate_nll(model, c4, DEVICE)
        meta.update(w2_nll=w2_nll, c4_nll=c4_nll, w2_delta=w2_nll - w2_q0, c4_delta=c4_nll - c4_q0)
        manifest["evaluations"][key] = meta
        downstream.write_json(args.out / "manifest.json", manifest)
        print(f"E06 evaluated {row['endpoint']} source={meta['source']}", flush=True)
    downstream.write_json(args.out / "manifest.json", {**manifest, "status": "complete"})


if __name__ == "__main__":
    main()
