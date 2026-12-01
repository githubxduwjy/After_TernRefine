#!/usr/bin/env python3
"""Finite one-edit and pair interactions from the frozen E06 fit-17 pool."""
import argparse
import itertools
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from scipy.stats import spearmanr

import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e01_occupancy_opt350m as e01
import cegsp_rq1_e02_downstream_opt350m as downstream
import cegsp_rq1_e06_energy_opt350m as e06

TYPES = ("same_AD", "same_AA", "same_DD", "cross_group_AD", "cross_layer_AD")
SEED = 20261127
FIT = 17
DEVICE = torch.device("cuda:0")


def codebook_action(codes, layer, group, slot, index, score):
    qgroups = np.prod(codes[layer]["q"].T.shape[:2])
    projection, gid = ("q", group) if group < qgroups else ("k", group-qgroups)
    code = codes[layer][projection]
    row, block = divmod(int(gid), code.T.shape[1])
    j = int(index)
    old = int(code.T[row, block, j])
    if (old == 0) != (slot < 2) or not bool(code.valid[row, block, j]):
        raise RuntimeError("invalid frozen proposal")
    if slot < 2:
        new = 1 if code.fp_padded[row, block, j] >= code.mu[row, block, 0] else -1
    else:
        new = 0
    values = (code.mu[row, block, 0] + code.alpha[row, block, 0] *
              torch.tensor([old, new], dtype=torch.float32)).to(torch.bfloat16).float().tolist()
    return (layer, projection, row, block*128+j, old, new, float(score), *values)


def candidate_pool(codes, cache):
    pool = defaultdict(list)
    best = {"addition": [], "removal": []}
    with np.load(cache, allow_pickle=False) as data:
        for layer, mods in codes.items():
            scores, idx = (data[f"L{layer}_{key}"] for key in ("scores", "indices"))
            def make(g, s):
                return codebook_action(codes, layer, g, s, idx[g, s], scores[g, s])
            for typ, (a, b) in zip(TYPES[:3], ((0, 2), (0, 1), (2, 3))):
                ranked = np.minimum(scores[:, a], scores[:, b])
                for gid in e06.top(ranked, 80):
                    if ranked[gid] > 0:
                        pool[typ].append((make(gid, a), make(gid, b)))
            offset = 0
            for code in mods.values():
                rows, blocks, _ = code.T.shape
                s = scores[offset:offset+rows*blocks].reshape(rows, blocks, 4)
                aa = np.argsort(-s[..., 0], axis=1, kind="stable")[:, :2]
                dd = np.argsort(-s[..., 2], axis=1, kind="stable")[:, :2]
                option_groups = []
                for a_i, d_i in ((0, 0), (0, 1), (1, 0)):
                    ag, dg = aa[:, a_i], dd[:, d_i]
                    rid = np.arange(rows)
                    score = np.where(ag != dg, np.minimum(s[rid, ag, 0], s[rid, dg, 2]), -np.inf)
                    for row in e06.top(score, 32):
                        if score[row] > 0:
                            option_groups.append((make(offset+row*blocks+ag[row], 0),
                                                  make(offset+row*blocks+dg[row], 2)))
                pool["cross_group_AD"].extend(option_groups)
                offset += rows*blocks
            for typ, slot in (("addition", 0), ("removal", 2)):
                best[typ].extend(make(g, slot) for g in e06.top(scores[:, slot], 32) if scores[g, slot] > 0)
    rng = random.Random(SEED + 1)
    while len(pool["cross_layer_AD"]) < 2400:
        a = rng.choice(best["addition"])
        b = rng.choice(best["removal"])
        if a[0] != b[0]:
            pool["cross_layer_AD"].append((a, b))
    return pool


@torch.no_grad()
def get_activations(model, batches, layers):
    capture = defaultdict(list)
    hooks = []
    for layer in layers:
        for proj, ref in common.target_qk(model, layer).items():
            def hook(module, args, key=(layer, proj)):
                capture[key].append(args[0].detach().flatten(0, 1).cpu())
            hooks.append(ref.module.register_forward_pre_hook(hook))
    try:
        for batch in batches:
            model.model(input_ids=batch[:, :-1].to(DEVICE), use_cache=False)
    finally:
        for hook in hooks:
            hook.remove()
    return {key: torch.cat(values).numpy() for key, values in capture.items()}


def measure_act(a, b, xs):
    dx1, dx2 = a[8]-a[7], b[8]-b[7]
    v1 = xs[a[0], a[1]][:, a[3]].astype(np.float64)
    v2 = xs[b[0], b[1]][:, b[3]].astype(np.float64)
    norm = (dx1**2 * np.mean(v1**2), dx2**2 * np.mean(v2**2))
    cross = (2*dx1*dx2*np.mean(v1*v2)) if a[:3] == b[:3] else None
    return tuple(float(t) for t in norm), None if cross is None else float(cross)


def pick(pool, xs):
    rng = np.random.default_rng(SEED)
    chosen, coverage = [], {}
    for category in TYPES:
        seen = set()
        data = []
        for a, b in pool[category]:
            pair = tuple(sorted((a[:4], b[:4])))
            if pair in seen or pair[0] == pair[1] or a[7] == a[8] or b[7] == b[8]:
                continue
            seen.add(pair)
            norms, cross = measure_act(a, b, xs)
            data.append({"category": category, "a": a, "b": b, "sum_qgp": a[6]+b[6],
                         "fit_diag": norms, "fit_C": cross})
        spec = [data] if category == "cross_layer_AD" else [
            [r for r in data if r["fit_C"] < 0], [r for r in data if r["fit_C"] > 0]]
        coverage[category] = [len(group) for group in spec]
        for side in spec:
            # Trim diagonal extremes then sample one from each QGP quantile.
            l, h = np.quantile([sum(r["fit_diag"]) for r in side], [.1, .9])
            kept = [r for r in side if l <= sum(r["fit_diag"]) <= h]
            q_count = 8 if len(spec) == 1 else 4
            ranked = sorted(kept, key=lambda r: r["sum_qgp"])
            for block in np.array_split(np.arange(len(ranked)), q_count):
                if not len(block):
                    raise RuntimeError(f"candidate stratum missing: {category}")
                chosen.append(ranked[int(rng.choice(block))])
    if len(chosen) != 40:
        raise RuntimeError("candidate count mismatch")
    return chosen, coverage


@torch.no_grad()
def nll(model, batches):
    total = []
    for batch in batches:
        for mini in batch.split(4):
            data = mini.to(DEVICE)
            logits = model(input_ids=data[:, :-1], use_cache=False).logits.double()
            true_logits = logits.gather(-1, data[:, 1:].unsqueeze(-1)).squeeze(-1)
            total.extend((torch.logsumexp(logits, dim=-1) - true_logits).flatten().cpu().tolist())
    return math.fsum(total)/len(total)


@torch.no_grad()
def edit(model, actions, use_new):
    for a in actions:
        layer, proj, row, column, _, _, _, old, new = a
        w = common.target_qk(model, layer)[proj].module.weight
        w[row, column] = new if use_new else old


def correlation(xs, ys):
    if len(xs) < 3 or min(np.std(xs), np.std(ys)) == 0:
        return None
    return float(spearmanr(xs, ys).statistic)


def main():
    global DEVICE
    p = argparse.ArgumentParser()
    for key in ("e01", "e06", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    DEVICE = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    frozen = e06.read(args.e01 / "result.json")
    e06m = e06.read(args.e06 / "manifest.json")
    cache = args.e06 / "fit17_candidate_cache.npz"
    if e06m["status"] != "complete" or common.sha256_file(cache) != next(
            x["candidate_cache_sha256"] for x in e06m["timings"] if x["fit"] == FIT):
        raise RuntimeError("E06 candidate cache fails provenance")
    name = frozen["config"]["model"]
    tok = AutoTokenizer.from_pretrained(name, local_files_only=True, use_fast=True)
    def words(split):
        data = common.load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        return tok(common.joined_text(data), add_special_tokens=False, return_tensors="pt").input_ids[0]
    fit = e01.sequence_batches(words("train"), FIT, 16, 16, 128, "fit17")
    valid = e01.sequence_batches(words("validation"), 0, 32, 16, 128, "selection")
    if (e01.sha256_tensor(fit[0].flatten()) != frozen["data"]["fit_windows"][str(FIT)]["token_ids_sha256"]
            or e01.sha256_tensor(torch.cat(valid).flatten()) != frozen["data"]["selection_token_ids_sha256"]):
        raise RuntimeError("E01 data hash mismatch")
    model = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True).to(DEVICE).eval()
    model.config.use_cache = False
    layers = list(range(24))
    weights = common.snapshot_qk(model, layers)
    codes = {l: {p: common.make_affine_code(w, 128, .75) for p, w in mods.items()} for l, mods in weights.items()}
    del weights
    if common.state_hash(codes) != frozen["q0_state_sha256"] or e06m["q0"] != frozen["q0_state_sha256"]:
        raise RuntimeError("baseline code state differs from E01")
    common.apply_affine_patch(model, codes)
    if e01.sha256_qweights(common.snapshot_qk(model, layers)) != frozen["q0_deployed_weight_sha256"]:
        raise RuntimeError("deployed weights differ from E01")
    pool = candidate_pool(codes, cache)
    del codes
    model.float()
    fit_x = get_activations(model, fit, layers)
    chosen, coverage = pick(pool, fit_x)
    del fit_x, pool
    sel_x = get_activations(model, valid, layers)
    for r in chosen:
        for a in (r["a"], r["b"]):
            if float(common.target_qk(model, a[0])[a[1]].module.weight[a[2], a[3]]) != a[7]:
                raise RuntimeError("measured one-edit transition does not start at exact deployed Q0")
        r["selection_diag"], r["selection_C"] = measure_act(r["a"], r["b"], sel_x)
    del sel_x
    downstream.write_json(args.out/"frozen_pairs.json", {"coverage": coverage, "pairs": chosen})
    print(f"E07-A froze 40 pairs; scoring on {DEVICE} with {args.threads} CPU threads", flush=True)
    zero = np.array([[nll(model, b) for b in (fit, valid)] for _ in range(2)])
    tol = max(1e-8, 5*float(np.max(np.abs(zero[0]-zero[1]))))
    cache_losses = {}
    completed = []
    def evaluate(actions):
        key = tuple(sorted(a[:4] for a in actions))
        if key not in cache_losses:
            edit(model, actions, True)
            try:
                cache_losses[key] = np.array([nll(model, b) for b in (fit, valid)]) - zero[0]
            finally:
                edit(model, actions, False)
        return cache_losses[key]
    for index, r in enumerate(chosen):
        a, b, ab = (evaluate(bundle) for bundle in ((r["a"],), (r["b"],), (r["a"], r["b"])))
        outcome = {}
        for i, data in enumerate(("fit", "selection")):
            outcome[data] = {"delta_a": float(a[i]), "delta_b": float(b[i]),
                             "delta_ab": float(ab[i]), "I": float(ab[i]-a[i]-b[i])}
        completed.append({**r, **outcome})
        if (index+1) % 8 == 0:
            downstream.write_json(args.out/"partial_results.json", completed)
            print(f"E07-A measured {index+1}/40 pairs and {len(cache_losses)} unique edited states", flush=True)

    check0 = np.array([nll(model, b) for b in (fit, valid)])
    if np.max(np.abs(check0-zero[0])) > tol:
        raise RuntimeError("Q0 baseline failed exact restoration check")
    tests = {}
    for split in ("fit", "selection"):
        defined = [r for r in completed if r[f"{split}_C"] is not None]
        def xcorr(rs):
            return correlation([r[f"{split}_C"] for r in rs], [r[split]["I"] for r in rs])
        tests[split] = {
            "rho_C_I": xcorr(defined),
            "rho_diag_residual": correlation([sum(r[f"{split}_diag"]) for r in completed],
                [r[split]["delta_ab"]+r["sum_qgp"] for r in completed]),
            "rho_C_I_by_type": {ty: xcorr([r for r in defined if r["category"] == ty]) for ty in TYPES[:-1]},
            "I_by_type": {ty: [r[split]["I"] for r in completed if r["category"] == ty] for ty in TYPES},
            "both_singles_help": sum(r[split]["delta_a"] < -tol and r[split]["delta_b"] < -tol for r in completed),
            "both_singles_help_combo_hurts": sum(r[split]["delta_a"] < -tol and r[split]["delta_b"] < -tol
                                                and r[split]["delta_ab"] > tol for r in completed),
            "positive_interaction": sum(r[split]["I"] > tol for r in completed),
            "negative_interaction": sum(r[split]["I"] < -tol for r in completed),
        }
    support = all((x["rho_C_I"] or 0) >= .30 and sum(
              (r or 0) > 0 for r in x["rho_C_I_by_type"].values()) >= 2 for x in tests.values())
    result = {"status":"complete", "pairs": completed, "distinct_edited_states": len(cache_losses),
              "q0_loss_replicates": [*zero.tolist(), check0.tolist()], "interaction_tolerance": tol,
              "summary": tests, "AADR_I_gate": support, "backward_calls": 0,
              "device": str(DEVICE), "torch": str(torch.__version__),
              "runtime_seconds": time.monotonic()-start}
    downstream.write_json(args.out/"analysis.json", result)
    print(f"E07-A complete. AADR-I gate {support}", flush=True)


if __name__ == "__main__":
    main()
