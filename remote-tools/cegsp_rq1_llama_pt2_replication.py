#!/usr/bin/env python3
"""One-gradient RQ1 replication with canonical official Llama-2-7B PT²."""
import argparse
import gzip
import hashlib
import importlib
import json
import math
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import analyze_rq1_qdr_opt350m as contrast
import cegsp_full_pt2_llama7b_p1_profile_a100 as p1
import cegsp_p7_a100_scaling as p7
import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e02_downstream_opt350m as downstream
import cegsp_rq1_e06_energy_opt350m as e06

FIT = 17
BUDGETS = (8, 32, 64)
METHODS = ("group", "addition", "removal", "free", "layer")
TASKS = ("piqa", "arc_easy")
SEED = 20261127
DEVICE = torch.device("cuda:0")
SCALE = 128.0


def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def nll(model, tokens):
    losses = []
    for seq in tokens:
        seq = seq.to(DEVICE)
        logits = model(input_ids=seq[:, :-1], use_cache=False).logits.float()
        losses.append(float(F.cross_entropy(logits.flatten(0,1), seq[:, 1:].flatten())))
    result = math.fsum(losses)/len(losses)
    if not math.isfinite(result):
        raise RuntimeError("nonfinite language-model loss")
    return result


def two_best(scores):
    primary, i1 = scores.max(dim=-1)
    scores.scatter_(-1, i1.unsqueeze(-1), -torch.inf)
    secondary, i2 = scores.max(dim=-1)
    return torch.stack((primary, secondary), dim=-1), torch.stack((i1, i2), dim=-1)


def collect(model, codes, perms, fit):
    model.requires_grad_(False)
    for l in codes:
        for ref in p7.target_qk(model, l).values():
            ref.module.weight.requires_grad_(True)
    if float(model.config.attention_dropout or 0):
        raise RuntimeError("checkpointed CE requires the registered zero attention dropout")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    seq = fit.to(DEVICE)
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    logits = model(input_ids=seq[:, :-1], use_cache=False).logits.float()
    loss = F.cross_entropy(logits.flatten(0,1), seq[:, 1:].flatten())
    fit_ce = float(loss.detach())
    (loss * SCALE).backward()
    torch.cuda.synchronize()
    profile = {"backward_calls": 1, "loss_scale": SCALE, "calibration_seconds": time.perf_counter()-start,
               "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30, "fit_ce": fit_ce}
    print(f"Llama one-backward complete: {profile}", flush=True)
    del logits, loss, seq

    start = time.perf_counter()
    tables = {}
    for l, mods in codes.items():
        blocks = []
        # The shared candidate solver uses Q groups followed by K groups,
        # independent of the module order in the official PT² archive.
        for k in ("q", "k"):
            code = mods[k]
            ref = p7.target_qk(model, l)[k]
            if ref.module.weight.grad is None:
                raise RuntimeError(f"missing Q/K gradient {l}/{k}")
            grad = ref.module.weight.grad.detach().float().cpu()[:, perms[l][k]].reshape_as(code.T)
            ref.module.weight.grad = None
            if not torch.isfinite(grad).all():
                raise RuntimeError(f"nonfinite Q/K gradient {l}/{k}")
            grad /= SCALE
            state = code.T
            alpha = code.alpha
            valid = code.valid & (alpha > 0)
            step = grad * alpha
            s = torch.where(code.fp_padded >= code.mu, 1, -1)
            add, ai = two_best((-step*s).masked_fill(~(valid & (state == 0)), -torch.inf))
            rem, ri = two_best((step*state).masked_fill(~(valid & (state != 0)), -torch.inf))
            blocks.append((torch.cat((add,rem), -1).reshape(-1,4).numpy(),
                           torch.cat((ai,ri), -1).reshape(-1,4).numpy(),
                           state.abs().sum(-1).reshape(-1).numpy(),
                           alpha.double().square().reshape(-1).numpy()))
        tables[l] = tuple(np.concatenate(x, axis=0) for x in zip(*blocks))
    profile["pool_seconds"] = time.perf_counter()-start
    model.eval()
    model.gradient_checkpointing_disable()
    model.requires_grad_(False)
    torch.cuda.empty_cache()
    return tables, profile


def stable_top(values, n):
    idx = np.argpartition(-values, n-1)[:n]
    cutoff = values[idx].min()
    strict = idx[values[idx] > cutoff]
    ties = np.flatnonzero(values == cutoff)[:n-len(strict)]
    chosen = np.concatenate((strict, ties))
    return chosen[np.lexsort((chosen, -values[chosen]))]


def prepare_actions(model, codes, perms, rows, budget, method, q0_sha):
    weights = defaultdict(list)
    groups = Counter()
    add_remove = Counter()
    coords = set()
    pred = 0.
    for layer, key, row, col, old, new, score in rows:
        code = codes[layer][key]
        block, offset = divmod(col, 128)
        orig = int(perms[layer][key][col])
        g = layer, key, row, block
        coord = layer, key, row, orig
        direction = 1 if old == 0 else -1
        if (coord in coords or int(code.T[row, block, offset]) != old or not math.isfinite(score)
                or (new == 0) == (old == 0) or new not in (-1,0,1)
                or (new and new != (1 if code.fp_padded[row, block, offset] >= code.mu[row,block,0] else -1))):
            raise RuntimeError(f"illegal sparse PT² action {method}/b{budget} at {layer}/{key}:{row},{col}")
        mu, alpha = code.mu[row, block, 0], code.alpha[row, block, 0]
        val0, val1 = (mu + alpha*torch.tensor([old,new])).to(torch.float16).tolist()
        if val0 == val1:
            raise RuntimeError("toggle invisible in deployed FP16 state")
        weights[layer,key].append((row, orig, val0, val1))
        groups[g] += 1
        add_remove[g] += direction
        coords.add(coord)
        pred += score
    if Counter([x[0] for x in rows]) != dict.fromkeys(codes, budget) or max(groups.values()) > 2:
        raise RuntimeError("per-layer or group budget invariant failed")
    layer_net = Counter()
    for g, net in add_remove.items():
        layer_net[g[0]] += net
    if method == "group" and any(add_remove.values()) or method == "layer" and any(layer_net.values()):
        raise RuntimeError("occupancy conservation failed")
    plus = sum(a[4] == 0 for a in rows)
    if (method == "addition" and plus != len(rows)) or (method == "removal" and plus != 0):
        raise RuntimeError("wrong one-direction baseline")
    sparse = []
    for (l, p), rs in weights.items():
        r, c, before, after = zip(*rs)
        w = p7.target_qk(model, l)[p].module.weight
        i,j = (torch.tensor(x, device=DEVICE, dtype=torch.int64) for x in (r,c))
        v0,v1 = (torch.tensor(x, device=DEVICE, dtype=w.dtype) for x in (before,after))
        if not torch.equal(w[i,j],v0):
            raise RuntimeError("permutation mapping does not match deployed Q0")
        sparse.append((w,i,j,v0,v1))
    tag = hashlib.sha256(json.dumps([q0_sha, sorted(r[:6] for r in rows)]).encode()).hexdigest()
    return sparse, {"state_id": tag, "changed": len(rows), "additions": plus, "removals": len(rows)-plus,
                    "predicted_gain": pred}


@torch.no_grad()
def apply(sparse, new):
    for w,i,j,old,value in sparse:
        w[i,j] = value if new else old


def batches(all_ids, count):
    ids = all_ids.detach().cpu().reshape(-1)
    if len(ids) < count*2048:
        raise RuntimeError("held-out split too short")
    return [r[None,:] for r in ids[:count*2048].view(count,2048)]


def score_tasks(lm_eval, lm, output, name):
    with torch.no_grad():
        raw = lm_eval.simple_evaluate(model=lm, tasks=list(TASKS), num_fewshot=0, bootstrap_iters=0,
                                     log_samples=True, random_seed=SEED, numpy_random_seed=SEED,
                                     torch_random_seed=SEED, fewshot_random_seed=SEED)
    scores = {}
    with gzip.open(output / f"{name}_samples.jsonl.gz", "wt") as file:
        for task in TASKS:
            doc_scores = {}
            for doc in raw["samples"][task]:
                key = doc["doc_hash"]
                if key in doc_scores:
                    key = f"{key}:{doc['doc_id']}"
                value = float(doc["acc_norm"])
                doc_scores[key] = value
                file.write(json.dumps([task, key, value])+"\n")
            if abs(np.mean(list(doc_scores.values())) - raw["results"][task]["acc_norm,none"]) > 1e-9:
                raise RuntimeError("harness aggregate differs from samples")
            scores[task] = doc_scores
    return scores, downstream.sha256_file(output / f"{name}_samples.jsonl.gz")


def score_language(model, codes, perms, fit, val, test_sets, zero_val, hold0, q0_sha, output, fit_index):
    output.mkdir(parents=True, exist_ok=True)
    zero_fit = nll(model, [fit])
    cache = output/"gradient_candidate_table.npz"
    checkpoint = output/"gradient_candidate_manifest.json"
    fields = ("score", "index", "occupancy", "alpha2")
    if cache.is_file() and checkpoint.is_file():
        pref = e06.read(checkpoint)
        if (pref["q0_sha256"] != q0_sha or pref["fit_sha256"] != fingerprint(fit) or
                pref["cache_sha256"] != common.sha256_file(cache)):
            raise RuntimeError("candidate checkpoint provenance mismatch")
        with np.load(cache, allow_pickle=False) as bundle:
            tables = {l: tuple(bundle[f"L{l}_{field}"] for field in fields) for l in codes}
        profile = pref["profile"]
    else:
        tables, profile = collect(model,codes,perms,fit)
        temp = cache.with_suffix(".partial.npz")
        np.savez(temp, **{f"L{l}_{name}": value for l, row in tables.items() for name,value in zip(fields,row)})
        temp.replace(cache)
        downstream.write_json(checkpoint, {"q0_sha256":q0_sha,"fit_sha256":fingerprint(fit),
                              "cache_sha256":common.sha256_file(cache),"profile":profile})
    e06.top = stable_top
    extra_tables = {}
    for method, excluded in (("addition", slice(2,4)), ("removal", slice(0,2))):
        modded = {}
        for l,(scores,idx,k,alpha) in tables.items():
            s = scores.copy()
            s[:, excluded] = -np.inf
            modded[l] = s,idx,k,alpha
        extra_tables[method] = modded
    endpoints, patches = [],{}
    for b in BUDGETS:
        for method in METHODS:
            name = f"{method}_b{b}"
            buffer = extra_tables.get(method, tables)
            actions,_ = e06.choose_actions(codes,buffer,"free" if method in extra_tables else method,b)
            sparse,state = prepare_actions(model,codes,perms,actions,b,method,q0_sha)
            apply(sparse,True)
            try:
                fit_d, val_d = nll(model,[fit])-zero_fit, nll(model,val)-zero_val
                hold = {key:nll(model,docs)-hold0[key] for key,docs in test_sets.items()} if b == 32 else {}
            finally:
                apply(sparse,False)
            value = {"endpoint":name,"method":method,"budget":b,**state, "fit_delta":fit_d,
                     "selection_delta":val_d, "fit_gain_realization": -fit_d/state["predicted_gain"]
                     if state["predicted_gain"]>0 else None, "holdout_delta":hold}
            endpoints.append(value)
            patches[name] = actions
            downstream.write_json(output/"partial.json", endpoints)
            print(f"Llama scored {name} fit={fit_index}, selection ΔNLL {val_d:+.6f}", flush=True)
    if abs(nll(model,val)-zero_val) > 1e-6:
        raise RuntimeError("deployed PT² Q0 restoration mismatch")
    downstream.write_json(output/"frozen_patches.json", patches)
    return endpoints, patches, profile, zero_fit


def main():
    p = argparse.ArgumentParser()
    for key in ("prep", "out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--fit-indices", default=str(FIT))
    p.add_argument("--language-only", action="store_true")
    args = p.parse_args()
    fit_indices = [int(item) for item in args.fit_indices.split(",")]
    if len(set(fit_indices)) != len(fit_indices) or any(i not in (0, 17, 33) for i in fit_indices):
        raise ValueError("invalid registered fit indices")
    if not args.language_only and len(fit_indices) != 1:
        raise ValueError("downstream mode requires a single fit")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = e06.read(args.prep/"q0"/"FULL_PT2_Q0_AUDIT.json")
    gate = e06.read(args.prep/"q0"/"RQ1_Q0_HEALTH.json")
    if not gate["mechanism_replication_gate"]:
        raise RuntimeError("PT² Q0 health or integrity not established")
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(SEED)
    cfg = manifest["config"]
    paths = manifest["checkpoint"]
    for field,path_field in (("sha256","path"),("fp_qk_sha256","fp_qk_path")):
        if common.sha256_file(Path(paths[path_field])) != paths[field]:
            raise RuntimeError("PT² checkpoint differs from P0 audit")
    sys.path.insert(0,cfg["pt2_root"])
    data = importlib.import_module("pt2_llm.data")
    data.DATA_ROOT = cfg["pt2_data_root"]
    calibration, w2 = data.get_loaders("wikitext2", nsamples=128, seed=cfg["seed"], seqlen=2048, model=cfg["model"])
    _, c4 = data.get_loaders("c4", nsamples=128, seed=cfg["seed"], seqlen=2048, model=cfg["model"])
    tok = AutoTokenizer.from_pretrained(cfg["model"], use_fast=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    val_text = common.joined_text(common.load_dataset("wikitext","wikitext-2-raw-v1",split="validation"))
    val = batches(tok(val_text, return_tensors="pt").input_ids,2)
    test_sets = {"w2": batches(w2.input_ids,32), "c4": batches(c4.input_ids,32)}
    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.float16, local_files_only=True,
                     low_cpu_mem_usage=True).to(DEVICE).eval()
    model.config.use_cache = False
    codes, perms, deployed, reload_gate = p1.load_compact_state_and_codes(
        model, Path(paths["path"]), Path(paths["fp_qk_path"]), manifest["coverage"]["modules"])
    del deployed
    zero_val = nll(model,val)
    hold0 = {name:nll(model,seq) for name,seq in test_sets.items()}
    fit_results = []
    for fit_index in fit_indices:
        fit = calibration[fit_index][0]
        if fingerprint(fit) != manifest["data"]["sample_sha256"][fit_index]:
            raise RuntimeError(f"fit index {fit_index} does not match P0")
        output = args.out / f"fit{fit_index}" if args.language_only else args.out
        endpoints, patches, profile, zero_fit = score_language(
            model, codes, perms, fit, val, test_sets, zero_val, hold0, paths["sha256"], output, fit_index)
        if args.language_only:
            result = {"fit_idx":fit_index,"profile":profile,"reload_gate":reload_gate,
                      "q0_losses":{"fit":zero_fit,"selection":zero_val,**hold0},"endpoints":endpoints}
            downstream.write_json(output/"analysis.json", result)
            fit_results.append(result)
    if args.language_only:
        downstream.write_json(args.out/"analysis.json", {"status":"complete","frozen_pt2_sha256":paths["sha256"],
                              "holdout_samples_per_corpus":32,"fits":fit_results})
        return
    downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model,tokenizer=tok,batch_size=8,max_length=2048,add_bos_token=False)
    baseline,hash0 = score_tasks(lm_eval,lm,args.out,"q0")
    downstream_rows = {}
    selected = {}
    for row in endpoints:
        if row["budget"] != 32:
            continue
        method = row["method"]
        sparse,_ = prepare_actions(model,codes,perms,patches[row["endpoint"]],32,method,paths["sha256"])
        apply(sparse,True)
        try:
            scores,checksum = score_tasks(lm_eval,lm,args.out,row["endpoint"])
        finally:
            apply(sparse,False)
        selected[method] = scores
        downstream_rows[method] = {
            **contrast.paired_contrast([scores],[baseline],TASKS,np.random.default_rng(SEED)),
            "samples_sha256":checksum}
        downstream.write_json(args.out/"partial_downstream.json",downstream_rows)
        print(f"Llama downstream scored {method}",flush=True)
    paired = {f"{method}-group":contrast.paired_contrast([scores],[selected["group"]],TASKS,
                                                        np.random.default_rng(SEED))
              for method,scores in selected.items() if method != "group"}
    out = {"status":"complete","fit_idx":fit_index,"reload_gate":reload_gate,"q0_health":gate,
           "frozen_pt2_sha256":paths["sha256"],"profile":profile,
           "q0_losses":{"fit":zero_fit,"selection":zero_val,**hold0},
           "holdout_scope":{"samples_w2":32,"samples_c4":32,"seq_len":2048},
           "q0_downstream":{t:float(np.mean(list(s.values()))) for t,s in baseline.items()},
           "sample_counts":{t:len(v) for t,v in baseline.items()},"q0_samples_sha256":hash0,
           "endpoints":endpoints,"downstream_vs_q0":downstream_rows,"downstream_vs_group":paired}
    downstream.write_json(args.out/"analysis.json",out)


if __name__ == "__main__":
    main()
