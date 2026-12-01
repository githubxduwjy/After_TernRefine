#!/usr/bin/env python3
"""E08: measure frozen QGP candidates at finite steps without a new backward."""
import argparse
import importlib
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.func import functional_call
from transformers import AutoModelForCausalLM

import cegsp_rq1_llama_pt2_replication as orig
import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e02_downstream_opt350m as downstream

FIT = 17
SEED = 20261127
STEPS = (-0.01, 0.01, 0.1, 0.25, 0.5, 1.0)
DIRECTIONS = ("addition", "removal")
RANK_BANDS = ((1,8), (9,64), (65,256))
PER_CELL = 4
DEVICE = torch.device("cuda:0")


class LayerwiseFP32:
    """Measure the same frozen model with FP32 transient weights."""
    def __init__(self, model, sequence):
        self.model = model
        self.seq = sequence.to(DEVICE)
        self.decoder = model.model
        self.pos = torch.arange(self.seq.shape[1]-1, device=DEVICE)
        self.pos_ids = self.pos.unsqueeze(0)
        self.prefix = []
        h = self.decoder.embed_tokens(self.seq[:, :-1]).float()
        self.rotary = self.decoder.rotary_emb(h, self.pos_ids)
        self.mask = self.decoder._update_causal_mask(None,h,self.pos,None,False)
        self.head = model.lm_head.weight.detach().float()
        self.norm = {key:p.detach().float() for key,p in self.decoder.norm.named_parameters()}
        for layer in self.decoder.layers:
            self.prefix.append(h)
            h = self.forward_layer(layer, h, (), 0.)
        self.baseline = self.loss(h)

    def forward_layer(self, layer, hidden, edits, t):
        weights = {key:p.detach().float() for key,p in layer.named_parameters()}
        for r in edits:
            dest = weights["self_attn." + r["proj"] + "_proj.weight"]
            dest[r["row"],r["column"]] = r["v0"] + t*r["step"]
        out = functional_call(layer, weights, (hidden,), {
            "attention_mask": self.mask, "position_ids": self.pos_ids,
            "past_key_value": None, "output_attentions": False, "use_cache": False,
            "cache_position": self.pos, "position_embeddings": self.rotary,
        }, strict=False)
        return out if isinstance(out,torch.Tensor) else out[0]

    def loss(self, hidden):
        hidden = functional_call(self.decoder.norm,self.norm,(hidden,))
        targets = self.seq[:,1:]
        total = 0.
        for i in range(0, hidden.shape[1], 256):
            logits = F.linear(hidden[:,i:i+256],self.head).double()
            gt = targets[:,i:i+256]
            x = logits.gather(-1,gt.unsqueeze(-1)).squeeze(-1)
            total += float((torch.logsumexp(logits,dim=-1)-x).sum())
        return total/targets.numel()

    def nll(self, edits=(), t=0.):
        changed = {}
        for r in edits:
            changed.setdefault(r["layer"],[]).append(r)
        start = min(changed,default=0)
        h = self.prefix[start]
        for i in range(start,len(self.decoder.layers)):
            h = self.forward_layer(self.decoder.layers[i], h, changed.get(i,()),t)
        return self.loss(h)


def decode(action, model,codes,perms):
    layer,proj,row,col,old,new,score=action
    block,j=divmod(col,128)
    code=codes[layer][proj]
    column=int(perms[layer][proj][col])
    scale=float(code.alpha[row,block,0])
    mu=code.mu[row,block,0]
    v0,v1=(mu+code.alpha[row,block,0]*torch.tensor([old,new])).to(torch.float16).tolist()
    w=orig.p7.target_qk(model,layer)[proj].module.weight
    if (int(code.T[row,block,j])!=old or not bool(code.valid[row,block,j]) or
            (old==0)==(new==0) or new not in (-1,0,1) or
            not math.isfinite(score) or scale <= 0 or v0==v1 or float(w[row,column])!=v0):
        raise RuntimeError(f"invalid or misplaced candidate at {layer}/{proj}:{row},{column}")
    if new and new != (1 if code.fp_padded[row,block,j]>=mu else -1):
        raise RuntimeError("frozen side sign mismatch")
    delta=v1-v0
    return {"layer":layer,"proj":proj,"row":row,"column":column,
            "permuted_column":col,"old":old,"new":new,"qgp":float(score),
            "alpha":scale,"v0":v0,"v1":v1,"step":delta,
            "predicted_slope":-float(score)*delta/(scale*(new-old)),
            "native_t001_zero":torch.tensor(v0+0.01*delta,dtype=torch.float16).item()==v0}


def ranked_pool(cache,model,codes,perms):
    rank_pool={d:[] for d in DIRECTIONS}
    with np.load(cache,allow_pickle=False) as npz:
        for layer,mods in codes.items():
            n_q=math.prod(mods["q"].T.shape[:2])
            scores=npz[f"L{layer}_score"]
            indices=npz[f"L{layer}_index"]
            alpha2=npz[f"L{layer}_alpha2"]
            for d,off in zip(DIRECTIONS,(0,2)):
                flat=scores[:,off:off+2].reshape(-1)
                for rank,idx in enumerate(orig.stable_top(flat,256),1):
                    g,slot=divmod(int(idx),2)
                    slot+=off
                    p,local=("q",g) if g<n_q else ("k",g-n_q)
                    code=mods[p]
                    row,block=divmod(local,code.T.shape[1])
                    j=int(indices[g,slot])
                    old=int(code.T[row,block,j])
                    n=(1 if code.fp_padded[row,block,j]>=code.mu[row,block,0] else -1) if off==0 else 0
                    score=float(scores[g,slot])
                    alpha=float(code.alpha[row,block,0])
                    if not math.isclose(float(alpha2[g]),alpha*alpha,rel_tol=1e-12):
                        raise RuntimeError("cache scale disagrees with the reloaded codebook")
                    if score>0 and math.isfinite(score):
                        rank_pool[d].append((rank,alpha,(layer,p,row,128*block+j,old,n,score)))
    return rank_pool


def choose(pool):
    rng=np.random.default_rng(SEED)
    selected=[]
    for d in DIRECTIONS:
        for low,high in RANK_BANDS:
            band=[r for r in pool[d] if low<=r[0]<=high]
            med=float(np.median([r[1] for r in band]))
            for scale_band in ("low","high"):
                x=[r for r in band if (r[1]<=med)==(scale_band=="low")]
                chosen=[]
                used=set()
                for i in rng.permutation(len(x)):
                    rank,alpha,a=x[int(i)]
                    if a[0] not in used:
                        chosen.append((rank,a))
                        used.add(a[0])
                    if len(chosen)==PER_CELL:
                        break
                if len(chosen)!=PER_CELL:
                    raise RuntimeError("not enough eligible layers in the registered stratum")
                selected.extend((d,f"{low}-{high}",scale_band,med,r,a) for r,a in chosen)
    return selected


@torch.no_grad()
def native(model, fit, rows=()):
    writes=[]
    for r in rows:
        w=orig.p7.target_qk(model,r["layer"])[r["proj"]].module.weight
        coeff=w[r["row"],r["column"]]
        if float(coeff)!=r["v0"]:
            raise RuntimeError("native replay seed drift")
        writes.append((coeff,r["v0"],r["v1"]))
    for w,old,new in writes:
        w.fill_(new)
    try:
        return orig.nll(model,[fit])
    finally:
        for w,old,new in writes:
            w.fill_(old)


def classify(trajectory,tol):
    steps=[0.,*(trajectory[str(t)] for t in STEPS if t>0)]
    near=next((x for x in steps[1:3] if abs(x)>tol),None)
    end=steps[-1]
    if near is None:
        return "U"
    if near>0:
        return "D"
    if abs(end)<=tol:
        return "U"
    if end>0:
        return "C"
    return "A" if all(b-a<=tol for a,b in zip(steps,steps[1:])) else "B"


def coord(r):
    return r["layer"],r["proj"],r["row"],r["column"]


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    for key in ("prep","repl","out"):
        ap.add_argument("--"+key,type=Path,required=True)
    args=ap.parse_args()
    start=time.time()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    frozen=orig.e06.read(args.prep/"q0"/"FULL_PT2_Q0_AUDIT.json")
    health=orig.e06.read(args.prep/"q0"/"RQ1_Q0_HEALTH.json")
    ref=orig.e06.read(args.repl/"analysis.json")
    source=orig.e06.read(args.repl/"gradient_candidate_manifest.json")
    if not health["mechanism_replication_gate"] or ref["status"]!="complete" or ref["fit_idx"]!=FIT:
        raise RuntimeError("source model/fit does not match the registered experiment")
    paths=frozen["checkpoint"]
    cfg=frozen["config"]
    if paths["sha256"]!=source["q0_sha256"] or paths["sha256"]!=ref["frozen_pt2_sha256"]:
        raise RuntimeError("checkpoint fingerprint disagrees across sources")
    for field,where in (("sha256","path"),("fp_qk_sha256","fp_qk_path")):
        if common.sha256_file(Path(paths[where]))!=paths[field]:
            raise RuntimeError("source checkpoint changed")
    candidate=args.repl/"gradient_candidate_table.npz"
    if common.sha256_file(candidate)!=source["cache_sha256"]:
        raise RuntimeError("candidate cache fingerprint mismatch")
    sys.path.insert(0,cfg["pt2_root"])
    data=importlib.import_module("pt2_llm.data")
    data.DATA_ROOT=cfg["pt2_data_root"]
    calibr,_=data.get_loaders("wikitext2",nsamples=128,seed=cfg["seed"],seqlen=2048,model=cfg["model"])
    fit=calibr[FIT][0]
    if not orig.fingerprint(fit)==source["fit_sha256"]==frozen["data"]["sample_sha256"][FIT]:
        raise RuntimeError("fit data fingerprint mismatch")
    model=AutoModelForCausalLM.from_pretrained(cfg["model"],torch_dtype=torch.float16,local_files_only=True,
                low_cpu_mem_usage=True).to(DEVICE).eval()
    model.config.use_cache=False
    if model.config._attn_implementation!="sdpa":
        raise RuntimeError("FP32 protocol requires the registered Llama SDPA")
    codes,perms,deployed,reload=orig.p1.load_compact_state_and_codes(
        model,Path(paths["path"]),Path(paths["fp_qk_path"]),frozen["coverage"]["modules"])
    del deployed
    print("E08 reloaded 224/224 deployed PT2 weights; preparing sample",flush=True)
    picked=choose(ranked_pool(candidate,model,codes,perms))
    rows=[{"direction":d,"rank_band":b,"scale_band":s,"alpha_median":med,"rank":r,
            **decode(a,model,codes,perms)} for d,b,s,med,r,a in picked]
    if len(rows)!=48 or len({coord(r) for r in rows})!=48:
        raise RuntimeError("wrong frozen single-edit sample size")
    patches=orig.e06.read(args.repl/"frozen_patches.json")
    bulk={}
    for d in DIRECTIONS:
        act=patches[f"{d}_b8"]
        _, meta=orig.prepare_actions(model,codes,perms,act,8,d,paths["sha256"])
        ref_meta=next(r for r in ref["endpoints"] if r["method"]==d and r["budget"]==8)
        if meta["state_id"]!=ref_meta["state_id"]:
            raise RuntimeError("bulk state identifier differs from past E08 source")
        bulk[d]=[decode(a,model,codes,perms) for a in act]
        head={coord(r) for r in rows if r["direction"]==d and r["rank_band"]=="1-8"}
        if not head.issubset({coord(r) for r in bulk[d]}):
            raise RuntimeError("head candidates not present in the frozen B=8 patch")
    del codes,perms
    downstream.write_json(args.out/"sample_manifest.json",{"rows":rows,"seed":SEED,"reload":reload,
         "candidate_sha256":source["cache_sha256"],"fit_sha256":source["fit_sha256"],
         "q0_sha256":source["q0_sha256"],"scope":"fit17_only","torch":str(torch.__version__),
         "runner_sha256":common.sha256_file(Path(__file__))})
    torch.cuda.reset_peak_memory_stats()
    native0=[native(model,fit) for _ in range(3)]
    if abs(native0[0]-source["profile"]["fit_ce"])>2e-5:
        raise RuntimeError("native Q0 NLL does not match the gradient evaluation record")
    evaluator=LayerwiseFP32(model,fit)
    base=[evaluator.baseline,evaluator.nll(),evaluator.nll()]
    tol=max(2e-7,8*(max(base)-min(base)))
    ntol=max(2e-7,8*(max(native0)-min(native0)))
    print(f"E08 frozen 48 singles. FP32 Q0 {base}; FP16 Q0 {native0}; tolerance {tol}",flush=True)
    for i,r in enumerate(rows,1):
        # Replay the t=0 suffix from the edited layer as a paired control.
        local_base=evaluator.nll([r],0.)
        if abs(local_base-base[0])>tol:
            raise RuntimeError("cached prefix has a numerically different t=0 result")
        curve={str(t):evaluator.nll([r],t)-local_base for t in STEPS}
        slope=(curve["0.01"]-curve["-0.01"])/0.02
        row_class=classify(curve,tol)
        r.update(curve=curve,fd_slope=slope,classification=row_class,
                 native_delta_nll=native(model,fit,[r])-native0[0],
                 suffix_baseline=local_base)
        if i%4==0:
            downstream.write_json(args.out/"partial.json",rows[:i])
            print(f"E08 singles {i}/48; classes {dict(Counter(x['classification'] for x in rows[:i]))}",flush=True)
    combos=[]
    for d in DIRECTIONS:
        head=sorted([r for r in rows if r["rank_band"]=="1-8" and r["direction"]==d],
                    key=lambda r:(-r["qgp"],coord(r)))
        for n in (2,4,8):
            selected=head[:n]
            observed=evaluator.nll(selected,1.)-evaluator.nll(selected,0.)
            expected=math.fsum(r["curve"]["1.0"] for r in selected)
            combos.append({"direction":d,"total_coordinates":n,"observed_delta":observed,
                 "sum_single_deltas":expected,"nonadditive_residual":observed-expected,
                 "native_delta_nll":native(model,fit,selected)-native0[0],
                 "sum_native_singles":math.fsum(r["native_delta_nll"] for r in selected),
                 "members":[coord(r) for r in selected]})
    bulk_result={}
    for d,items in bulk.items():
        f32=evaluator.nll(items,1.)-evaluator.nll(items,0.)
        f16=native(model,fit,items)-native0[0]
        old_fit_delta=next(r["fit_delta"] for r in ref["endpoints"] if r["method"]==d and r["budget"]==8)
        if abs(f16-old_fit_delta)>2e-5:
            raise RuntimeError("native bulk replay disagrees with the frozen source")
        bulk_result[d]={"total_coordinates":len(items),"fp32_delta_nll":f32,
             "native_delta_nll":f16,"cached_native_delta_nll":old_fit_delta}
    final=evaluator.nll()
    native_final=native(model,fit)
    if abs(final-base[0])>tol or abs(native_final-native0[0])>ntol:
        raise RuntimeError("Q0 restoration or numerical repeat fails")
    downstream.write_json(args.out/"analysis.json",{"status":"complete","fit":FIT,
        "grad_calls":0,"sample_count":48,"q0_repeats_fp32":[*base,final],
        "q0_repeats_fp16":[*native0,native_final],"tol_fp32":tol,"tol_fp16":ntol,
        "rows":rows,"combos":combos,"bulk":bulk_result,
        "elapsed_sec":time.time()-start,"peak_alloc_gib":torch.cuda.max_memory_allocated()/2**30})
    print("E08 success, 48 singles plus controlled combinations",flush=True)


if __name__=="__main__":
    main()
