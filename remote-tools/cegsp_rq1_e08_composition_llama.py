#!/usr/bin/env python3
"""Exact additive decomposition for the pre-existing failing removal patch."""
import argparse
import importlib
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import cegsp_rq1_e08_finite_step_llama as e08
from cegsp_rq1_e08_finite_step_llama import orig, common, downstream


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ("prep","repl","e08","out"):
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    torch.set_num_threads(6)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32=False
    frozen=orig.e06.read(a.prep/"q0"/"FULL_PT2_Q0_AUDIT.json")
    ref=orig.e06.read(a.repl/"analysis.json")
    trial=orig.e06.read(a.e08/"analysis.json")
    source=orig.e06.read(a.e08/"sample_manifest.json")
    if trial["status"]!="complete" or trial["fit"]!=17 or trial["bulk"]["removal"]["fp32_delta_nll"]<=0:
        raise RuntimeError("source is not the registered failing E08 patch")
    paths=frozen["checkpoint"]
    cfg=frozen["config"]
    if not paths["sha256"]==ref["frozen_pt2_sha256"]==source["q0_sha256"]:
        raise RuntimeError("Q0 does not match the prior results")
    for f,where in (("sha256","path"),("fp_qk_sha256","fp_qk_path")):
        if common.sha256_file(Path(paths[where])) != paths[f]:
            raise RuntimeError("source PT2 weights differ")
    sys.path.insert(0,cfg["pt2_root"])
    d=importlib.import_module("pt2_llm.data")
    d.DATA_ROOT=cfg["pt2_data_root"]
    cal,_=d.get_loaders("wikitext2",nsamples=128,seed=cfg["seed"],seqlen=2048,model=cfg["model"])
    fit=cal[17][0]
    if not orig.fingerprint(fit)==source["fit_sha256"]==frozen["data"]["sample_sha256"][17]:
        raise RuntimeError("fitting tokens differ")
    model=AutoModelForCausalLM.from_pretrained(cfg["model"],torch_dtype=torch.float16,local_files_only=True,
                low_cpu_mem_usage=True).to(e08.DEVICE).eval()
    model.config.use_cache=False
    codes,perms,deployed,reload=orig.p1.load_compact_state_and_codes(
        model,Path(paths["path"]),Path(paths["fp_qk_path"]),frozen["coverage"]["modules"])
    del deployed
    act=orig.e06.read(a.repl/"frozen_patches.json")["removal_b8"]
    _,state=orig.prepare_actions(model,codes,perms,act,8,"removal",paths["sha256"])
    past=next(x for x in ref["endpoints"] if x["budget"]==8 and x["method"]=="removal")
    if state["state_id"]!=past["state_id"]:
        raise RuntimeError("frozen patch differs from original score")
    rows=[e08.decode(r,model,codes,perms) for r in act]
    if len(rows)!=256 or len({e08.coord(r) for r in rows})!=256:
        raise RuntimeError("patch accounting mismatch")
    del codes,perms
    reuse={e08.coord(r):r for r in trial["rows"] if r["direction"]=="removal"}
    downstream.write_json(a.out/"manifest.json",{"patch":state,"q0":source["q0_sha256"],"fit":source["fit_sha256"],
         "reload":reload,"coordinates":rows,"backward_calls":0})
    runner=e08.LayerwiseFP32(model,fit)
    base=runner.baseline
    tol=trial["tol_fp32"]
    if abs(base-trial["q0_repeats_fp32"][0])>tol or abs(runner.nll()-base)>tol:
        raise RuntimeError("E08 baseline repeat changed")
    print("E08 composition: exact frozen 256-edit patch reloaded",flush=True)
    groups=defaultdict(list)
    for r in rows:
        groups[r["layer"]].append(r)
    layer_stats=[]
    reused=0
    for l,items in sorted(groups.items()):
        local0=runner.nll(items,0.)
        if abs(local0-base)>tol:
            raise RuntimeError("layer-local baseline changed")
        for r in items:
            old=reuse.get(e08.coord(r))
            if old is None:
                r["single"]=runner.nll([r],1.)-local0
            else:
                if old["v0"]!=r["v0"] or old["v1"]!=r["v1"]:
                    raise RuntimeError("cached single transition differs")
                r["single"]=old["curve"]["1.0"]
                reused+=1
        observed=runner.nll(items,1.)-local0
        summed=math.fsum(r["single"] for r in items)
        layer_stats.append({"layer":l,"actual_delta":observed,"single_sum":summed,"within_layer":observed-summed})
        downstream.write_json(a.out/"partial.json",{"layers":layer_stats,"singles":[r for r in rows if "single" in r]})
        if len(layer_stats)%4==0:
            print(f"E08 composition {len(layer_stats)}/32 layers, {8*len(layer_stats)} singles",flush=True)
    fractions=[]
    for b in (1,2,4,8):
        patch=[x for items in groups.values() for x in sorted(items,key=lambda r:(-r["qgp"],e08.coord(r)))[:b]]
        delta=runner.nll(patch,1.)-runner.nll(patch,0.)
        single=math.fsum(r["single"] for r in patch)
        fractions.append({"b":b,"coordinates":len(patch),"actual_delta":delta,"sum_single_delta":single,
             "nonadditivity":delta-single,"forecast_delta":math.fsum(r["predicted_slope"] for r in patch)})
    total=fractions[-1]["actual_delta"]
    sum_ind=fractions[-1]["sum_single_delta"]
    sum_layer=math.fsum(r["actual_delta"] for r in layer_stats)
    if abs(total-trial["bulk"]["removal"]["fp32_delta_nll"])>tol or abs(runner.nll()-base)>tol:
        raise RuntimeError("original bulk result or baseline not reproduced")
    downstream.write_json(a.out/"analysis.json",{"status":"complete","fit":17,"n":len(rows),"reused_singles":reused,
       "harmful_singles":sum(r["single"]>tol for r in rows),"beneficial_singles":sum(r["single"] < -tol for r in rows),
       "tolerance":tol,"actual_delta":total,"sum_single_delta":sum_ind,"within_layers":sum_layer-sum_ind,
       "across_layers":total-sum_layer,"sum_layer_delta":sum_layer,"rows":rows,"layer_stats":layer_stats,"prefixes":fractions,
       "backward_calls":0,"elapsed_sec":time.monotonic()-start,
       "peak_alloc_gib":torch.cuda.max_memory_allocated()/2**30})
    print("E08 composition complete",flush=True)


if __name__=="__main__":
    main()
