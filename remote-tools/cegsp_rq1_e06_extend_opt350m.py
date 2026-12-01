#!/usr/bin/env python3
"""Frozen E06 downstream extensions and a validation-only candidate baseline."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import analyze_rq1_e05_budget_curves_opt350m as e05a
import analyze_rq1_qdr_opt350m as contrast
import cegsp_rq1_e01_occupancy_opt350m as e01
import cegsp_rq1_e02_downstream_opt350m as downstream
import cegsp_rq1_e05_budget_curves_opt350m as e05
import cegsp_rq1_e06_energy_opt350m as e06
import cegsp_q2_equal_budget_opt350m_a100 as common

FITS = (0, 17, 33)
METHODS = ("group", "layer", "free", "addition")
BUDGETS = (8, 64)
SEED = 20261126


def copy_existing(source, target, key):
    from shutil import copy2
    result_path = source / key / "lm_eval_result.json"
    samples_path = source / key / "lm_eval_samples.jsonl.gz"
    record = e06.read(result_path)
    if record["status"] != "complete" or common.sha256_file(samples_path) != record["samples_sha256"]:
        raise RuntimeError(f"bad frozen E06 downstream source: {key}")
    out_dir = target / key
    out_dir.mkdir(parents=True, exist_ok=True)
    for src in (result_path, samples_path):
        copy2(src, out_dir / src.name)


def read_scores(run, key):
    folder = run / "states" / key
    result = e06.read(folder / "lm_eval_result.json")
    file = folder / "lm_eval_samples.jsonl.gz"
    if result["samples_sha256"] != common.sha256_file(file):
        raise RuntimeError(f"samples file changed: {key}")
    if key != "bf16_reference" and result["state_info"]["state_sha256"] != key:
        raise RuntimeError(f"actual downstream state differs: {key}")
    config = result["protocol"]
    if not (config["full_split"] and config["num_fewshot"] == 0 and config["batch_size"] == 8
            and config["max_length"] == 2048 and config.get("version", config.get("evaluator_version")) == "0.4.9"):
        raise RuntimeError(f"unexpected downstream configuration: {key}")
    data = e05a.load_samples(file, result["endpoint"])
    for task, scores in data.items():
        if abs(np.mean(list(scores.values())) - e05a.aggregate(result, task)) > 1e-9:
            raise RuntimeError(f"harness aggregate mismatch: {key}/{task}")
    return data


def analyze(out, rows, chosen, manifest):
    states = {key: read_scores(out, key) for key in manifest["scored"]}
    baseline, fp = (states[k] for k in (manifest["q0"], "bf16_reference"))
    for data in states.values():
        if any(sample.keys() != baseline[t].keys() for t, sample in data.items()):
            raise RuntimeError("document IDs do not align")
    def pair(left, right):
        return contrast.paired_contrast(left, right, e05a.TASKS, np.random.default_rng(SEED))
    anchor = pair([fp]*3, [baseline]*3)
    groups = {(r["fit"], r["method"], r["budget"]): states[r["state_sha256"]]
              for r in rows if r["budget"] in BUDGETS}
    data = {}
    for b in BUDGETS:
        methods = {m: [groups[f, m, b] for f in FITS] for m in METHODS}
        data[str(b)] = {
            "vs_q0": {m: pair(states_, [baseline]*3) for m, states_ in methods.items()},
            "group_vs": {m: pair(methods["group"], methods[m]) for m in METHODS if m != "group"},
        }
    adapt = pair([states[r["state_sha256"]] for r in chosen], [baseline]*3)
    output = {"bf16_minus_q0": anchor, "budgets": data, "adaptive": adapt, "chosen": chosen,
              "endpoints": rows, "sample_counts": {t: len(baseline[t]) for t in baseline}, "manifest": manifest}
    downstream.write_json(out / "analysis.json", output)
    report = ["# E06 下游预算补全与自适应候选基线", "",
              "四任务等权宏平均，以百分点表示。配对区间条件于三个固定校准窗口。", "",
              "| 预算/层 | 方法 | 相对 Q0 [95% CI] | BF16 差距恢复 | HellaSwag | PIQA | ARC-Easy | WinoGrande |",
              "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for budget, block in data.items():
        for method, x in block["vs_q0"].items():
            fraction = 100*x["macro_delta_pp"]/anchor["macro_delta_pp"]
            tasks = " | ".join(f"{x['per_task_delta_pp'][t]:+.2f}" for t in e05a.TASKS)
            report.append(f"| {budget} | {method} | {contrast.fmt_ci(x)} | {fraction:.1f}% | {tasks} |")
    report += ["", "| 预算/层 | 直接对照 | Group − 对照 [95% CI] | 拟合窗口 0 / 17 / 33 |", "|---:|---|---:|---:|"]
    for budget, block in data.items():
        for method, x in block["group_vs"].items():
            fits = " / ".join(f"{v:+.2f}" for v in x["per_fit_macro_delta_pp"])
            report.append(f"| {budget} | {method} | {contrast.fmt_ci(x)} | {fits} |")
    report += ["", f"B=32 的简单自适应候选为 {', '.join(str(r['fit'])+'='+r['method'] for r in chosen)}。"
               f"宏平均相对 Q0 为 {contrast.fmt_ci(adapt)} pp。", "",
               "候选由独立通用文本选择 NLL 决定。"]
    (out / "analysis.md").write_text("\n".join(report) + "\n")


def main():
    p = argparse.ArgumentParser()
    for name in ("e01", "e02", "e05", "e06", "out"):
        p.add_argument("--"+name, type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(SEED)
    device = torch.device("cuda:0")
    frozen = e06.read(args.e01 / "result.json")
    prior = e06.read(args.e06 / "manifest.json")
    if prior["status"] != "complete" or prior["b_patch_sha256"] != common.sha256_file(args.e06 / "intervention_patches.json"):
        raise RuntimeError("E06 artifact failed its hash gate")
    rows = e06.read(args.e06 / "interventions.json")
    patches = e06.read(args.e06 / "intervention_patches.json")
    grid = {(r["fit"], r["method"], r["budget"]): r for r in rows}
    reusable = e06.reuse_index(args.e05, args.e02, frozen)
    model_name = frozen["config"]["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True, use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16,
                 local_files_only=True, low_cpu_mem_usage=True).to(device).eval()
    model.config.use_cache = False
    weights = common.snapshot_qk(model, list(range(24)))
    codes = {l: {p: common.make_affine_code(w, 128, .75) for p, w in mods.items()} for l, mods in weights.items()}
    del weights
    q0 = common.state_hash(codes)
    if q0 != frozen["q0_state_sha256"] or q0 != prior["q0"]:
        raise RuntimeError("unexpected baseline Q0")
    common.apply_affine_patch(model, codes)
    if e01.sha256_qweights(common.snapshot_qk(model, list(codes))) != frozen["q0_deployed_weight_sha256"]:
        raise RuntimeError("deployed baseline does not match E01")
    val = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    tokens = tokenizer(common.joined_text(val), add_special_tokens=False, return_tensors="pt").input_ids[0]
    selection = e01.sequence_batches(tokens, 0, 32, 16, 128, "frozen E01 selection")
    if e01.sha256_tensor(torch.cat(selection).flatten()) != frozen["data"]["selection_token_ids_sha256"]:
        raise RuntimeError("selection data mismatch")
    loss0 = common.evaluate_nll(model, selection, device)
    occupancy = {(l, p): (code.T.abs().sum(-1).numpy(), code.alpha[..., 0].double().square().numpy())
                 for l, mods in codes.items() for p, code in mods.items()}
    named = []
    chosen = []
    for f in FITS:
        cache = args.e06 / f"fit{f}_candidate_cache.npz"
        timing = next(item for item in prior["timings"] if item["fit"] == f)
        if common.sha256_file(cache) != timing["candidate_cache_sha256"]:
            raise RuntimeError("E06 cached candidates differ from manifest")
        with np.load(cache, allow_pickle=False) as loaded:
            tables = {}
            for l in codes:
                scores = loaded[f"L{l}_scores"]
                scores[:, 2:] = -np.inf
                tables[l] = scores, *(loaded[f"L{l}_{key}"] for key in ("indices", "k", "alpha2"))
        for b in (8, 32, 64):
            actions, _ = e06.choose_actions(codes, tables, "free", b)
            states, info, groups = e06.build_patch(codes, occupancy, actions, b)
            if info["changed"] != 24*b or info["removals"] != 0 or max(g[-2]+g[-1] for g in groups) > 2:
                raise RuntimeError("Addition-only lost its matched-budget contract")
            name = f"fit{f}_addition_b{b}"
            patches[name] = actions
            common.apply_affine_patch(model, codes, states)
            grid[f, "addition", b] = {"endpoint": name, "fit": f, "method": "addition", "budget": b, **info,
                                       "selection_delta": common.evaluate_nll(model, selection, device) - loss0}
            if b in BUDGETS:
                named.extend(grid[f, m, b] for m in METHODS)
        pool = [{"endpoint": "q0", "state_sha256": q0, "fit": f, "method": "q0", "selection_delta": 0.0}]
        pool.extend(grid[f, m, 32] for m in ("addition", "free", "group"))
        chosen.append(min(pool, key=lambda r: r["selection_delta"]))
    planned = {r["state_sha256"]: r for r in [*named, *chosen] if r["state_sha256"] != q0}
    downstream.write_json(out / "frozen_endpoints.json", {"rows": named, "chosen": chosen,
                          "addition_b32_candidates": [grid[f, "addition", 32] for f in FITS]})
    downstream.write_json(out / "frozen_patches.json", {r["endpoint"]: patches[r["endpoint"]] for r in planned.values()})
    manifest = {"status": "running", "q0": q0, "new_backwards": 0, "planned": list(planned),
                "scored": {}, "source_e06": common.sha256_file(args.e06 / "manifest.json"),
                "source_sha256": common.sha256_file(Path(__file__))}
    downstream.write_json(out / "manifest.json", manifest)
    print(f"Frozen {len(named)} logical endpoints plus adaptive choices, {len(planned)} distinct edited states. "
          f"New harness evaluations {sum(k not in reusable and k not in prior['evaluations'] for k in planned)}.", flush=True)
    downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8, max_length=2048, add_bos_token=False)
    for key in ("bf16_reference", q0, *planned):
        state_dir = out / "states" / key
        if (state_dir / "lm_eval_result.json").exists() and (state_dir / "lm_eval_samples.jsonl.gz").exists():
            read_scores(out, key)
            source = "existing"
        elif key in prior["evaluations"]:
            copy_existing(args.e06 / "states", out / "states", key)
            source = "e06"
        elif key in reusable or key == "bf16_reference":
            e06.reuse_sample(args.e05, args.e02, reusable[None if key == "bf16_reference" else key], out, key)
            source = "e05"
        else:
            row = planned[key]
            states, info, _ = e06.build_patch(codes, occupancy, patches[row["endpoint"]], row["budget"])
            if info["state_sha256"] != key:
                raise RuntimeError("reconstructed state does not match planned")
            e05.eval_new_state(lm_eval, lm, model, codes, states, info, state_dir, key, device,
                               SimpleNamespace(seed=SEED, batch_size=8, max_length=2048))
            source = "new"
        manifest["scored"][key] = source
        downstream.write_json(out / "manifest.json", manifest)
        print(f"E06X scored {key[:16]} source={source}", flush=True)
    manifest["status"] = "complete"
    analyze(out, named, chosen, manifest)
    downstream.write_json(out / "manifest.json", manifest)


if __name__ == "__main__":
    main()
