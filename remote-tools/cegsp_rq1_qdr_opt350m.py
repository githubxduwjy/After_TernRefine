#!/usr/bin/env python3
"""One-gradient QDR, CE and teacher KL on the frozen E01 OPT-350M state."""

import argparse
import gzip
import math
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_q2_equal_budget_opt350m_a100 as common
import cegsp_rq1_e01_heldout_opt350m as heldout
import cegsp_rq1_e01_occupancy_opt350m as e01
import cegsp_rq1_e02_downstream_opt350m as downstream
import cegsp_rq1_e04_evaluate_opt350m as e04
import cegsp_rq1_e04_gradient_select_opt350m as grad_utils

import json

TASKS = ("arc_challenge", "openbookqa", "sciq")
BUDGETS = (8, 16)
FITS = (0, 17, 33)
TAU = 1.0
SEED = 20261126
MODEL = "facebook/opt-350m"
METRIC = "acc_norm"
DEVICE = torch.device("cuda:0")
write_json = downstream.write_json


def separate_margin(logits, labels):
    top = logits.topk(2, dim=-1)
    scores = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    competitor = torch.where(top.indices[..., 0] == labels,
                             top.values[..., 1], top.values[..., 0])
    return scores - competitor


@torch.no_grad()
def teacher_forward(model, batch):
    logits = model(batch[:, :-1].to(DEVICE), use_cache=False).logits
    top = logits.float().topk(2, dim=-1)
    return logits.cpu(), top.indices[..., 0].cpu(), (top.values[..., 0] - top.values[..., 1]).cpu()


def get_gradient(model, codes, tokens, loss_kind, teacher=None):
    old_flags, refs = grad_utils.configure_qk_grad(model, sorted(codes))
    model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    logits = model(tokens[:, :-1].to(DEVICE), use_cache=False).logits.float()
    meta = {}
    if loss_kind == "ce":
        loss = F.cross_entropy(logits.flatten(0, 1), tokens[:, 1:].to(DEVICE).flatten())
    elif loss_kind == "kl":
        log_teacher = teacher[0].to(DEVICE).float().log_softmax(dim=-1)
        loss = F.kl_div(logits.flatten(0, 1).log_softmax(-1), log_teacher.flatten(0, 1),
                        log_target=True, reduction="batchmean")
    else:
        teacher_ids = teacher[1].to(DEVICE)
        margin = separate_margin(logits, teacher_ids)
        shortfall = teacher[2].to(DEVICE).clamp(max=TAU) - margin
        loss = shortfall.relu().mean()
        meta = {"active_fraction": float((shortfall > 0).float().mean()),
                "teacher_disagree_fraction": float((logits.argmax(-1) != teacher_ids).float().mean())}
    if not torch.isfinite(loss):
        raise RuntimeError(f"nonfinite {loss_kind} calibration objective")
    loss.backward()
    grads = grad_utils.pull_qk_grads(refs)
    peak = torch.cuda.max_memory_allocated()
    model.zero_grad(set_to_none=True)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(old_flags[name])
    torch.cuda.synchronize()
    return grads, {**meta, "loss": float(loss.detach()), "backward_calls": 1,
                   "gradient_seconds": time.perf_counter() - start, "gradient_peak_allocated": peak}


@torch.no_grad()
def predictions(model, batch):
    logits = model(batch[:, :-1].to(DEVICE), use_cache=False).logits
    return logits.argmax(-1).cpu()


def agreement(predicted, teacher, q0, labels):
    was_agree = q0 == teacher
    is_agree = predicted == teacher
    out = {}
    for label, mask in (("all", torch.ones_like(was_agree)),
                        ("teacher_correct", teacher == labels),
                        ("teacher_wrong", teacher != labels)):
        out[label] = {"n": int(mask.sum()), "q0_agree": int((mask & was_agree).sum()),
                      "agree": int((mask & is_agree).sum()),
                      "recovered": int((mask & ~was_agree & is_agree).sum()),
                      "broken": int((mask & was_agree & ~is_agree).sum()),
                      "next_token_correct": int((mask & (predicted == labels)).sum())}
    return out


def task_eval(model, lm, state_dir, endpoint):
    import lm_eval
    raw = lm_eval.simple_evaluate(model=lm, tasks=list(TASKS), num_fewshot=0,
                                 log_samples=True, bootstrap_iters=0,
                                 random_seed=SEED, numpy_random_seed=SEED,
                                 torch_random_seed=SEED, fewshot_random_seed=SEED)
    task_acc, task_counts = {}, {}
    with gzip.open(state_dir / "samples.jsonl.gz.tmp", "wt", encoding="utf-8") as out:
        for task in TASKS:
            scores = {}
            for row in raw["samples"][task]:
                sample_id = str(row["doc_id"]) + ":" + row["doc_hash"]
                score = float(row[METRIC])
                if sample_id in scores or score not in (0.0, 1.0):
                    raise RuntimeError(f"invalid sample in {endpoint}/{task}")
                scores[sample_id] = score
                out.write(json.dumps([task, sample_id, score]) + "\n")
            mean = sum(scores.values()) / len(scores)
            if abs(mean - raw["results"][task][METRIC + ",none"]) > 1e-10:
                raise RuntimeError(f"aggregate mismatch in {endpoint}/{task}")
            task_acc[task] = mean
            task_counts[task] = len(scores)
    sample_path = state_dir / "samples.jsonl.gz"
    (state_dir / "samples.jsonl.gz.tmp").replace(sample_path)
    return {"accuracy": task_acc, "sample_counts": task_counts, "task_versions": raw["versions"],
            "samples_sha256": downstream.sha256_file(sample_path)}


def main():
    argp = argparse.ArgumentParser()
    argp.add_argument("--out", type=Path, required=True)
    argp.add_argument("--e01", type=Path, required=True)
    argp.add_argument("--heldout", type=Path, required=True)
    args = argp.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(SEED)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")

    e01_result = json.loads(args.e01.read_text())
    held = json.loads(args.heldout.read_text())
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    train = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    test = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    ids = tokenizer(common.joined_text(train), add_special_tokens=False, return_tensors="pt").input_ids[0]
    fit_batches = {fit: e01.sequence_batches(ids, fit, 16, 16, 128, f"fit{fit}")[0] for fit in FITS}
    for fit, batch in fit_batches.items():
        expected = e01_result["data"]["fit_windows"][str(fit)]["token_ids_sha256"]
        if e01.sha256_tensor(batch.flatten()) != expected:
            raise RuntimeError(f"E01 fitting token hash mismatch for offset {fit}")
    w2_batches, w2_meta = heldout.make_test_batches(tokenizer, heldout.joined_text(test), 16, 128)
    c4_batches, c4_meta = e04.build_c4_from_frozen_rows(
        tokenizer, args.heldout.parent / "c4_validation_rows.jsonl", 128, 16, 128,
        held["data"]["c4_validation"])
    for key, actual in (("wikitext2_test", w2_meta), ("c4_validation", c4_meta)):
        if actual["token_ids_sha256"] != held["data"][key]["token_ids_sha256"]:
            raise RuntimeError(f"E01 held-out token hash mismatch for {key}")

    start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                        low_cpu_mem_usage=True, local_files_only=True).to(DEVICE).eval()
    model.config.use_cache = False
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    layers = list(range(len(common.get_decoder_layers(model))))
    fp_weights = common.snapshot_qk(model, layers)
    codes = {layer: {key: common.make_affine_code(weight, 128, 0.75)
                     for key, weight in refs.items()} for layer, refs in fp_weights.items()}
    del fp_weights
    q0_hash = common.state_hash(codes)
    if q0_hash != e01_result["q0_state_sha256"]:
        raise RuntimeError("Q0 differs from frozen E01")

    diagnostic_batch = w2_batches[0]
    fp_diag = predictions(model, diagnostic_batch)
    teacher, teacher_times = {}, {}
    for fit, batch in fit_batches.items():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        teacher[fit] = teacher_forward(model, batch)
        torch.cuda.synchronize()
        teacher_times[fit] = {"seconds": time.perf_counter() - start,
                              "peak_allocated": torch.cuda.max_memory_allocated()}
    common.apply_affine_patch(model, codes)
    if e01.sha256_qweights(common.snapshot_qk(model, layers)) != e01_result["q0_deployed_weight_sha256"]:
        raise RuntimeError("deployed Q0 differs from E01")

    manifest = {"status": "fitting", "tasks": list(TASKS), "budget_per_layer": list(BUDGETS),
                "fit_offsets": list(FITS), "tau": TAU, "q0_sha256": q0_hash,
                "w2_token_sha256": w2_meta["token_ids_sha256"], "c4_token_sha256": c4_meta["token_ids_sha256"],
                "model_load_seconds": load_seconds, "teacher_fit": teacher_times,
                "source_sha256": common.sha256_file(Path(__file__)),
                "environment": {"torch": str(torch.__version__), "cuda": torch.version.cuda,
                                "gpu": torch.cuda.get_device_name(), "lm_eval": __import__("lm_eval").__version__}}
    write_json(args.out / "manifest.json", manifest)
    diag_q0 = predictions(model, diagnostic_batch)
    endpoints = [{"name": "q0", "method": "q0", "fit": None, "budget": 0, "state_hash": q0_hash}]
    patches = {"q0": []}
    timings = []
    for fit, batch in fit_batches.items():
        fit_teacher = teacher.pop(fit)
        for kind in ("ce", "kl", "qdr"):
            grads, timing = get_gradient(model, codes, batch, kind, fit_teacher)
            pool_start = time.perf_counter()
            pools = e01.build_group_pools(codes, grads, layers)
            timing["pool_seconds"] = time.perf_counter() - pool_start
            del grads
            methods = ("free", "addition") if kind == "ce" else ("free",)
            for method in methods:
                edit_start = time.perf_counter()
                for budget in BUDGETS:
                    actions = e01.qgp_actions(pools, method, budget)
                    if any(a["score"] <= 0 or not math.isfinite(a["score"]) for a in actions):
                        raise RuntimeError(f"insufficient positive candidates: {fit}/{kind}/{method}/{budget}")
                    counts = Counter(a["layer"] for a in actions)
                    if counts != dict.fromkeys(layers, budget):
                        raise RuntimeError("unbalanced edit count")
                    states = e01.build_states(codes, actions)
                    n_changed = common.changed_coordinates(codes, states)
                    audit = common.audit_all(codes, states)
                    if n_changed != len(actions) or audit["total_illegal_states"] or audit["max_codebook_residual"] != 0:
                        raise RuntimeError("patch failed hard ternary invariants")
                    name = f"fit{fit}_{kind}_{method}_b{budget}"
                    adds = sum(a["old"] == 0 for a in actions)
                    endpoints.append({"name": name, "fit": fit, "method": f"{kind}_{method}",
                                      "budget": budget, "state_hash": common.state_hash(codes, states),
                                      "changed": n_changed, "additions": adds,
                                      "removals": n_changed - adds, "audit": audit})
                    patches[name] = actions
                timing[f"{method}_edit_seconds"] = time.perf_counter() - edit_start
            timings.append({"fit": fit, "loss_kind": kind, **timing})
            print(f"frozen fit={fit} objective={kind} loss={timing['loss']:.5f}", flush=True)
        del fit_teacher

    write_json(args.out / "frozen_patches.json", patches)
    frozen_hash = common.sha256_file(args.out / "frozen_patches.json")
    write_json(args.out / "endpoints.json", endpoints)
    manifest.update(status="evaluating", timings=timings, frozen_patches_sha256=frozen_hash,
                    logical_endpoints=len(endpoints), completed_endpoints=[])
    write_json(args.out / "manifest.json", manifest)

    downstream.patch_lm_eval_text_only_imports()
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8, max_length=2048,
              add_bos_token=False)
    for endpoint in endpoints:
        name, state_hash = endpoint["name"], endpoint["state_hash"]
        state_dir = args.out / "states" / state_hash
        state_dir.mkdir(parents=True, exist_ok=True)
        result_file = state_dir / "result.json"
        if result_file.exists():
            prev = json.loads(result_file.read_text())
            if prev["state_hash"] != state_hash or prev["samples_sha256"] != common.sha256_file(
                    state_dir / "samples.jsonl.gz"):
                raise RuntimeError(f"state artifacts inconsistent for {name}")
        else:
            start = time.perf_counter()
            actions = patches[name]
            states = e01.build_states(codes, actions) if actions else None
            common.apply_affine_patch(model, codes, states)
            diag = agreement(predictions(model, diagnostic_batch), fp_diag, diag_q0, diagnostic_batch[:, 1:])
            w2 = common.evaluate_nll(model, w2_batches, DEVICE)
            c4 = common.evaluate_nll(model, c4_batches, DEVICE)
            scores = task_eval(model, lm, state_dir, name)
            write_json(result_file, {"state_hash": state_hash, "first_endpoint": name,
                       "w2_nll": w2, "c4_nll": c4, "agreement": diag, **scores,
                       "evaluation_seconds": time.perf_counter() - start})
            print(f"evaluated {name} W2={w2:.5f} C4={c4:.5f} {scores['accuracy']}", flush=True)
        manifest["completed_endpoints"].append(name)
        write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "manifest.json", {**manifest, "status": "complete"})


if __name__ == "__main__":
    main()
