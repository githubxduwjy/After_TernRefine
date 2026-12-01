#!/usr/bin/env python3
"""Run frozen-gradient SDC exchange, block, and edit-space controls."""
import argparse
import gzip
import importlib
import json
import math
import shutil
import sys
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_rq1_e09_projection_llama as e09
import cegsp_rq1_e01_occupancy_opt350m as opt_e01
import cegsp_rq1_e01_heldout_opt350m as opt_held
import cegsp_rq1_e04_evaluate_opt350m as opt_e04
import cegsp_rq1_e06_extend_opt350m as opt_e06x

orig = e09.orig
common = orig.common
opt_e06 = orig.e06
FIT_IDS = e09.FITS
READ, WRITE, SHA = e09.READ, e09.WRITE, e09.SHA
DEVICE = e09.DEVICE
SPACES = ("addition", "removal", "free", "cpsr")
PROGRESSIVE = ((0,), (1,), (2, 3), (4, 5, 6, 7))
FIVE = ((0,), (1,), (2,), (3,), (4, 5, 6, 7))
UNIFORM = ((0, 1), (2, 3), (4, 5), (6, 7))
INTERLEAVED = ((0, 4), (1, 5), (2, 6), (3, 7))


def load_model(name, dtype):
    tokenizer = AutoTokenizer.from_pretrained(name, use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, local_files_only=True,
                                                low_cpu_mem_usage=True).to(DEVICE).eval()
    model.config.use_cache = False
    return model, tokenizer


def load_llama(root, out):
    p = root / "RQ1-LLAMA-PT2-PREP-20261127-42143"
    r = root / "RQ1-LLAMA-PT2-REPL-20261127-42143"
    x = root / "RQ1-LLAMA-PT2-EXTRA-FITS-20261127-42143"
    old = root / "RQ1-E09-LLAMA-PT2-20261127-42143"
    anchor = READ(old / "frozen_decisions.json")
    baseline = READ(old / "analysis.json")
    audit = READ(p / "q0/FULL_PT2_Q0_AUDIT.json")
    if (not READ(p / "q0/RQ1_Q0_HEALTH.json")["mechanism_replication_gate"]
            or baseline["status"] != "complete"
            or SHA(old / "frozen_decisions.json") != baseline["language"]["decision_sha256"]):
        raise RuntimeError("incomplete Llama baseline inputs")
    paths, cfg = audit["checkpoint"], audit["config"]
    q0 = paths["sha256"]
    if q0 != anchor["q0_sha256"] or any(
        SHA(Path(paths[p])) != paths[d] for p, d in (("path", "sha256"), ("fp_qk_path", "fp_qk_sha256"))
    ):
        raise RuntimeError("Llama Q0 checkpoint mismatch")
    sys.path.insert(0, cfg["pt2_root"])
    data = importlib.import_module("pt2_llm.data")
    data.DATA_ROOT = cfg["pt2_data_root"]
    settings = dict(nsamples=128, seed=cfg["seed"], seqlen=2048, model=cfg["model"])
    cal, w2 = data.get_loaders("wikitext2", **settings)
    _, c4 = data.get_loaders("c4", **settings)
    model, tokenizer = load_model(cfg["model"], torch.float16)
    words = common.joined_text(common.load_dataset("wikitext", "wikitext-2-raw-v1", split="validation"))
    val = orig.batches(tokenizer(words, return_tensors="pt").input_ids, 2)
    held = {"w2": orig.batches(w2.input_ids, 32), "c4": orig.batches(c4.input_ids, 32)}
    if {k: [orig.fingerprint(ids) for ids in v] for k, v in {"selection": val, **held}.items()} != anchor["eval_window_sha256"]:
        raise RuntimeError("Llama eval windows differ from E09")
    codes, perms, deployed, reload = orig.p1.load_compact_state_and_codes(
        model, Path(paths["path"]), Path(paths["fp_qk_path"]), audit["coverage"]["modules"])
    del deployed
    book = e09.StateBook(model, codes, perms, q0, require_positive_scores=False)
    fits, sources = {}, {}
    for i in FIT_IDS:
        base = r if i == 17 else x / f"fit{i}"
        source = READ(base / "gradient_candidate_manifest.json")
        cache = base / "gradient_candidate_table.npz"
        fit = cal[i][0]
        if not (source["q0_sha256"] == q0 and source["profile"]["backward_calls"] == 1
                and source["fit_sha256"] == orig.fingerprint(fit) == audit["data"]["sample_sha256"][i]
                and source["cache_sha256"] == SHA(cache) == anchor["sources"][str(i)]["cache_sha256"]):
            raise RuntimeError(f"Llama cached input mismatch for fit {i}")
        fits[i], sources[i] = [fit], {"file": str(cache), **source}
    reuse = dict(baseline["downstream"]["state_files"])
    reuse[anchor["q0_state"]] = {"file": "q0_samples.jsonl.gz",
                                 "samples_sha256": baseline["downstream"]["q0_samples_sha256"]}

    def previous(tag, path):
        record = reuse.get(tag)
        if record is None:
            return
        src = old / record["file"]
        if SHA(src) != record["samples_sha256"]:
            raise RuntimeError("E09 downstream reuse checksum mismatch")
        shutil.copyfile(src, path)
        return "E09"

    reference = {"fit": {i: sources[i]["profile"]["fit_ce"] for i in FIT_IDS},
                 "selection": anchor["selection_nll_q0"], "holdout": baseline["language"]["q0_holdout"]}
    return SimpleNamespace(model=model, tokenizer=tokenizer, book=book, fits=fits, val=val, held=held,
                           sources=sources, fields=("score", "index"), score=partial(orig.nll, model),
                           data=anchor["eval_window_sha256"], previous=previous, reference=reference,
                           old_e09=anchor, reload=reload)


def load_opt(root, out):
    e01 = root / "RQ1-E01-OPT350M-20261126-42087"
    held_path = root / "RQ1-E01-HELDOUT-OPT350M-20261126-42087-r2"
    e02 = root / "RQ1-E02-OPT350M-20261126-42034/full"
    e05 = root / "RQ1-E05-OPT350M-20261126-42034"
    e06 = root / "RQ1-E06-OPT350M-20261126-42034"
    e06x = root / "RQ1-E06X-OPT350M-20261127-42143"
    audit = READ(e01 / "result.json")
    prior = READ(e06 / "manifest.json")
    held_audit = READ(held_path / "result.json")
    if (prior["status"] != "complete" or held_audit["status"] != "complete"
            or SHA(e01 / "result.json") != prior["inputs"]["e01"]
            or SHA(held_path / "result.json") != prior["inputs"]["heldout"]
            or SHA(e05 / "manifest.json") != prior["inputs"]["e05"]):
        raise RuntimeError("OPT cache manifests differ from E06")
    model, tokenizer = load_model(audit["config"]["model"], torch.bfloat16)
    windows, val, data = opt_e01.load_registered_data(tokenizer, FIT_IDS, SimpleNamespace(**audit["config"]), out)
    if data != audit["data"] or data != READ(e06 / "data_manifest.json"):
        raise RuntimeError("OPT fit/selection windows mismatch")
    test = common.load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    w2, w2_meta = opt_held.make_test_batches(tokenizer, opt_held.joined_text(test), 16, 128)
    c4, c4_meta = opt_e04.build_c4_from_frozen_rows(
        tokenizer, held_path / "c4_validation_rows.jsonl", 128, 16, 128, held_audit["data"]["c4_validation"])
    for label, meta in (("wikitext2_test", w2_meta), ("c4_validation", c4_meta)):
        if meta["token_ids_sha256"] != held_audit["data"][label]["token_ids_sha256"]:
            raise RuntimeError("OPT held-out windows mismatch")

    fp = common.snapshot_qk(model, list(range(24)))
    codes = {l: {p: common.make_affine_code(w, 128, .75) for p, w in mods.items()} for l, mods in fp.items()}
    del fp
    q0 = common.state_hash(codes)
    if q0 != audit["q0_state_sha256"] or q0 != prior["q0"]:
        raise RuntimeError("OPT ternary Q0 hash mismatch")
    common.apply_affine_patch(model, codes)
    if opt_e01.sha256_qweights(common.snapshot_qk(model, list(codes))) != audit["q0_deployed_weight_sha256"]:
        raise RuntimeError("OPT deployed Q0 differs from E01")
    perms = {l: {p: torch.arange(c.original_shape[1]) for p, c in mods.items()} for l, mods in codes.items()}
    book = e09.StateBook(model, codes, perms, q0, require_positive_scores=False)
    sources, fits = {}, {}
    for i in FIT_IDS:
        cache = e06 / f"fit{i}_candidate_cache.npz"
        source = next(row for row in prior["timings"] if row["fit"] == i)
        if source["backward_calls"] != 1 or source["candidate_cache_sha256"] != SHA(cache):
            raise RuntimeError(f"OPT candidate checksum mismatch for fit {i}")
        fits[i] = windows[str(i)]["batches"]
        sources[i] = {"file": str(cache), "fit_sha256": windows[str(i)]["token_ids_sha256"], **source}
    occupancy = {(l, p): (c.T.abs().sum(-1).numpy(), c.alpha[..., 0].double().square().numpy())
                 for l, mods in codes.items() for p, c in mods.items()}
    prior_keys = opt_e06.reuse_index(e05, e02, audit)

    def previous(tag, path):
        state = book.states[tag]
        actions = state["actions"]
        code_id = q0
        if actions:
            _, decoded, _ = opt_e06.build_patch(codes, occupancy, actions, state["changed"] // len(codes))
            code_id = decoded["state_sha256"]
        for loc in (e06x, e06):
            if (loc / "states" / code_id / "lm_eval_result.json").is_file():
                values = opt_e06x.read_scores(loc, code_id)
                source = loc.name
                break
        else:
            if code_id not in prior_keys:
                return
            target = out / "reuse_source"
            opt_e06.reuse_sample(e05, e02, prior_keys[code_id], target, code_id)
            values = opt_e06x.read_scores(target, code_id)
            source = "E05"
        with gzip.open(path, "wt") as file:
            for task in orig.TASKS:
                for doc, score in values[task].items():
                    file.write(json.dumps([task, doc, score]) + "\n")
        return source

    orig_fit = {row["fit_sequence_offset"]: row for row in audit["runs"]}
    reference = {"fit": {i: orig_fit[i]["fit_nll_at_q0"] for i in FIT_IDS},
                 "selection": orig_fit[0]["q0_selection_nll"]}
    return SimpleNamespace(model=model, tokenizer=tokenizer, book=book, fits=fits, val=val, held={"w2": w2, "c4": c4},
                           sources=sources, fields=("scores", "indices"),
                           score=partial(common.evaluate_nll, model, device=DEVICE), data=data,
                           previous=previous, reference=reference, old_e09=None,
                           reload={"q0_deployed_weight_sha256": audit["q0_deployed_weight_sha256"]})


def load_pools(cache, codes, fields):
    pools = {space: {} for space in SPACES}
    with np.load(cache, allow_pickle=False) as npz:
        for layer in sorted(codes):
            scores, indices = (npz[f"L{layer}_{name}"] for name in fields)
            expected = sum(math.prod(c.T.shape[:2]) for c in codes[layer].values())
            if scores.shape != (expected, 4) or indices.shape != scores.shape:
                raise RuntimeError("candidate coordinates do not match model")
            ind = {
                "free": e09.rank_layer(scores, indices, layer, 8),
                "removal": e09.rank_layer(scores, indices, layer, 8, removal=True),
            }
            sliced = scores[:, :2].reshape(-1)
            ind["addition"] = [(float(sliced[k]), layer, int(k) // 2, int(k) % 2,
                                int(indices[int(k) // 2, int(k) % 2])) for k in orig.stable_top(sliced, 8)]
            pair = scores[:, 0] + scores[:, 2]
            heads = orig.stable_top(pair, 4)
            if any(not math.isfinite(float(pair[g])) or pair[g] <= 0 for g in heads):
                raise RuntimeError("insufficient positive aggregate CPSR pair scores")
            ind["cpsr"] = [(float(scores[g, s]), layer, int(g), s, int(indices[g, s]))
                           for g in heads for s in (0, 2)]
            for space, ranks in ind.items():
                if space != "cpsr" and any(not math.isfinite(r[0]) or r[0] <= 0 for r in ranks):
                    raise RuntimeError("nonpositive independent QGP score")
                pools[space][layer] = e09.actions_from_ranks(ranks, codes)
    for space, pool in pools.items():
        for actions in pool.values():
            if space == "addition" and any(a[4] for a in actions) or space == "removal" and any(a[5] for a in actions):
                raise RuntimeError("candidate has the wrong occupancy direction")
            if len({a[:4] for a in actions}) != 8:
                raise RuntimeError("candidate pool must contain eight unique edits per layer")
    return pools


def blocks(pool, plan):
    return [[row[i] for row in pool.values() for i in ranks] for ranks in plan]


class Selection:
    def __init__(self, context, base_loss):
        self.context = context
        self.base = context.book.register([])
        self.nll = {self.base: base_loss}
        self.predicted = {self.base: 0.0}

    def test(self, actions):
        start = time.perf_counter()
        tag = self.context.book.register(actions)
        with self.context.book.applied(tag):
            nll = self.context.score(self.context.val)
        if not math.isfinite(nll) or (tag in self.nll and self.nll[tag] != nll):
            raise RuntimeError("candidate validation failed reproducibility check")
        self.nll[tag] = nll
        self.predicted[tag] = math.fsum(a[6] for a in actions)
        return {"tag": tag, "nll": nll, "seconds": time.perf_counter() - start,
                "candidate_forwards": len(self.context.val)}

    def prefix(self, pool, sizes):
        points = [self.test([a for row in pool.values() for a in row[:k]]) for k in sizes]
        records = [self.base] + [p["tag"] for p in points]
        best = min(records, key=self.nll.__getitem__)
        last = self.base
        count = 0
        for point in points:
            count += 1
            tag = point["tag"]
            if self.nll[tag] >= self.nll[last]:
                break
            last = tag
        return {"selected": best, "points": points, "validations": len(points),
                "seconds": sum(p["seconds"] for p in points), "apg_tag": last, "apg_tests": count}

    def staged(self, candidates, allow_exchange=False):
        accepted, logs, exchange_record = (), [], None
        states = {(): self.base}

        def evaluate(indices):
            record = self.test([a for i in indices for a in candidates[i]])
            states[indices] = record["tag"]
            return record

        for current in range(len(candidates)):
            before = accepted
            proposal = evaluate(before + (current,))
            loss = self.nll[states[before]]
            log = {"block": current, "before": before, "proposal": proposal,
                   "conditional_gain": loss - proposal["nll"], "decision": "skip"}
            if proposal["nll"] < loss:
                accepted = before + (current,)
                log["decision"] = "accept"
            elif allow_exchange and accepted and exchange_record is None:
                h = before[:-1]
                alternative = evaluate(h + (current,))
                loss_h = self.nll[states[h]]
                success = alternative["nll"] < loss
                exchange_record = {"dropped_block": before[-1], "incoming_block": current,
                                   "H": states[h], "HA": states[before], "HB": alternative["tag"],
                                   "HAB": proposal["tag"], "loss_H": loss_h, "loss_HA": loss,
                                   "loss_HB": alternative["nll"], "loss_HAB": proposal["nll"],
                                   "interaction": proposal["nll"] - loss - alternative["nll"] + loss_h,
                                   "replacement_gain": loss - alternative["nll"],
                                   "accepted": success, "test": alternative}
                if loss_h >= loss and success:
                    accepted = h + (current,)
                    log["decision"] = "exchange"
                elif loss_h < loss:
                    raise RuntimeError("acceptance history failed monotonicity")
            log["after"] = accepted
            logs.append(log)
        extra = int(exchange_record is not None)
        return {"selected": states[accepted], "stages": logs, "accepted_blocks": accepted,
                "exchange": exchange_record, "validations": len(logs) + extra,
                "seconds": sum(log["proposal"]["seconds"] for log in logs)
                + (exchange_record["test"]["seconds"] if extra else 0.0)}


def select_fit(context, pools, fit, zero, construction_seconds):
    selector = Selection(context, zero)
    policies, fixed = {}, {}
    if context.old_e09:
        f = pools["free"]
        p4 = selector.prefix(f, (1, 2, 4, 8))
        p5 = selector.prefix(f, (1, 2, 3, 4, 8))
        policies["a_apg"] = {"selected": p4["apg_tag"], "validations": p4["apg_tests"],
                             "seconds": sum(p["seconds"] for p in p4["points"][:p4["apg_tests"]])}
        policies["a_prefix4"] = p4
        policies["a_sdc"] = selector.staged(blocks(f, PROGRESSIVE))
        policies["a_prefix5"] = p5
        policies["a_sdc5"] = selector.staged(blocks(f, FIVE))
        policies["a_x"] = selector.staged(blocks(f, PROGRESSIVE), allow_exchange=True)
        policies["b_progressive"] = policies["a_sdc"]
        policies["b_uniform"] = selector.staged(blocks(f, UNIFORM))
        policies["b_interleaved"] = selector.staged(blocks(f, INTERLEAVED))
        old = context.old_e09["fits"][str(fit)]
        for key, name in (("a_apg", "a_apg"), ("a_prefix4", "a_multi"), ("a_sdc", "c_staged")):
            tag = policies[key]["selected"]
            if tag != old["methods"][name] or selector.nll[tag] != old["state_selection_nll"][tag]:
                raise RuntimeError(f"E10 failed to reproduce E09 {fit}/{key}")
    for space, pool in pools.items():
        prefix = selector.prefix(pool, (2, 4, 6, 8))
        fixed[space] = prefix["points"][-1]["tag"]
        incoming = blocks(pool, UNIFORM)
        policies[f"c_{space}_prefix"] = prefix
        policies[f"c_{space}_sdc"] = (policies["b_uniform"] if space == "free" and context.old_e09
                                       else selector.staged(incoming))
        policies[f"c_{space}_x"] = selector.staged(incoming, allow_exchange=True)
    for space in SPACES:
        choices = [fixed[space]] + [policies[f"c_{space}_{m}"]["selected"] for m in ("prefix", "sdc", "x")]
        for tag in choices:
            state = context.book.states[tag]
            edits = state["changed"]
            if edits and (set(state["layer_counts"].values()) != {edits // len(context.book.codes)}
                          or edits // len(context.book.codes) not in (2, 4, 6, 8)):
                raise RuntimeError("E10-C coordinate budget mismatch")
            if space == "cpsr":
                groups = {}
                for layer, proj, row, col, old, new, _ in state["actions"]:
                    key = layer, proj, row, col // 128
                    groups[key] = groups.get(key, 0) + int(new != 0) - int(old != 0)
                if any(groups.values()):
                    raise RuntimeError("CPSR pair was split")
    return {"policies": policies, "fixed8": fixed, "pools": pools, "selection_nll": selector.nll,
            "predicted": selector.predicted, "construction_seconds": construction_seconds, **e09.profile_peak()}


def evaluate_language(context, frozen, out):
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    q0 = frozen["base"]
    hold0 = {k: context.score(v) for k, v in context.held.items()}
    reference = context.reference.get("holdout")
    if reference and any(abs(v - reference[k]) > 2e-5 for k, v in hold0.items()):
        raise RuntimeError("held-out baseline differs from E09")
    cached = {q0: hold0}
    output = {"heldout_q0": hold0, "fits": {}}
    for i, data in frozen["fits"].items():
        zero_fit = context.score(context.fits[i])
        if abs(zero_fit - context.reference["fit"][i]) > 2e-5:
            raise RuntimeError(f"fit Q0 does not match source at {i}")
        target = set(data["fixed8"].values()) | {p["selected"] for p in data["policies"].values()}
        rows = {}
        for tag, selected_loss in data["selection_nll"].items():
            with context.book.applied(tag):
                loss = zero_fit if tag == q0 else context.score(context.fits[i])
                if tag in target and tag not in cached:
                    cached[tag] = {k: context.score(v) for k, v in context.held.items()}
            gain = data["predicted"][tag]
            rows[tag] = {"fit_delta": loss - zero_fit, "selection_delta": selected_loss - frozen["selection_q0"],
                         "heldout_delta": {k: value - hold0[k] for k, value in cached[tag].items()} if tag in target else {},
                         "fit_gain_realization": (zero_fit - loss) / gain if gain else None}
        output["fits"][i] = {"q0_fit": zero_fit, "rows": rows}
        WRITE(out / "language.json", output)
        print(f"Language fit={i}, finalized {len(target)} distinct draft states", flush=True)
    output.update(seconds=time.perf_counter() - start, **e09.profile_peak())
    WRITE(out / "language.json", output)
    return output


def evaluate_downstream(context, frozen, out):
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    q0 = frozen["base"]
    orig.downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=context.model, tokenizer=context.tokenizer, batch_size=8, max_length=2048,
              add_bos_token=False)
    want = dict.fromkeys([q0] + [p["selected"] for f in frozen["fits"].values() for p in f["policies"].values()])
    checkpoint = out / "downstream_progress.json"
    existing = READ(checkpoint) if checkpoint.is_file() else {}
    records, samples = {}, {}
    for count, tag in enumerate(want, 1):
        path = out / f"state_{tag}_samples.jsonl.gz"
        begin = time.perf_counter()
        prev = existing.get(tag)
        if prev and path.is_file() and prev["samples_sha256"] == SHA(path):
            data, record = e09.load_scores(path), prev
        else:
            source = context.previous(tag, path)
            if source is not None:
                data = e09.load_scores(path)
            else:
                print(f"Downstream {count}/{len(want)} measuring {tag[:12]}", flush=True)
                with context.book.applied(tag):
                    data, _ = orig.score_tasks(lm_eval, lm, out, f"state_{tag}")
            record = {"filename": path.name, "samples_sha256": SHA(path),
                      "source": source or "new", "seconds": time.perf_counter() - begin}
        samples[tag] = data
        if any(data[t].keys() != samples[q0][t].keys() for t in orig.TASKS):
            raise RuntimeError("downstream document keys differ from Q0")
        records[tag] = record
        WRITE(checkpoint, records)

    methods = {key: [samples[fit["policies"][key]["selected"]] for fit in frozen["fits"].values()]
               for key in next(iter(frozen["fits"].values()))["policies"]}

    def pair(left, right):
        return orig.contrast.paired_contrast(left, right, orig.TASKS, np.random.default_rng(orig.SEED))

    contrasts = [("a_x", "a_sdc5"), ("a_x", "a_prefix5"), ("a_x", "a_sdc"),
                 ("b_uniform", "b_progressive"), ("b_interleaved", "b_progressive"),
                 ("b_interleaved", "b_uniform")] if context.old_e09 else []
    contrasts += [(f"c_addition_{m}", f"c_removal_{m}") for m in ("prefix", "sdc", "x")]
    contrasts += [(f"c_{space}_sdc", f"c_{other}_sdc") for space, other in
                  (("addition", "free"), ("removal", "free"), ("addition", "cpsr"), ("removal", "cpsr"), ("free", "cpsr"))]
    contrasts += [(f"c_{space}_{x}", f"c_{space}_{y}") for space in SPACES for x, y in
                  (("sdc", "prefix"), ("x", "sdc"))]
    return {"vs_q0": {key: pair(vals, [samples[q0]] * len(FIT_IDS)) for key, vals in methods.items()},
            "direct": {f"{a}_vs_{b}": pair(methods[a], methods[b]) for a, b in contrasts},
            "q0_accuracy": {t: float(np.mean(list(v.values()))) for t, v in samples[q0].items()},
            "sample_counts": {t: len(v) for t, v in samples[q0].items()}, "states": records,
            "seconds": time.perf_counter() - start, **e09.profile_peak()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", choices=("llama", "opt"), required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6 if args.model == "llama" else 4)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(orig.SEED)
    loader = load_llama if args.model == "llama" else load_opt
    ctx = loader(args.root, out)
    base = ctx.book.register([])
    zero = ctx.score(ctx.val)
    if abs(zero - ctx.reference["selection"]) > 2e-5:
        raise RuntimeError("selection baseline differs from previous model run")
    print(f"E10 {args.model} Q0 reloaded; selection_nll={zero:.9f}", flush=True)
    frozen = {"model": args.model, "q0": ctx.book.q0, "base": base, "selection_q0": zero,
              "sources": ctx.sources, "data": ctx.data, "reload": ctx.reload, "fits": {},
              "protocol_sha256": SHA(out.parent / "EXPERIMENT_PLAN_E10_20261127.md"),
              "script_sha256": SHA(Path(__file__)), "state_book_sha256": SHA(Path(e09.__file__)),
              "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__), "new_backward_calls": 0}
    decision = out / "frozen_decisions.json"
    if decision.is_file():
        saved = READ(decision)
        for k in frozen.keys() - {"fits"}:
            if saved[k] != json.loads(json.dumps(frozen[k])):
                raise RuntimeError(f"frozen selection resume provenance changed for {k}")
        for tag, state in saved["states"].items():
            if ctx.book.register(state["actions"]) != tag:
                raise RuntimeError("cannot reconstruct saved selection state")
        frozen["fits"] = {int(i): fit for i, fit in saved["fits"].items()}
    else:
        for i in FIT_IDS:
            begin = time.perf_counter()
            pools = load_pools(Path(ctx.sources[i]["file"]), ctx.book.codes, ctx.fields)
            construction_seconds = time.perf_counter() - begin
            torch.cuda.reset_peak_memory_stats()
            row = select_fit(ctx, pools, i, zero, construction_seconds)
            frozen["fits"][i] = row
            a = row["policies"].get("a_x", {}).get("exchange")
            c = {s: row["policies"][f"c_{s}_x"]["exchange"] for s in SPACES}
            print(f"Selection fit={i}: A exchange={None if not a else a['accepted']}, "
                  f"C exchange={ {s: None if x is None else x['accepted'] for s, x in c.items()} }", flush=True)
        WRITE(decision, {**frozen, "states": ctx.book.states})
    digest = SHA(decision)
    print(f"Selection frozen {digest}", flush=True)
    start_language = time.perf_counter()
    if (out / "language.complete.json").is_file():
        checked = READ(out / "language.complete.json")
        if checked["frozen_sha256"] != digest:
            raise RuntimeError("language checkpoint mismatches frozen choices")
        language = checked["language"]
    else:
        language = evaluate_language(ctx, frozen, out)
        WRITE(out / "language.complete.json", {"frozen_sha256": digest, "language": language})
    print(f"Language complete in {time.perf_counter()-start_language:.1f}s", flush=True)
    downstream = evaluate_downstream(ctx, frozen, out)
    if ctx.score(ctx.val) != zero or SHA(decision) != digest:
        raise RuntimeError("Q0 restoration or frozen decision audit failed")
    result = {k: v for k, v in frozen.items() if k != "fits"}
    WRITE(out / "analysis.json", {**result, "status": "complete", "frozen_sha256": digest,
                                  "language": language, "downstream": downstream,
                                  "total_seconds": time.perf_counter() - start})
    print(f"E10 {args.model} complete in {time.perf_counter()-start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
