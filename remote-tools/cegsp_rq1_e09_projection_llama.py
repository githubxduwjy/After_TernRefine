#!/usr/bin/env python3
"""Evaluate three projection policies on frozen Llama PT² QGP caches."""
import argparse
import gzip
import hashlib
import importlib
import json
import math
import shutil
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

import cegsp_rq1_llama_pt2_replication as orig
from ternrefine.core import APGPoint, apg_first_non_improvement

FITS = (0, 17, 33)
PREFIXES = (1, 2, 4, 8)
READ = orig.e06.read
WRITE = orig.downstream.write_json
SHA = orig.common.sha256_file
DEVICE = orig.DEVICE


def profile_peak():
    return {
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def state_id(q0, actions):
    return hashlib.sha256(
        json.dumps([q0, sorted(a[:6] for a in actions)]).encode()
    ).hexdigest()


def rank_layer(scores, indices, layer, count, removal=False):
    offset = 2 if removal else 0
    width = 4 - offset
    flat = scores[:, offset:].reshape(-1)
    # Any first 2k candidates from groups of size at most four contain at
    # least k members after enforcing a group cap of two.
    top = orig.stable_top(flat, count * (1 if removal else 2))
    groups = Counter()
    result = []
    for rank in top:
        group, slot = divmod(int(rank), width)
        slot += offset
        score = float(scores[group, slot])
        if groups[group] == 2:
            continue
        if not math.isfinite(score) or score <= 0:
            raise RuntimeError(f"insufficient positive QGP candidates in layer {layer}")
        groups[group] += 1
        result.append((score, layer, group, slot, int(indices[group, slot])))
        if len(result) == count:
            return result
    raise RuntimeError("candidate ranking exhausted")


def actions_from_ranks(ranks, codes):
    actions = []
    for score, layer, group, slot, index in ranks:
        mods = codes[layer]
        qgroups = math.prod(mods["q"].T.shape[:2])
        proj, local_group = ("q", group) if group < qgroups else ("k", group - qgroups)
        code = mods[proj]
        row, block = divmod(local_group, code.T.shape[1])
        old = int(code.T[row, block, index])
        new = (1 if code.fp_padded[row, block, index] >= code.mu[row, block, 0] else -1) if slot < 2 else 0
        actions.append((layer, proj, row, 128 * block + index, old, new, score))
    return actions


def candidates(cache, codes):
    n_layers = len(codes)
    total = 4 * n_layers
    free, removal = {}, {}
    with np.load(cache, allow_pickle=False) as npz:
        for layer in sorted(codes):
            scores, indices = (npz[f"L{layer}_{key}"] for key in ("score", "index"))
            expected = sum(math.prod(code.T.shape[:2]) for code in codes[layer].values())
            if scores.shape != (expected, 4) or indices.shape != scores.shape:
                raise RuntimeError("unexpected cache dimensions")
            free[layer] = rank_layer(scores, indices, layer, total)
            removal[layer] = rank_layer(scores, indices, layer, max(PREFIXES), removal=True)
    global_rank = sorted((x for rows in free.values() for x in rows), key=lambda x: (-x[0], *x[1:4]))
    capped, counts = [], Counter()
    for x in global_rank:
        layer = x[1]
        if counts[layer] < 8:
            capped.append(x)
            counts[layer] += 1
        if len(capped) == total:
            break
    if len(capped) != total:
        raise RuntimeError("capped projection has an incorrect edit count")
    return (
        {layer: actions_from_ranks(rows[:8], codes) for layer, rows in free.items()},
        {layer: actions_from_ranks(rows, codes) for layer, rows in removal.items()},
        actions_from_ranks(global_rank[:total], codes),
        actions_from_ranks(capped, codes),
    )


class StateBook:
    def __init__(self, model, codes, perms, q0, *, require_positive_scores=True):
        self.q0 = q0
        self.require_positive_scores = require_positive_scores
        self.weights = {(layer, p): ref.module.weight for layer in codes
                        for p, ref in orig.p7.target_qk(model, layer).items()}
        self.codes = codes
        self.perms = perms
        self.states = {}
        self.sparse = {}

    def register(self, actions):
        tag = state_id(self.q0, actions)
        if tag in self.states:
            return tag
        coords, groups, writes = set(), Counter(), defaultdict(list)
        for layer, proj, row, col, old, new, score in actions:
            code = self.codes[layer][proj]
            block, offset = divmod(col, 128)
            key = layer, proj, row, block
            column = int(self.perms[layer][proj][col])
            coordinate = layer, proj, row, column
            mu, alpha = code.mu[row, block, 0], code.alpha[row, block, 0]
            sign = 1 if code.fp_padded[row, block, offset] >= mu else -1
            if (coordinate in coords or not bool(code.valid[row, block, offset])
                    or int(code.T[row, block, offset]) != old or (old == 0) == (new == 0)
                    or new not in (0, sign) or not math.isfinite(score) or alpha <= 0
                    or (self.require_positive_scores and score <= 0)):
                raise RuntimeError(f"illegal QGP action {coordinate}")
            dtype = self.weights[layer, proj].dtype
            v0, v1 = (mu + alpha * torch.tensor([old, new])).to(dtype).tolist()
            if not (math.isfinite(v0) and math.isfinite(v1)) or v0 == v1:
                raise RuntimeError(f"invalid deployed code change {coordinate}")
            coords.add(coordinate)
            groups[key] += 1
            writes[layer, proj].append((row, column, v0, v1))
        if max(groups.values(), default=0) > 2:
            raise RuntimeError("candidate exceeds the common group cap")
        sparse = []
        for key, rows in writes.items():
            row, col, before, after = zip(*rows)
            w = self.weights[key]
            i, j = (torch.tensor(x, device=DEVICE, dtype=torch.long) for x in (row, col))
            v0, v1 = (torch.tensor(x, device=DEVICE, dtype=w.dtype) for x in (before, after))
            if not torch.equal(w[i, j], v0):
                raise RuntimeError(f"SSR mapping disagrees with deployed Q0 at {key}")
            sparse.append((w, i, j, v0, v1))
        plus = sum(a[4] == 0 for a in actions)
        self.sparse[tag] = sparse
        self.states[tag] = {
            "actions": actions, "changed": len(actions), "additions": plus,
            "removals": len(actions) - plus, "layer_counts": dict(sorted(Counter(a[0] for a in actions).items())),
            "predicted_gain": math.fsum(a[6] for a in actions),
        }
        return tag

    @contextmanager
    def applied(self, tag):
        sparse = self.sparse[tag]
        orig.apply(sparse, True)
        try:
            yield
        finally:
            orig.apply(sparse, False)


def select(model, book, validation, zero, free, removal, global_rows, capped, source):
    base = book.register([])
    metrics = {}

    def validate(rows):
        start = time.perf_counter()
        key = book.register(rows)
        with book.applied(key):
            loss = orig.nll(model, validation)
        if key in metrics and metrics[key] != loss:
            raise RuntimeError("repeated state selection loss differs")
        metrics[key] = loss
        return {"state": key, "selection_nll": loss, "selection_delta": loss - zero,
                "seconds": time.perf_counter() - start, "candidate_forwards": len(validation)}

    def curve(pool):
        points = [validate([a for rows in pool.values() for a in rows[:n]]) for n in PREFIXES]
        states = [base] + [p["state"] for p in points]
        losses = [zero] + [p["selection_nll"] for p in points]
        counts = [0] + [n * len(pool) for n in PREFIXES]
        apg = apg_first_non_improvement([APGPoint(k, v, 0, k) for k, v in zip(counts, losses)])
        i = counts.index(apg.patch_size)
        j = min(range(len(states)), key=lambda j: (losses[j], counts[j]))
        stop_tests = min(i + 1, len(PREFIXES))
        return {"curve": points, "apg": states[i], "best": states[j],
                "apg_candidate_tests": stop_tests, "apg_seconds": sum(p["seconds"] for p in points[:stop_tests]),
                "multi_scale_candidate_tests": len(points), "multi_scale_seconds": sum(p["seconds"] for p in points)}

    a = curve(free)
    r = curve(removal)
    frozen_patches = READ(source / "frozen_patches.json")
    for name, tested in (("free", a), ("removal", r)):
        if state_id(book.q0, frozen_patches[f"{name}_b8"]) != tested["curve"][-1]["state"]:
            raise RuntimeError(f"E09 {name} B=8 does not reproduce the old RQ1 patch")
    b = {"uniform": a["curve"][2], "global": validate(global_rows), "capped_global": validate(capped)}
    previous, kept, trials = zero, [], []
    last = 0
    for limit in PREFIXES:
        chunk = [a for rows in free.values() for a in rows[last:limit]]
        trial = validate(kept + chunk)
        accepted = trial["selection_nll"] < previous
        trial.update({"chunk_actions": chunk, "conditional_gain": previous - trial["selection_nll"],
                      "accepted": accepted, "parent_state": state_id(book.q0, kept)})
        if accepted:
            previous = trial["selection_nll"]
            kept = kept + chunk
        trials.append(trial)
        last = limit
    c = {"trials": trials, "selected": state_id(book.q0, kept),
         "candidate_tests": len(trials), "seconds": sum(t["seconds"] for t in trials)}
    methods = {"a_apg": a["apg"], "a_multi": a["best"], "b_uniform": b["uniform"]["state"],
               "b_global": b["global"]["state"], "b_capped": b["capped_global"]["state"], "c_staged": c["selected"]}
    if book.states[methods["b_global"]]["changed"] != 4 * len(free) or any(
            v > 8 for v in book.states[methods["b_capped"]]["layer_counts"].values()
    ):
        raise RuntimeError("B budget invariant failed")
    metrics[base] = zero
    print(f"Selection fit={source.name}: A {[(round(p['selection_delta'], 6)) for p in a['curve']]}, "
          f"APG tests={a['apg_candidate_tests']}, C accepted={[t['accepted'] for t in trials]}, "
          f"edits={ {name: book.states[tag]['changed'] for name, tag in methods.items()} }", flush=True)
    return {"a_free": a, "a_removal": r, "b": b, "c": c, "methods": methods, "state_selection_nll": metrics}


def load_scores(path):
    tasks = {t: {} for t in orig.TASKS}
    with gzip.open(path, "rt") as file:
        for line in file:
            task, key, value = json.loads(line)
            if key in tasks[task] or value not in (0, 1):
                raise RuntimeError("invalid downstream document row")
            tasks[task][key] = float(value)
    return tasks


def downstream_eval(model, book, tokenizer, fits, root, repl, ref):
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    base = book.register([])
    ref_samples = repl / "q0_samples.jsonl.gz"
    if SHA(ref_samples) != ref["q0_samples_sha256"]:
        raise RuntimeError("Q0 downstream samples differ from source manifest")
    q0_scores = load_scores(ref_samples)
    if {t: len(v) for t, v in q0_scores.items()} != ref["sample_counts"] or any(
            np.mean(list(s.values())) != ref["q0_downstream"][t] for t, s in q0_scores.items()
    ):
        raise RuntimeError("Q0 downstream sample audit failed")
    shutil.copyfile(ref_samples, root / "q0_samples.jsonl.gz")
    want = dict.fromkeys(tag for f in fits.values() for tag in f["methods"].values())
    orig.downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8, max_length=2048, add_bos_token=False)
    scores, records = {base: q0_scores}, {}
    progress = root / "downstream_progress.json"
    saved = READ(progress) if progress.is_file() else {}
    for n, tag in enumerate(want, 1):
        if tag == base:
            continue
        filename = f"state_{tag}_samples.jsonl.gz"
        path = root / filename
        old = saved.get(tag)
        if old is not None and path.is_file() and SHA(path) == old["samples_sha256"]:
            scores[tag], records[tag] = load_scores(path), old
        else:
            begin = time.perf_counter()
            print(f"Downstream {n}/{len(want)} state {tag[:12]}", flush=True)
            with book.applied(tag):
                values, digest = orig.score_tasks(lm_eval, lm, root, f"state_{tag}")
            scores[tag] = values
            records[tag] = {"file": filename, "samples_sha256": digest, "seconds": time.perf_counter() - begin}
        if any(scores[tag][t].keys() != q0_scores[t].keys() for t in orig.TASKS):
            raise RuntimeError("downstream doc alignment failed")
        WRITE(progress, records)

    def compare(left, right):
        return orig.contrast.paired_contrast(left, right, orig.TASKS, np.random.default_rng(orig.SEED))

    by_method = {name: [scores[fit["methods"][name]] for fit in fits.values()] for name in next(iter(fits.values()))["methods"]}
    comparison = {name: compare(vals, [q0_scores] * len(fits)) for name, vals in by_method.items()}
    direct = {f"{left}_vs_{right}": compare(by_method[left], by_method[right]) for left, right in
              (("a_multi", "a_apg"), ("b_global", "b_uniform"), ("b_capped", "b_uniform"), ("c_staged", "a_multi"))}
    return {"versus_q0": comparison, "direct": direct, "state_files": records,
            "q0_samples_sha256": ref["q0_samples_sha256"], "q0_accuracy": ref["q0_downstream"],
            "counts": ref["sample_counts"], "seconds": time.perf_counter() - start, **profile_peak()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prep", "repl", "extra", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(orig.SEED)
    manifest = READ(args.prep / "q0/FULL_PT2_Q0_AUDIT.json")
    gate = READ(args.prep / "q0/RQ1_Q0_HEALTH.json")
    ref = READ(args.repl / "analysis.json")
    extra = READ(args.extra / "analysis.json")
    paths, cfg = manifest["checkpoint"], manifest["config"]
    q0 = paths["sha256"]
    if not gate["mechanism_replication_gate"] or any(
            r["status"] != "complete" or r["frozen_pt2_sha256"] != q0 for r in (ref, extra)
    ):
        raise RuntimeError("incompatible PT² Q0 or analysis sources")
    for field, path_field in (("sha256", "path"), ("fp_qk_sha256", "fp_qk_path")):
        if SHA(Path(paths[path_field])) != paths[field]:
            raise RuntimeError("PT² state differs from P0 audit")

    sys.path.insert(0, cfg["pt2_root"])
    data = importlib.import_module("pt2_llm.data")
    data.DATA_ROOT = cfg["pt2_data_root"]
    data_args = {"nsamples": 128, "seed": cfg["seed"], "seqlen": 2048, "model": cfg["model"]}
    cal, w2 = data.get_loaders("wikitext2", **data_args)
    _, c4 = data.get_loaders("c4", **data_args)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"], use_fast=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    val_text = orig.common.joined_text(orig.common.load_dataset("wikitext", "wikitext-2-raw-v1", split="validation"))
    val = orig.batches(tokenizer(val_text, return_tensors="pt").input_ids, 2)
    held = {"w2": orig.batches(w2.input_ids, 32), "c4": orig.batches(c4.input_ids, 32)}
    fit_tokens = {i: cal[i][0] for i in FITS}
    fit_hashes = {i: orig.fingerprint(ids) for i, ids in fit_tokens.items()}
    eval_hashes = {k: [orig.fingerprint(ids) for ids in windows] for k, windows in {"selection": val, **held}.items()}
    all_hashes = list(fit_hashes.values()) + [digest for group in eval_hashes.values() for digest in group]
    if len(set(all_hashes)) != len(all_hashes):
        raise RuntimeError("duplicate full token windows across experiment splits")

    model = AutoModelForCausalLM.from_pretrained(cfg["model"], torch_dtype=torch.float16, local_files_only=True,
                                                 low_cpu_mem_usage=True).to(DEVICE).eval()
    model.config.use_cache = False
    codes, perms, deployed, reload = orig.p1.load_compact_state_and_codes(
        model, Path(paths["path"]), Path(paths["fp_qk_path"]), manifest["coverage"]["modules"])
    del deployed
    book = StateBook(model, codes, perms, q0)
    base = book.register([])
    if sorted(codes) != list(range(32)):
        raise RuntimeError("E09 expects all 32 Llama decoder layers")
    zero = orig.nll(model, val)
    if abs(zero - ref["q0_losses"]["selection"]) > 2e-5:
        raise RuntimeError("selection arithmetic differs from RQ1")
    print(f"Q0 reloaded, selection NLL={zero:.9f}", flush=True)

    fits, provenance = {}, {}
    for i in FITS:
        source = args.repl if i == orig.FIT else args.extra / f"fit{i}"
        candidate = source / "gradient_candidate_table.npz"
        cached = READ(source / "gradient_candidate_manifest.json")
        if (cached["q0_sha256"] != q0 or cached["profile"]["backward_calls"] != 1
                or cached["fit_sha256"] != fit_hashes[i] or fit_hashes[i] != manifest["data"]["sample_sha256"][i]
                or cached["cache_sha256"] != SHA(candidate)):
            raise RuntimeError(f"candidate provenance mismatch for fit {i}")
        begin = time.perf_counter()
        free, removal, global_rows, capped = candidates(candidate, codes)
        provenance[i] = {"fit_sha256": fit_hashes[i], "source": str(source), **cached}
        build_seconds = time.perf_counter() - begin
        torch.cuda.reset_peak_memory_stats()
        rows = select(model, book, val, zero, free, removal, global_rows, capped, source)
        rows["projection_profile"] = {"build_seconds": build_seconds, **profile_peak()}
        fits[i] = rows
    if abs(orig.nll(model, val) - zero) > 1e-6:
        raise RuntimeError("Q0 restoration mismatch after policy selection")
    build = {"q0_sha256": q0, "q0_state": base, "reload": reload, "fit_indices": FITS,
             "selection_nll_q0": zero, "sources": provenance, "eval_window_sha256": eval_hashes,
             "new_backward_calls": 0, "torch_version": str(torch.__version__),
             "gpu": torch.cuda.get_device_name(0), "runner_sha256": SHA(Path(__file__)),
             "protocol_sha256": SHA(args.out / "EXPERIMENT_PLAN_E09_20261127.md")}
    decision_file = args.out / "frozen_decisions.json"
    WRITE(decision_file, {**build, "fits": fits, "states": book.states})
    decision_sha = SHA(decision_file)
    print(f"Selection frozen: {decision_sha}", flush=True)

    language_begin = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    hold0 = {key: orig.nll(model, windows) for key, windows in held.items()}
    language = {"q0_holdout": hold0, "per_fit": {}, "decision_sha256": decision_sha}
    by_state = {base: hold0}
    for key, loss in hold0.items():
        if abs(loss - ref["q0_losses"][key]) > 2e-5:
            raise RuntimeError(f"{key} differs from RQ1 held-out Q0")
    for i, selected in fits.items():
        fit = fit_tokens[i]
        fit0 = orig.nll(model, [fit])
        if abs(fit0 - provenance[i]["profile"]["fit_ce"]) > 2e-5:
            raise RuntimeError(f"fit {i} differs from QGP fit NLL")
        records = {}
        hold_states = set(selected["methods"].values()) | {p["state"] for p in selected["a_free"]["curve"]}
        for tag, val_loss in selected["state_selection_nll"].items():
            state = book.states[tag]
            with book.applied(tag):
                fit_loss = fit0 if tag == base else orig.nll(model, [fit])
                if tag in hold_states and tag not in by_state:
                    by_state[tag] = {key: orig.nll(model, windows) for key, windows in held.items()}
            pred = state["predicted_gain"]
            records[tag] = {
                "fit_nll": fit_loss, "fit_delta": fit_loss - fit0,
                "selection_nll": val_loss, "selection_delta": val_loss - zero,
                "fit_gain_realization": (fit0 - fit_loss) / pred if pred > 0 else None,
                "heldout_nll": by_state[tag] if tag in hold_states else {},
                "heldout_delta": {k: v - hold0[k] for k, v in by_state[tag].items()} if tag in hold_states else {},
            }
        language["per_fit"][i] = {"fit_q0_nll": fit0, "states": records}
        WRITE(args.out / "language.json", language)
        print(f"Language fit {i} completed; {len(hold_states)} unique held-out states", flush=True)
    language.update({"seconds": time.perf_counter() - language_begin, **profile_peak()})
    WRITE(args.out / "language.json", language)
    downstream = downstream_eval(model, book, tokenizer, fits, args.out, args.repl, ref)
    restored = orig.nll(model, val)
    if abs(restored - zero) > 1e-6 or SHA(decision_file) != decision_sha:
        raise RuntimeError("Q0 restoration or frozen selection audit failed")
    WRITE(args.out / "analysis.json", {**build, "status": "complete", "language": language,
                                       "downstream": downstream, "restored_selection_nll": restored,
                                       "total_seconds": time.perf_counter() - start})
    print(f"E09 complete in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
