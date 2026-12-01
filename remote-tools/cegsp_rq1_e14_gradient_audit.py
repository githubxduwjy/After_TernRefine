#!/usr/bin/env python3
"""Compare equal-budget sparse ternary searches with frozen and refreshed gradients."""
import argparse
import gzip
import importlib
import json
import math
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from transformers import set_seed

import cegsp_rq1_e10_sdc as e10

READ, WRITE, SHA = e10.READ, e10.WRITE, e10.SHA
orig, e09, DEVICE = e10.orig, e10.e09, e10.DEVICE
OLD_FITS, NEW_FITS = (0, 17, 33), (49, 65, 81)
METHODS = ("static", "dynamic2", "dynamic4", "dynamic8")
REFRESH_AT = {"static": (), "dynamic2": (4,), "dynamic4": (2, 4, 6), "dynamic8": tuple(range(1, 8))}
TOP = 64


def coord(action):
    return tuple(action[:4])


def group(action):
    return (*action[:3], action[3] // 128)


@torch.no_grad()
def group_top(scores, code, layer, proj, count):
    # At most two entries per group can be taken under the common cap.
    values, offsets = orig.two_best(scores)
    values, offsets = values.flatten().cpu().numpy(), offsets.flatten().cpu().numpy()
    result = []
    for candidate in orig.stable_top(values, count):
        if not math.isfinite(float(values[candidate])):
            break
        row, block = divmod(int(candidate) // 2, code.T.shape[1])
        offset = int(offsets[candidate])
        old = int(code.T[row, block, offset])
        sign = 1 if code.fp_padded[row, block, offset] >= code.mu[row, block, 0] else -1
        result.append((layer, proj, row, block * 128 + offset, old, 0 if old else sign,
                       float(values[candidate])))
    return result


def rank(actions):
    return sorted(actions, key=lambda a: (-a[6], *a[:6]))


@torch.no_grad()
def rank_module(book, layer, proj, param, edited, tracked, want_removal, scale):
    code = book.codes[layer][proj]
    perm = book.perms[layer][proj].to(DEVICE)
    grad = param.grad.detach().index_select(1, perm).reshape_as(code.T).float()
    param.grad = None
    if not torch.isfinite(grad).all():
        raise RuntimeError(f"nonfinite gradient at {layer}/{proj}")
    code0 = code.T.to(DEVICE)
    mu, alpha = code.mu.to(DEVICE), code.alpha.to(DEVICE)
    sign = torch.where(code.fp_padded.to(DEVICE) >= mu, 1, -1)
    other = torch.where(code0 != 0, 0, sign)
    # Score the actual transition visible to the deployed native dtype.
    delta = (mu + alpha * other).to(param.dtype).float()
    delta.sub_((mu + alpha * code0).to(param.dtype).float())
    valid = code.valid.to(DEVICE) & (alpha > 0) & (delta != 0)
    score = grad.mul_(delta).div_(-scale)
    if tracked:
        rr, bb, oo = zip(*[(a[2], a[3] // 128, a[3] % 128) for a in tracked])
        ind = tuple(torch.tensor(x, device=DEVICE) for x in (rr, bb, oo))
        measured = dict(zip(map(coord, tracked), score[ind].tolist()))
    else:
        measured = {}
    if edited:
        rr, bb, oo = zip(*[(a[2], a[3] // 128, a[3] % 128) for a in edited])
        valid[rr, bb, oo] = False
    score.masked_fill_(~valid, -torch.inf)
    removal = group_top(score.masked_fill(code0 == 0, -torch.inf), code, layer, proj, TOP) if want_removal else []
    return group_top(score, code, layer, proj, TOP), removal, measured


def gradient(ctx, tokens, anchor, baseline, model_name, extra_tracked=()):
    begin = time.perf_counter()
    book, model = ctx.book, ctx.model
    edited = book.states[anchor]["actions"]
    tracked = {coord(a): a for a in (*edited, *extra_tracked)}
    if baseline:
        tracked.update({coord(a): a for pool in baseline["rows"].values() for a in pool})
    by_edited, by_tracked = defaultdict(list), defaultdict(list)
    for a in edited:
        by_edited[tuple(a[:2])].append(a)
    for a in tracked.values():
        by_tracked[tuple(a[:2])].append(a)
    scale = orig.SCALE if model_name == "llama" else 1.
    params = book.weights
    model.requires_grad_(False)
    for p in params.values():
        p.requires_grad_(True)
    if model_name == "llama":
        if model.config.attention_dropout:
            raise RuntimeError("checkpointing requires zero attention dropout")
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    else:
        model.eval()
    try:
        with book.applied(anchor):
            # Accumulate identical token-weighted calibration gradients at any anchor.
            denom = sum(seq[:, 1:].numel() for seq in tokens)
            losses = []
            for seq in tokens:
                seq = seq.to(DEVICE)
                logits = model(input_ids=seq[:, :-1], use_cache=False).logits
                loss = F.cross_entropy(logits.float().flatten(0, 1), seq[:, 1:].flatten(), reduction="sum")
                losses.append(float(loss.detach()) / denom)
                (loss * (scale / denom)).backward()
                del logits, loss
            rows, removal, measured = defaultdict(list), defaultdict(list), {}
            for (layer, proj), p in params.items():
                if p.grad is None:
                    raise RuntimeError(f"missing gradient at {layer}/{proj}")
                a, b, values = rank_module(book, layer, proj, p, by_edited[layer, proj],
                                            by_tracked[layer, proj], baseline is None, scale)
                rows[layer].extend(a)
                removal[layer].extend(b)
                measured.update(values)
    finally:
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        if model_name == "llama":
            model.gradient_checkpointing_disable()
        model.eval()
    torch.cuda.synchronize()
    result = {"rows": {l: rank(v)[:TOP] for l, v in rows.items()},
              "removal": {l: rank(v)[:TOP] for l, v in removal.items()}, "tracked": measured,
              "profile": {"anchor": anchor, "fit_nll": math.fsum(losses), "backwards": len(tokens),
                          "seconds": time.perf_counter() - begin, **e09.profile_peak()}}
    print(f"gradient {anchor[:10]} {result['profile']}", flush=True)
    return result


def drift(g0, updated, incumbent):
    occupied = set(map(coord, incumbent))
    base = [a for pool in g0["rows"].values() for a in pool]
    fresh = {coord(a) for pool in updated["rows"].values() for a in pool}
    available = [a for a in base if coord(a) not in occupied]
    rho = spearmanr([a[6] for a in available], [updated["tracked"][coord(a)] for a in available]).statistic
    return {"mean_top64_overlap": len(fresh & {coord(a) for a in base}) / len(g0["rows"]),
            "available_initial_candidates": len(available),
            "initial_candidates_spearman": float(rho) if np.isfinite(rho) else None}


def neighbor(incumbent, snapshot, budget, radius, skip):
    active = {coord(a): a for a in incumbent}
    group_counts = Counter(map(group, incumbent))
    strengths = {coord(a): snapshot["tracked"].get(coord(a), a[6]) for a in incumbent}
    outgoing = sorted(incumbent, key=lambda a: (strengths[coord(a)], coord(a)))
    incoming = rank(a for pool in snapshot["rows"].values() for a in pool
                    if coord(a) not in active and a[6] > 0)[skip:]
    groups = defaultdict(list)
    for a in outgoing:
        groups[group(a)].append(a)
    used = set()
    additions, reversals = [], []
    predicted, distance = 0., 0

    def weakest(rows):
        return next((a for a in rows if coord(a) not in used), None)

    while distance < radius:
        old = weakest(outgoing)
        best = (0., None, None)
        if old is not None and strengths[coord(old)] < 0:
            best = (-strengths[coord(old)], old, None)
        for new in incoming:
            if coord(new) in used:
                continue
            g = group(new)
            room = group_counts[g] < 2
            if room and len(active) < budget:
                if new[6] > best[0]:
                    best = (new[6], None, new)
                break
            if distance + 2 <= radius:
                drop = old if room else weakest(groups[g])
                if drop is not None:
                    pair_gain = new[6] - strengths[coord(drop)]
                    if pair_gain / 2 > best[0]:
                        best = (pair_gain / 2, drop, new)
            # Incoming scores descend and the global weakest old edit bounds all swap gains.
            if old is not None and max(new[6], (new[6] - strengths[coord(old)]) / 2) <= best[0]:
                break
        _, drop, add = best
        if add is None and drop is None:
            break
        if drop is not None:
            key = coord(drop)
            del active[key]
            group_counts[group(drop)] -= 1
            distance += 1
            predicted -= strengths[key]
            used.add(key)
            reversals.append(drop)
        if add is not None:
            key = coord(add)
            active[key] = add
            group_counts[group(add)] += 1
            distance += 1
            predicted += add[6]
            used.add(key)
            additions.append(add)
    if len(active) > budget or max(group_counts.values(), default=0) > 2 or distance > radius:
        raise RuntimeError("trust region or final edit budget exceeded")
    if distance != len(set(active) ^ set(map(coord, incumbent))):
        raise RuntimeError("local Hamming distance mismatch")
    return list(active.values()), predicted, additions, reversals


def search_arm(ctx, tokens, method, g0, model_name, budget, fit_zero, initial=None):
    begin = time.perf_counter()
    book = ctx.book
    base = book.register([])
    anchor, current_fit, radius = base, fit_zero, 64
    if initial is not None:
        anchor, current_fit = initial["tag"], initial["fit_nll"]
    snapshot, accepted = g0, 0
    profiles = [g0["profile"]]
    trials = []
    selection = [{"trial": 0, "tag": base, "nll": ctx.zero, "edits": 0}]
    if initial is not None:
        selection.append({k: initial[k] for k in ("trial", "tag", "nll", "edits")})
    rejected = set()
    refresh_events = REFRESH_AT[method] if initial is None or method == "static" else tuple(range(int(method[-1]) - 1))
    pending_refresh = 0 in refresh_events
    stop = "validation_cap"

    while len(trials) < 16:
        edits = [tuple(a) for a in book.states[anchor]["actions"]]
        if pending_refresh:
            snapshot = gradient(ctx, tokens, anchor, g0, model_name)
            if abs(snapshot["profile"]["fit_nll"] - current_fit) > 2e-5:
                raise RuntimeError("fit loss changed upon gradient refresh")
            profiles.append({**snapshot["profile"], "drift": drift(g0, snapshot, edits)})
            pending_refresh = False
        for skip in range(2 * len(rejected) + 1):
            actions, predicted, adds, drops = neighbor(edits, snapshot, budget, radius, skip)
            if predicted <= 1e-8:
                continue
            tag = book.register(actions)
            if tag not in rejected:
                break
        else:
            stop = "no_new_positive_proposal_in_shortlist"
            break
        with book.applied(tag):
            fit_nll = ctx.score(tokens)
        actual = current_fit - fit_nll
        rho = actual / predicted
        distance = len(adds) + len(drops)
        take = actual > 1e-7
        next_radius = max(4, radius // 2) if rho < .25 else (
            min(128, radius * 2) if rho > .75 and distance >= .75 * radius else radius)
        trial = {"trial": len(trials) + 1, "anchor": anchor, "proposal": tag, "accepted": take,
                 "actual_fit_gain": actual, "predicted_fit_gain": predicted, "rho": rho, "radius": radius,
                 "next_radius": next_radius, "distance": distance, "new_edits": len(actions),
                 "additions": adds, "reversals": drops, "gradient_anchor": snapshot["profile"]["anchor"],
                 "fit_nll": fit_nll}
        trials.append(trial)
        radius = next_radius
        if take:
            anchor, current_fit = tag, fit_nll
            accepted += 1
            pending_refresh = accepted in refresh_events
            rejected.clear()
        else:
            rejected.add(tag)
        if len(trials) % 2 == 0:
            with book.applied(anchor):
                nll = ctx.score(ctx.val)
            selection.append({"trial": len(trials), "tag": anchor, "nll": nll,
                              "edits": book.states[anchor]["changed"]})
        trial["gradient_snapshots"] = len(profiles)
        trial["optimization_seconds"] = time.perf_counter() - begin + g0["profile"]["seconds"]
    return {"trials": trials, "selection": selection, "stop": stop, "gradient_profiles": profiles,
            "seconds": time.perf_counter() - begin + g0["profile"]["seconds"]}


def search_fit(ctx, tokens, old, model_name, budget=256, warm_source=None):
    book = ctx.book
    q0 = book.register([])
    torch.cuda.reset_peak_memory_stats()
    initial = None
    warm_actions = []
    if warm_source is not None:
        initial = {**old["removal_sdc"], "trial": 0}
        warm_actions = warm_source["states"][initial["tag"]]
        if book.register(warm_actions) != initial["tag"]:
            raise RuntimeError("cannot restore shared Removal SDC state")
        with book.applied(initial["tag"]):
            initial["fit_nll"] = ctx.score(tokens)
    g0 = gradient(ctx, tokens, q0, None, model_name, extra_tracked=warm_actions)
    fit_zero = ctx.score(tokens)
    if abs(fit_zero - g0["profile"]["fit_nll"]) > 2e-5:
        raise RuntimeError("Q0 fit loss differs with gradients enabled")
    arms = {}
    for method in METHODS:
        arms[method] = search_arm(ctx, tokens, method, g0, model_name, budget, fit_zero, initial=initial)
        path = arms[method]
        print(f"{method}: {len(path['trials'])} trials, {len(path['gradient_profiles'])} gradients; "
              f"best selection={min(p['nll'] for p in path['selection']):.8f}", flush=True)
    match = 2 * min(len(arm["trials"]) // 2 for arm in arms.values())
    if not match and initial is None:
        raise RuntimeError("could not match a nonzero independent-selection prefix")
    initial = {coord(a) for p in g0["rows"].values() for a in p}
    for arm in arms.values():
        best = min((p for p in arm["selection"] if p["trial"] <= match), key=lambda p: (p["nll"], p["edits"]))
        arm.update(best, selection_forward_calls=match // 2 * len(ctx.val), fit_forward_calls=match * len(tokens),
                   matched_seconds=arm["trials"][match - 1]["optimization_seconds"] if match else g0["profile"]["seconds"],
                   matched_gradient_snapshots=arm["trials"][match - 1]["gradient_snapshots"] if match else 1,
                   outside_g0_top64=sum(coord(a) not in initial for a in book.states[best["tag"]]["actions"]),
                   last_edits=arm["selection"][-1]["edits"])
    if old is None:
        old = {}
        selection = e10.Selection(ctx, ctx.zero)
        for label, pool in (("free_sdc", g0["rows"]), ("removal_sdc", g0["removal"])):
            proposed = selection.staged(e10.blocks(pool, e10.PROGRESSIVE))
            tag = proposed["selected"]
            old[label] = {"tag": tag, "nll": selection.nll[tag], "edits": book.states[tag]["changed"],
                          "validations": proposed["validations"]}
    return {"methods": {**arms, **old}, "matched_fit_trials": match, "fit_q0_nll": fit_zero,
            "physical_backward_calls": sum(
                p["backwards"] for arm in arms.values() for p in arm["gradient_profiles"][1:]
            ) + g0["profile"]["backwards"], **e09.profile_peak()}


def legacy_anchors(root, model_name, ctx):
    e10_path = root / "RQ1-E10-SDCX-20261127-42143" / model_name
    old = READ(e10_path / "frozen_decisions.json")
    old_analysis = READ(e10_path / "analysis.json")
    if old["q0"] != ctx.book.q0 or old_analysis["status"] != "complete":
        raise RuntimeError("E10 anchors use different Q0 or are incomplete")
    sample_sources = {}
    for tag, row in old_analysis["downstream"]["states"].items():
        sample_sources[tag] = (e10_path / row["filename"], row["samples_sha256"], "E10")
    references = {}
    for i in OLD_FITS:
        fit = old["fits"][str(i)]
        references[i] = {}
        for label, key in (("free_sdc", "c_free_sdc"), ("removal_sdc", "c_removal_sdc")):
            tag = fit["policies"][key]["selected"]
            if ctx.book.register(old["states"][tag]["actions"]) != tag:
                raise RuntimeError("E10 state identity changed")
            references[i][label] = {"tag": tag, "nll": fit["selection_nll"][tag],
                                     "edits": ctx.book.states[tag]["changed"]}
    if model_name == "llama":
        e11_path = root / "RQ1-E11-E12-LLAMA-PT2-20261127-42143"
        frozen = READ(e11_path / "frozen_oracle_decisions.json")
        result = READ(e11_path / "analysis.json")
        if (frozen["q0"] != ctx.book.q0 or result["status"] != "complete" or
                frozen["e10_decisions_sha256"] != SHA(e10_path / "frozen_decisions.json")):
            raise RuntimeError("E11 lineage mismatch")
        for i in OLD_FITS:
            row = frozen["fits"][str(i)]["oracle_B"]
            tag = row if isinstance(row, str) else row["tag"]
            if ctx.book.register(frozen["state_actions"].get(tag, [])) != tag:
                raise RuntimeError("E11 state identity changed")
            references[i]["e11_full_pool"] = {"tag": tag, "nll": row["true_full_nll"],
                                              "edits": ctx.book.states[tag]["changed"]}
        for tag, row in result["final_evaluations"]["states"].items():
            sample_sources.setdefault(tag, (e11_path / row["samples_file"], row["samples_sha256"], "E11"))
    return references, sample_sources


def add_new_fits(ctx, root):
    audit = READ(root / "RQ1-LLAMA-PT2-PREP-20261127-42143/q0/FULL_PT2_Q0_AUDIT.json")
    cfg = audit["config"]
    data = importlib.import_module("pt2_llm.data")
    cal, _ = data.get_loaders("wikitext2", nsamples=128, seed=cfg["seed"], seqlen=2048, model=cfg["model"])
    for i in NEW_FITS:
        seq = cal[i][0]
        if orig.fingerprint(seq) != audit["data"]["sample_sha256"][i]:
            raise RuntimeError(f"new fit does not match frozen PT² calibration example {i}")
        ctx.fits[i] = [seq]


def score_tasks(lm_eval, lm, path, tasks):
    def run(names, limit=None):
        return lm_eval.simple_evaluate(model=lm, tasks=list(names), num_fewshot=0,
                                       bootstrap_iters=0, log_samples=True, limit=limit,
                                       random_seed=orig.SEED, numpy_random_seed=orig.SEED,
                                       torch_random_seed=orig.SEED, fewshot_random_seed=orig.SEED)

    raw = run(t for t in tasks if t != "hellaswag")
    if "hellaswag" in tasks:
        subset = run(("hellaswag",), limit=1024)
        for key in ("samples", "results"):
            raw[key]["hellaswag"] = subset[key]["hellaswag"]
    counts = {"piqa": 1838, "arc_easy": 2376, "hellaswag": 1024, "winogrande": 1267}
    values = {}
    with gzip.open(path, "wt") as file:
        for task in tasks:
            metric = "acc" if task == "winogrande" else "acc_norm"
            scores = {}
            for example in raw["samples"][task]:
                key = example["doc_hash"]
                if key in scores:
                    key = f"{key}:{example['doc_id']}"
                scores[key] = float(example[metric])
                file.write(json.dumps([task, key, scores[key]]) + "\n")
            if len(scores) != counts[task] or abs(
                np.mean(list(scores.values())) - raw["results"][task][f"{metric},none"]
            ) > 1e-9:
                raise RuntimeError(f"incorrect downstream aggregates on {task}")
            values[task] = scores
    return values, SHA(path)


def read_sample_tasks(path):
    values = defaultdict(dict)
    with gzip.open(path, "rt") as file:
        for line in file:
            task, key, value = json.loads(line)
            if key in values[task]:
                raise RuntimeError("duplicated document in stored scores")
            values[task][key] = value
    return dict(values)


def evaluate(ctx, package, samples_sources, out, model_name, holdout_sources=None):
    by_fit = package["fits"]
    tasks = orig.TASKS + (("hellaswag", "winogrande") if package["cohort"] == "new" else ())
    base = ctx.book.register([])
    tags = list(dict.fromkeys([base] + [row["tag"] for f in by_fit.values() for row in f["methods"].values()]))
    progress = out / "evaluation_progress.json"
    evaluations = READ(progress) if progress.exists() else {}
    orig.downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=ctx.model, tokenizer=ctx.tokenizer, batch_size=8, max_length=2048,
              add_bos_token=False)
    sample_data = {}
    for n, tag in enumerate(tags, 1):
        path = out / f"state_{tag}_samples.jsonl.gz"
        record = evaluations.get(tag)
        if record and path.is_file() and SHA(path) == record["samples_sha256"]:
            sample_data[tag] = read_sample_tasks(path)
            continue
        print(f"{model_name} evaluation {n}/{len(tags)} {tag[:10]}", flush=True)
        start = time.perf_counter()
        prior = holdout_sources.get(tag) if holdout_sources else None
        if prior is not None:
            held = prior["holdout_nll"]
        else:
            with ctx.book.applied(tag):
                held = {label: ctx.score(toks) for label, toks in ctx.held.items()}
        if tag == base and "holdout" in ctx.reference and any(
            abs(held[k] - v) > 2e-5 for k, v in ctx.reference["holdout"].items()
        ):
            raise RuntimeError("held-out baseline differs from E09")
        if tag in samples_sources and (tasks == orig.TASKS or samples_sources[tag][2] == "E14-A"):
            source, digest, name = samples_sources[tag]
            if SHA(source) != digest:
                raise RuntimeError("previous downstream sample checksum mismatch")
            shutil.copyfile(source, path)
            values = read_sample_tasks(path)
        else:
            with ctx.book.applied(tag):
                values, digest = score_tasks(lm_eval, lm, path, tasks)
            name = "new"
        if any(len(values[t]) != n_expected for t, n_expected in (("piqa", 1838), ("arc_easy", 2376))):
            raise RuntimeError("downstream validation split size changed")
        sample_data[tag] = values
        evaluations[tag] = {"holdout_nll": held, "source": name, "samples_sha256": digest,
                            "samples_file": path.name, "seconds": time.perf_counter() - start}
        WRITE(progress, evaluations)
    for values in sample_data.values():
        if any(values[t].keys() != sample_data[base][t].keys() for t in tasks):
            raise RuntimeError("downstream document alignment failed")

    def rollup(fit_ids):
        fits = [by_fit[str(i)] for i in fit_ids]
        methods = list(fits[0]["methods"])
        methods = [m for m in methods if all(m in f["methods"] for f in fits)]
        methods_data = {m: [sample_data[f["methods"][m]["tag"]] for f in fits] for m in methods}
        q0_hold = evaluations[base]["holdout_nll"]
        def contrast(left, right, names=orig.TASKS):
            return orig.contrast.paired_contrast(left, right, names, np.random.default_rng(orig.SEED))
        pairs = [(x, y) for x in METHODS[1:] for y in ("static", "removal_sdc")]
        if "e11_full_pool" in methods:
            pairs.append(("e11_full_pool", "removal_sdc"))
        return {
            "fit_ids": fit_ids,
            "methods": {m: {
                "selection_nll": float(np.mean([f["methods"][m]["nll"] for f in fits])),
                "holdout_delta_vs_q0": {k: float(np.mean([
                    evaluations[f["methods"][m]["tag"]]["holdout_nll"][k] - v for f in fits
                ])) for k, v in q0_hold.items()},
                "downstream_vs_q0": contrast(methods_data[m], [sample_data[base]] * len(fits)),
            } for m in methods},
            "direct": {f"{x}_vs_{y}": contrast(methods_data[x], methods_data[y]) for x, y in pairs},
            "extra_tasks_direct": {f"{x}_vs_{y}": contrast(methods_data[x], methods_data[y], tasks[2:])
                                   for x, y in pairs} if len(tasks) > 2 else {},
        }
    return {"states": evaluations, "q0": base,
            "q0_accuracy": {t: float(np.mean(list(sample_data[base][t].values()))) for t in tasks},
            "cohort": rollup(tuple(map(int, by_fit)))}


def main():
    global METHODS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--model", choices=("llama",), default="llama")
    parser.add_argument("--cohort", choices=("original", "new"), required=True)
    parser.add_argument("--warm-source", type=Path)
    parser.add_argument("--budget-expansion", action="store_true")
    parser.add_argument("--reuse-analysis", type=Path)
    args = parser.parse_args()
    budget = 2048 if args.budget_expansion else 256
    if args.budget_expansion:
        if not args.warm_source or args.cohort != "new" or not args.reuse_analysis:
            parser.error("E14-B expansion needs the new-window Removal anchors and scored B=256 paths")
        METHODS = ("static", "dynamic8")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(orig.SEED)
    start = time.perf_counter()
    ctx = (e10.load_llama if args.model == "llama" else e10.load_opt)(args.root, args.out)
    if args.cohort == "new":
        add_new_fits(ctx, args.root)
    ctx.fits = {i: ctx.fits[i] for i in (OLD_FITS if args.cohort == "original" else NEW_FITS)}
    ctx.zero = ctx.score(ctx.val)
    if abs(ctx.zero - ctx.reference["selection"]) > 2e-5:
        raise RuntimeError("selection Q0 loss differs from E10")
    anchors, sources = legacy_anchors(args.root, args.model, ctx)
    warm_source = READ(args.warm_source) if args.warm_source else None
    if warm_source and (not warm_source["complete"] or warm_source["q0"] != ctx.book.q0
                        or warm_source["cohort"] != args.cohort):
        raise RuntimeError("invalid warm source")
    path = args.out / "frozen_decisions.json"
    package = {"model": args.model, "q0": ctx.book.q0, "selection_q0_nll": ctx.zero,
               "data": ctx.data, "cohort": args.cohort, "fit_hashes": {str(i): [orig.fingerprint(t) for t in seq]
                                                for i, seq in ctx.fits.items()},
               "code_sha256": {Path(p).name: SHA(Path(p)) for p in (__file__, e10.__file__, e09.__file__, orig.__file__)},
               "plan_sha256": SHA(args.plan), "gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
    holdout_sources = {}
    if args.budget_expansion:
        package["final_edit_budget"] = budget
    if warm_source:
        package["warm_source_sha256"] = SHA(args.warm_source)
        warm_analysis = READ(args.warm_source.parent / "analysis.json")
        if warm_analysis["status"] != "complete" or warm_analysis["decisions_sha256"] != package["warm_source_sha256"]:
            raise RuntimeError("warm source lacks evaluated decisions")
        holdout_sources = warm_analysis["states"]
        for tag, record in holdout_sources.items():
            sources[tag] = (args.warm_source.parent / record["samples_file"], record["samples_sha256"], "E14-A")
    if args.reuse_analysis:
        prior = READ(args.reuse_analysis)
        prior_dir = args.reuse_analysis.parent
        prior_decisions = READ(prior_dir / "frozen_decisions.json")
        if (prior["status"] != "complete" or prior["decisions_sha256"] != SHA(prior_dir / "frozen_decisions.json")
                or prior_decisions["cohort"] != args.cohort or prior_decisions["q0"] != ctx.book.q0):
            raise RuntimeError("invalid B=256 scored state reuse")
        package["extra_reuse_analysis_sha256"] = SHA(args.reuse_analysis)
        holdout_sources = {**holdout_sources, **prior["states"]}
        for tag, record in prior["states"].items():
            sources[tag] = (prior_dir / record["samples_file"], record["samples_sha256"], "E14-A")
    if args.cohort == "new":
        amendment = args.plan.parent / "E14_EVALUATION_AMENDMENT_20261127.md"
        package["evaluation_amendment_sha256"] = SHA(amendment)
    if path.is_file():
        saved = READ(path)
        if any(saved[k] != value for k, value in package.items()):
            raise RuntimeError("cannot resume with modified frozen inputs")
        package["fits"] = saved["fits"]
        package["complete"] = saved["complete"]
        for tag, actions in saved["states"].items():
            if ctx.book.register(actions) != tag:
                raise RuntimeError("failed to reconstruct saved decision")
    else:
        package.update(fits={}, complete=False)
    for i, tokens in ctx.fits.items():
        if str(i) in package["fits"]:
            continue
        print(f"{args.model} fit {i} search", flush=True)
        old = anchors.get(i)
        if warm_source is not None:
            warm_endpoints = warm_source["fits"][str(i)]["methods"]
            old = {k: warm_endpoints[k] for k in ("free_sdc", "removal_sdc", "e11_full_pool") if k in warm_endpoints}
            for row in old.values():
                tag = row["tag"]
                if ctx.book.register(warm_source["states"][tag]) != tag:
                    raise RuntimeError("shared E14-A reference state changed")
        count = [0]
        handle = ctx.model.register_forward_pre_hook(lambda *_: count.__setitem__(0, count[0] + 1))
        begin = time.perf_counter()
        try:
            fit = search_fit(ctx, tokens, old, args.model, budget=budget, warm_source=warm_source)
        finally:
            handle.remove()
        fit["physical_top_level_forward_calls"] = count[0]
        fit["seconds"] = time.perf_counter() - begin
        package["fits"][str(i)] = fit
        package["states"] = {tag: st["actions"] for tag, st in ctx.book.states.items()}
        package["complete"] = len(package["fits"]) == len(ctx.fits)
        WRITE(path, package)
        print(f"{args.model} fit {i} selected "
              + str({m: round(r["nll"], 7) for m, r in fit["methods"].items()}), flush=True)
    evaluations = evaluate(ctx, package, sources, args.out, args.model, holdout_sources)
    WRITE(args.out / "analysis.json", {"status": "complete", "decisions_sha256": SHA(path),
                                       "seconds": time.perf_counter() - start, **evaluations})
    print(f"{args.model} complete in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
