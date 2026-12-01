#!/usr/bin/env python3
"""SDC-style layer-balanced discrete proposals from a strong incumbent."""
import argparse
from collections import Counter, defaultdict
import math
from pathlib import Path
import time

import cegsp_rq1_e14_gradient_audit as core

READ, WRITE, SHA = core.READ, core.WRITE, core.SHA
ARMS = ("static", "dynamic", "reference")
CAPS = (512, 1024, 2048)
coord, group = core.coord, core.group


def proposal(actions, snapshot, width, growth, cap):
    layers = defaultdict(list)
    for a in actions:
        layers[a[0]].append(a)
    active = set(map(coord, actions))
    remaining = min(growth * len(snapshot["rows"]), cap - len(actions))
    kept, added, removed = [], [], []
    for layer, pool in sorted(snapshot["rows"].items()):
        old = sorted(layers[layer], key=lambda a: (snapshot["tracked"].get(coord(a), a[6]), coord(a)))
        gain = min(growth, remaining)
        # Try the widest feasible exchange while honoring real group occupancy.
        for drops in range(min(width, len(old)), -1, -1):
            keep = old[drops:]
            counts = Counter(map(group, keep))
            incoming = []
            if drops + gain:
                for a in pool:
                    if coord(a) not in active and counts[group(a)] < 2:
                        incoming.append(a)
                        counts[group(a)] += 1
                        if len(incoming) == drops + gain:
                            break
            if len(incoming) >= drops:
                break
        kept.extend(keep)
        removed.extend(old[:drops])
        added.extend(incoming)
        remaining -= len(incoming) - drops
    result = kept + added
    if len(result) > cap or len(set(map(coord, result))) != len(result):
        raise RuntimeError("illegal edit count")
    if not growth and len(result) != len(actions):
        raise RuntimeError("replacement changed final edit count")
    predicted = math.fsum(a[6] for a in added) - math.fsum(
        snapshot["tracked"].get(coord(a), a[6]) for a in removed)
    return result, added, removed, predicted


def score(ctx, tag, batch):
    with ctx.book.applied(tag):
        return ctx.score(batch)


def run_arm(ctx, tokens, start, g0, mode, cap, shared=None):
    anchor = start["tag"]
    current = dict(start)
    initial_fit = score(ctx, anchor, tokens)
    current["fit_nll"] = initial_fit
    begin = time.perf_counter()
    history, gradients = [], [g0["profile"]]
    snapshot = g0
    endpoints = [current]
    if cap == 256:
        designs = [(n, 0) for n in (1, 2, 4, 8)]
    for r in range(3):
        if (mode == "dynamic" and r == 0) or mode == "reference":
            snapshot = shared if r == 0 and shared else core.gradient(ctx, tokens, current["tag"], g0, "llama")
            gradients.append(snapshot["profile"])
        actions = [tuple(a) for a in ctx.book.states[current["tag"]]["actions"]]
        if cap > 256:
            target = max(0, cap - len(actions))
            designs = [(2, 0), (1, min(2, target)), (2, min(8, target)),
                       (0, math.ceil(target / len(snapshot["rows"])))]
        trials = []
        for exchange, growth in designs:
            result, added, dropped, predicted = proposal(actions, snapshot, exchange, growth, cap)
            tag = ctx.book.register(result)
            fit_nll = score(ctx, tag, tokens)
            selection_nll = score(ctx, tag, ctx.val)
            trials.append({"tag": tag, "fit_nll": fit_nll, "nll": selection_nll, "edits": len(result),
                           "added": len(added), "dropped": len(dropped), "exchange": exchange,
                           "growth": growth, "predicted": predicted})
        winner = min(trials, key=lambda row: (row["fit_nll"], row["nll"], row["edits"]))
        take = winner["fit_nll"] < current["fit_nll"] - 1e-7
        history.append({"anchor": current["tag"], "fit_before": current["fit_nll"], "trials": trials,
                        "accepted": winner if take else None, "gradient_anchor": snapshot["profile"]["anchor"]})
        if take:
            current = winner
            endpoints.append(winner)
    selected = min(endpoints, key=lambda row: (row["nll"], row["edits"]))
    accepted = [r["accepted"] for r in history if r["accepted"]]
    return {**selected, "start": anchor, "budget": cap, "trajectory": history,
            "gradient_profiles": gradients, "fit_calls": 12 * len(tokens) + len(tokens),
            "selection_calls": 12 * len(ctx.val), "max_proposed_edits": max(
                t["edits"] for r in history for t in r["trials"]),
            "max_accepted_edits": max(x["edits"] for x in endpoints),
            "cumulative_edits": sum(t["added"] + t["dropped"] for t in accepted),
            "cumulative_reversals": sum(t["dropped"] for t in accepted),
            "seconds": time.perf_counter() - begin + g0["profile"]["seconds"]
                       + (shared["profile"]["seconds"] if shared and mode != "static" else 0)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "plan"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--cohort", choices=("original", "new"), required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    core.torch.set_num_threads(6)
    core.torch.backends.cuda.matmul.allow_tf32 = True
    core.set_seed(core.orig.SEED)
    core.TOP = 256
    ctx = core.e10.load_llama(args.root, args.out)
    _, sources = core.legacy_anchors(args.root, "llama", ctx)
    if args.cohort == "new":
        core.add_new_fits(ctx, args.root)
    baseline_dir = args.root / "RQ1-E14-LLAMA-PT2-20261127-42143" / args.cohort
    frozen = READ(baseline_dir / "frozen_decisions.json")
    results = READ(baseline_dir / "analysis.json")
    if (results["status"] != "complete" or frozen["q0"] != ctx.book.q0 or frozen["data"] != ctx.data
            or results["decisions_sha256"] != SHA(baseline_dir / "frozen_decisions.json")):
        raise RuntimeError("E14 baseline provenance does not match")
    ids = list(frozen["fits"])
    for i in ids:
        if [core.orig.fingerprint(x) for x in ctx.fits[int(i)]] != frozen["fit_hashes"][i]:
            raise RuntimeError("calibration data differs from E14")
    for tag, rec in results["states"].items():
        sources[tag] = (baseline_dir / rec["samples_file"], rec["samples_sha256"], "E14-A")
    ctx.zero = ctx.score(ctx.val)
    if abs(ctx.zero - frozen["selection_q0_nll"]) > 2e-5:
        raise RuntimeError("Q0 selection parity check failed")
    q0 = ctx.book.register([])
    path = args.out / "frozen_decisions.json"
    package = {"cohort": args.cohort, "q0": ctx.book.q0, "source_sha256": results["decisions_sha256"],
               "script_sha256": SHA(Path(__file__)), "plan_sha256": SHA(args.plan), "data": ctx.data}
    if path.exists():
        saved = READ(path)
        if any(saved[k] != v for k,v in package.items()):
            raise RuntimeError("resume provenance differs")
        package["fits"] = saved["fits"]
        for tag, actions in saved["states"].items():
            if ctx.book.register([tuple(a) for a in actions]) != tag:
                raise RuntimeError("resume state differs")
    else:
        package["fits"] = {}
    for i in ids:
        if i in package["fits"]:
            continue
        print(f"E15 fit {i} search", flush=True)
        t = ctx.fits[int(i)]
        old = frozen["fits"][i]["methods"]
        names = {"cold_dynamic": "dynamic8", "free_sdc": "free_sdc", "removal_sdc": "removal_sdc"}
        if "e11_full_pool" in old:
            names["e11_full_pool"] = "e11_full_pool"
        methods = {k: {j: old[v][j] for j in ("tag", "nll", "edits")} for k,v in names.items()}
        for row in methods.values():
            tag = row["tag"]
            if ctx.book.register([tuple(a) for a in frozen["states"][tag]]) != tag:
                raise RuntimeError("legacy state differs")
        start = min((methods[k] for k in ("free_sdc", "removal_sdc")), key=lambda row: row["nll"])
        methods["incumbent"] = start
        g0 = core.gradient(ctx, t, q0, None, "llama", ctx.book.states[start["tag"]]["actions"])
        g1 = core.gradient(ctx, t, start["tag"], g0, "llama")
        for arm in ARMS:
            methods[arm] = run_arm(ctx, t, start, g0, arm, 256, shared=g1)
            if methods[arm]["edits"] != start["edits"]:
                raise RuntimeError("stage-one edit count mismatch")
        anchor = methods["reference"]
        for cap in CAPS:
            key = f"budget{cap}"
            methods[key] = run_arm(ctx, t, anchor, g0, "reference", cap)
            anchor = methods[key]
        print(f"E15 fit {i} frozen " + str({m: (round(x["nll"], 6), x["edits"], x.get("max_proposed_edits"))
                                           for m,x in methods.items()}), flush=True)
        package["fits"][i] = {"methods": methods}
        package["states"] = {tag: st["actions"] for tag, st in ctx.book.states.items()}
        WRITE(path, package)
    core.METHODS = ("static", "dynamic", "reference")
    evaluated = core.evaluate(ctx, package, sources, args.out, "llama", results["states"])
    d = evaluated["cohort"]["direct"]
    rates = {tag: core.read_sample_tasks(args.out / row["samples_file"]) for tag,row in evaluated["states"].items()}
    tasks = core.orig.TASKS
    def paired(x, y, which):
        rows = [package["fits"][i]["methods"] for i in ids]
        return core.orig.contrast.paired_contrast(
            [rates[r[x]["tag"]] for r in rows], [rates[r[y]["tag"]] for r in rows],
            which, core.np.random.default_rng(core.orig.SEED))
    pairs = [(m,"incumbent") for m in ARMS] + [(f"budget{x}","reference") for x in CAPS]
    if "e11_full_pool" in package["fits"][ids[0]]["methods"]:
        pairs += [(m,"e11_full_pool") for m in ("reference", *(f"budget{x}" for x in CAPS))]
    for x,y in pairs:
        d[f"{x}_vs_{y}"] = paired(x,y,tasks)
        if args.cohort == "new":
            evaluated["cohort"]["extra_tasks_direct"][f"{x}_vs_{y}"] = paired(x,y,("hellaswag","winogrande"))
    WRITE(args.out / "analysis.json", {"status":"complete", "decisions_sha256":SHA(path), **evaluated})


if __name__ == "__main__":
    main()
