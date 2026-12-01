#!/usr/bin/env python3
"""Conditional E14-C: compare fixed occupancy, free occupancy, and full ternary."""
import argparse
import math
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
import cegsp_rq1_e14_gradient_audit as core

e10, e09, orig = core.e10, core.e09, core.orig
READ, WRITE, SHA, DEV = core.READ, core.WRITE, core.SHA, core.DEVICE
MODE = None
PAIRS = defaultdict(list)
BASE_GRADIENT = core.gradient


class FullBook(e09.StateBook):
    def register(self, actions):
        tag = e09.state_id(self.q0, actions)
        if tag in self.states:
            return tag
        counts, seen, sparse = Counter(), set(), defaultdict(list)
        for a in actions:
            l, name, row, col, old, new, _ = a
            code = self.codes[l][name]
            block, offset = divmod(col, 128)
            mu, alpha = code.mu[row, block, 0], code.alpha[row, block, 0]
            key = core.coord(a)
            if (key in seen or not code.valid[row, block, offset] or alpha <= 0
                    or int(code.T[row, block, offset]) != old or old == new or new not in (-1, 0, 1)):
                raise RuntimeError(f"illegal full ternary edit at {key}")
            w = self.weights[l, name]
            values = (mu + alpha * torch.tensor([old, new], dtype=torch.int8).float()).to(w.dtype)
            if not torch.isfinite(values).all() or values[0] == values[1]:
                raise RuntimeError("ternary codewords are indistinguishable in native FP16")
            cols = int(self.perms[l][name][col])
            sparse[l, name].append((row, cols, *values.tolist()))
            counts[core.group(a)] += 1
            seen.add(key)
        if max(counts.values(), default=0) > 2:
            raise RuntimeError("group edit limit exceeded")
        applied = []
        for module, entries in sparse.items():
            w = self.weights[module]
            rows, cols, old, new = zip(*entries)
            i, j = (torch.tensor(v, dtype=torch.long, device=DEV) for v in (rows, cols))
            a, b = (torch.tensor(v, dtype=w.dtype, device=DEV) for v in (old, new))
            if not torch.equal(w[i, j], a):
                raise RuntimeError("decoded native Q0 differs from sparse archive value")
            applied.append((w, i, j, a, b))
        self.states[tag] = {"actions": actions, "changed": len(actions)}
        self.sparse[tag] = applied
        return tag


def indices(actions):
    return tuple(torch.tensor(k, device=DEV) for k in
                 zip(*[(a[2], a[3] // 128, a[3] % 128) for a in actions]))


def unpack(code, layer, proj, flat_group, offset, target, value):
    row, block = divmod(int(flat_group), code.T.shape[1])
    return layer, proj, row, block * 128 + int(offset), int(code.T[row, block, offset]), int(target), float(value)


@torch.no_grad()
def rank_module(book, layer, proj, param, edited, tracked, want_removal, scale):
    code = book.codes[layer][proj]
    grad = param.grad.detach().index_select(1, book.perms[layer][proj].to(DEV)).reshape_as(code.T).float()
    param.grad = None
    if not torch.isfinite(grad).all():
        raise RuntimeError("nonfinite gradient")
    coeff = grad.div_(-scale)
    base = code.T.to(DEV)
    mu, alpha = code.mu.to(DEV), code.alpha.to(DEV)
    valid = code.valid.to(DEV) & (alpha > 0)
    cur = base.clone()
    changed = indices(edited) if edited else None
    if changed is not None:
        cur[changed] = torch.tensor([a[5] for a in edited], device=DEV, dtype=cur.dtype)
    base_value = (mu + alpha * base).to(param.dtype)
    actual = (mu + alpha * cur).to(param.dtype)
    measured = {}
    if tracked:
        at = indices(tracked)
        scales = alpha[at[0], at[1], 0]
        centers = mu[at[0], at[1], 0]
        selected = {core.coord(a): a[5] for a in edited}
        codewords = torch.tensor([selected.get(core.coord(a), a[5]) for a in tracked], device=DEV)
        dw = (centers + scales * codewords).to(param.dtype).float() - base_value[at].float()
        measured = dict(zip(map(core.coord, tracked), (coeff[at] * dw).tolist()))
    if MODE in ("free", "full"):
        gain = torch.full_like(coeff, -torch.inf)
        target = torch.zeros_like(base)
        frozen_sign = torch.where(code.fp_padded.to(DEV) >= mu, 1, -1) if MODE == "free" else None
        for level in (-1, 0, 1):
            dw = (mu + alpha * level).to(param.dtype).float() - actual.float()
            cand = (coeff * dw).masked_fill(~(valid & (cur != level) & (dw != 0)), -torch.inf)
            # Reversions use the separately tracked signed score.
            cand.masked_fill_(base == level, -torch.inf)
            if frozen_sign is not None and level != 0:
                cand.masked_fill_((base != 0) | (frozen_sign != level), -torch.inf)
            win = cand > gain
            gain[win] = cand[win]
            target[win] = level
        selected, offset = orig.two_best(gain)
        cpu_s, cpu_o = selected.reshape(-1).cpu().numpy(), offset.reshape(-1).cpu().numpy()
        order = [int(i) for i in orig.stable_top(cpu_s, core.TOP) if math.isfinite(float(cpu_s[i]))]
        groups = torch.tensor([i // 2 for i in order], device=DEV, dtype=torch.long)
        offs = torch.tensor([cpu_o[i] for i in order], device=DEV, dtype=torch.long)
        levels = target.view(-1, 128)[groups, offs].tolist()
        rows = [unpack(code, layer, proj, i // 2, cpu_o[i], level, cpu_s[i]) for i, level in zip(order, levels)]
        return rows, [], measured

    sign = torch.where(code.fp_padded.to(DEV) >= mu, 1, -1)
    target = torch.where(base != 0, 0, sign)
    dw = (mu + alpha * target).to(param.dtype).float().sub_(base_value.float())
    gain = (coeff * dw).masked_fill(~(valid & (dw != 0)), -torch.inf)
    grouped = torch.ones_like(alpha[..., 0], dtype=torch.bool)
    if changed is not None:
        grouped[changed[0], changed[1]] = False
    av, ai = gain.masked_fill(base != 0, -torch.inf).max(dim=-1)
    rv, ri = gain.masked_fill(base == 0, -torch.inf).max(dim=-1)
    scores = (av + rv).masked_fill(~grouped, -torch.inf).flatten().cpu().numpy()
    av, ai, rv, ri = (ar.flatten().cpu().numpy() for ar in (av, ai, rv, ri))
    pairs = []
    for j in orig.stable_top(scores, core.TOP):
        if not math.isfinite(float(scores[j])):
            continue
        row, block = divmod(int(j), code.T.shape[1])
        add_sign = 1 if code.fp_padded[row, block, ai[j]] >= code.mu[row, block, 0] else -1
        a = unpack(code, layer, proj, j, ai[j], add_sign, av[j])
        r = unpack(code, layer, proj, j, ri[j], 0, rv[j])
        pairs.append((a, r))
    PAIRS[layer].extend(pairs)
    return [a for pair in pairs for a in pair], [], measured


def gradient(*args, **kwargs):
    PAIRS.clear()
    snapshot = BASE_GRADIENT(*args, **kwargs)
    snapshot["pairs"] = sorted((p for ps in PAIRS.values() for p in ps),
                               key=lambda p: (-sum(a[6] for a in p), core.coord(p[0])))
    return snapshot


def full_neighbor(incumbent, snapshot, budget, radius, skip):
    active = {core.coord(a): a for a in incumbent}
    used_groups = Counter(map(core.group, incumbent))
    strength = snapshot["tracked"]
    proposals = []
    for row in snapshot["rows"].values():
        for a in row:
            if a[6] > 0 and (core.coord(a) not in active or a[5] != active[core.coord(a)][5]):
                proposals.append((a[6], a, False))
    for a in incumbent:
        reverse = -strength.get(core.coord(a), a[6])
        if reverse > 0:
            proposals.append((reverse, a, True))
    proposals.sort(key=lambda v: (-v[0], core.coord(v[1]), v[1][5]))
    adds, drops, touched = [], [], set()
    predicted = 0.
    for gain, a, remove in proposals[skip:]:
        key, g = core.coord(a), core.group(a)
        if key in touched:
            continue
        if remove:
            del active[key]
            used_groups[g] -= 1
            drops.append(a)
        else:
            if key not in active:
                if len(active) == budget or used_groups[g] >= 2:
                    continue
                used_groups[g] += 1
            active[key] = a
            adds.append(a)
        predicted += gain
        touched.add(key)
        if len(touched) == radius:
            break
    return list(active.values()), predicted, adds, drops


def fixed_neighbor(incumbent, snapshot, budget, radius, skip):
    active = {core.coord(a): a for a in incumbent}
    active_groups = defaultdict(list)
    for a in incumbent:
        active_groups[core.group(a)].append(a)
    strength = snapshot["tracked"]
    moves = [(sum(a[6] for a in pair), pair, False) for pair in snapshot["pairs"]]
    moves.extend((-sum(strength.get(core.coord(a), a[6]) for a in pair), pair, True)
                 for pair in active_groups.values())
    moves.sort(key=lambda v: (-v[0], core.group(v[1][0])))
    adds, drops, touched = [], [], set()
    predicted = 0.
    for gain, pair, remove in moves[skip:]:
        g = core.group(pair[0])
        if gain <= 0 or 2 * len(touched) + 2 > radius:
            break
        if g in touched or (not remove and (len(active) + 2 > budget or g in active_groups)):
            continue
        for a in pair:
            if remove:
                del active[core.coord(a)]
                drops.append(a)
            else:
                active[core.coord(a)] = a
                adds.append(a)
        predicted += gain
        touched.add(g)
    return list(active.values()), predicted, adds, drops


def direct(left, right):
    return orig.contrast.paired_contrast(left, right, orig.TASKS, np.random.default_rng(orig.SEED))


@torch.no_grad()
def archive_witness(book, tag, target):
    rows = {}
    for a in book.states[tag]["actions"]:
        layer, proj, row, col, _, new, _ = a
        block, offset = divmod(col, 128)
        key = (layer, proj, row, block)
        code = book.codes[layer][proj]
        if key not in rows:
            rows[key] = {
                "T": code.T[row, block].clone().to(torch.int8),
                "mu": code.mu[row, block].clone(),
                "alpha": code.alpha[row, block].clone(),
                "perm": book.perms[layer][proj][128 * block:128 * (block + 1)].clone(),
            }
        rows[key]["T"][offset] = new
    torch.save(rows, target)
    restored = torch.load(target, map_location="cpu", weights_only=True)
    with book.applied(tag):
        for (layer, proj, row, block), data in restored.items():
            w = book.weights[layer, proj]
            observed = w[row, data["perm"].to(DEV)].detach().cpu()
            decoded = (data["mu"].float() + data["alpha"].float() * data["T"].float()).to(w.dtype)
            if not torch.equal(observed, decoded) or not torch.all(data["T"].abs() <= 1):
                raise RuntimeError("compact signed ternary archive failed native weight read-back")
    return {"groups": len(rows), "sha256": SHA(target), "file": target.name}


def run(args):
    global MODE
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    core.set_seed(orig.SEED)
    ctx = e10.load_llama(args.root, args.out)
    old_book = ctx.book
    ctx.book = FullBook(ctx.model, old_book.codes, old_book.perms, old_book.q0,
                        require_positive_scores=False)
    del old_book
    ctx.zero = ctx.score(ctx.val)
    prior = READ(args.previous / "frozen_decisions.json")
    prior_results = READ(args.previous / "analysis.json")
    if (prior["q0"] != ctx.book.q0 or prior["data"] != ctx.data
            or prior_results["decisions_sha256"] != SHA(args.previous / "frozen_decisions.json")
            or abs(ctx.zero - prior["selection_q0_nll"]) > 2e-5):
        raise RuntimeError("E14-C start does not match E14-A")
    q0 = ctx.book.register([])
    search = args.out / "frozen_decisions.json"
    manifest = {"q0": ctx.book.q0, "fits": {}, "budget": 256, "code_sha256": SHA(Path(__file__)),
                "plan_sha256": SHA(args.plan), "e14_a_decisions_sha256": prior_results["decisions_sha256"],
                "e14_a_triage_gate_sha256": SHA(args.gate)}
    if search.exists():
        saved = READ(search)
        if any(saved[k] != v for k, v in manifest.items() if k != "fits"):
            raise RuntimeError("E14-C resume inputs changed")
        manifest["fits"] = saved["fits"]
        for tag, actions in saved["states"].items():
            if ctx.book.register(actions) != tag:
                raise RuntimeError("failed E14-C state resume")
    core.rank_module = rank_module
    core.gradient = gradient
    for i, tokens in ctx.fits.items():
        if str(i) in manifest["fits"]:
            continue
        paths = {}
        for MODE, optimize in (("fixed", fixed_neighbor), ("free", full_neighbor), ("full", full_neighbor)):
            core.neighbor = optimize
            g0 = gradient(ctx, tokens, q0, None, "llama")
            zero = ctx.score(tokens)
            arm = core.search_arm(ctx, tokens, "dynamic8", g0, "llama", 256, zero)
            paths[MODE] = arm
            print(f"space={MODE} fit={i} trials={len(arm['trials'])} gradients={len(arm['gradient_profiles'])}",
                  flush=True)
        budget = 2 * min(len(path["trials"]) // 2 for path in paths.values())
        methods = {mode: min((row for row in value["selection"] if row["trial"] <= budget),
                             key=lambda row: (row["nll"], row["edits"]))
                   for mode, value in paths.items()}
        universe = {tag: row["actions"] for tag, row in ctx.book.states.items()}
        for mode, path in paths.items():
            for record in path["trials"]:
                before = {core.coord(a): a[5] for a in universe[record["anchor"]]}
                after = {core.coord(a): a[5] for a in universe[record["proposal"]]}
                distance = sum(before.get(key) != after.get(key) for key in before.keys() | after.keys())
                if distance != record["distance"] or distance > record["radius"] or len(after) > 256:
                    raise RuntimeError("C Hamming budget witness failed")
                if mode == "free":
                    for a in universe[record["proposal"]]:
                        layer, proj, row, col, old, new, _ = a
                        code = ctx.book.codes[layer][proj]
                        block, offset = divmod(col, 128)
                        sign = 1 if code.fp_padded[row, block, offset] >= code.mu[row, block, 0] else -1
                        if (old != 0 and new != 0) or (old == 0 and new != sign):
                            raise RuntimeError("free occupancy changed the frozen edge sign")
                if mode == "fixed":
                    balance = Counter()
                    for a in universe[record["proposal"]]:
                        balance[core.group(a)] += int(a[5] != 0) - int(a[4] != 0)
                    if any(balance.values()):
                        raise RuntimeError("fixed occupancy failed group conservation")
        transitions = {}
        for mode, endpoint in methods.items():
            counts = Counter()
            for layer, proj, row, col, old, new, _ in universe[endpoint["tag"]]:
                code = ctx.book.codes[layer][proj]
                block, offset = divmod(col, 128)
                sign = 1 if code.fp_padded[row, block, offset] >= code.mu[row, block, 0] else -1
                kind = "edge_flip" if old != 0 and new != 0 else (
                    "edge_removal" if new == 0 else (
                        "canonical_edge_addition" if new == sign else "opposite_edge_addition"
                    )
                )
                counts[kind] += 1
            transitions[mode] = dict(counts)
        manifest["fits"][str(i)] = {"validation_trials": budget, "paths": paths, "methods": methods,
                                     "realized_transitions": transitions}
        manifest["states"] = {tag: row["actions"] for tag, row in ctx.book.states.items()}
        WRITE(search, manifest)
    tags = list(dict.fromkeys([q0] + [r["tag"] for f in manifest["fits"].values() for r in f["methods"].values()]))
    orig.downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=ctx.model, tokenizer=ctx.tokenizer, batch_size=8, max_length=2048, add_bos_token=False)
    progress = args.out / "evaluation_progress.json"
    evaluations = READ(progress) if progress.is_file() else {}
    rows = {}
    for n, tag in enumerate(tags, 1):
        path = args.out / f"state_{tag}_samples.jsonl.gz"
        if tag in evaluations and path.is_file() and SHA(path) == evaluations[tag]["samples_sha256"]:
            rows[tag] = core.read_sample_tasks(path)
            continue
        print(f"space evaluation {n}/{len(tags)} {tag[:10]}", flush=True)
        earlier = prior_results["states"].get(tag)
        if earlier:
            source = args.previous / earlier["samples_file"]
            if SHA(source) != earlier["samples_sha256"]:
                raise RuntimeError("E14-A sample hash mismatch")
            path.write_bytes(source.read_bytes())
            rows[tag] = core.read_sample_tasks(path)
            hold = earlier["holdout_nll"]
        else:
            with ctx.book.applied(tag):
                hold = {k: ctx.score(v) for k, v in ctx.held.items()}
                rows[tag], _ = core.score_tasks(lm_eval, lm, path, orig.TASKS)
        if any(len(rows[tag][t]) != expected for t, expected in (("piqa", 1838), ("arc_easy", 2376))):
            raise RuntimeError("incorrect full task counts")
        evaluations[tag] = {"holdout_nll": hold, "samples_sha256": SHA(path), "samples_file": path.name}
        WRITE(progress, evaluations)
    families = {}
    for mode in ("fixed", "free", "full"):
        fits = list(manifest["fits"].values())
        selected = [f["methods"][mode]["tag"] for f in fits]
        families[mode] = [rows[tag] for tag in selected]
    witnesses = {}
    for fit in manifest["fits"].values():
        state = fit["methods"]["full"]["tag"]
        if state not in witnesses:
            witnesses[state] = archive_witness(ctx.book, state, args.out / f"{state}_ternary_rows.pt")
    summary = {m: direct(families[m], [rows[q0]] * len(families[m])) for m in families}
    pairs = {f"{m}_vs_{n}": direct(families[m], families[n]) for m, n in (("full", "free"), ("free", "fixed"))}
    WRITE(args.out / "analysis.json", {"status": "complete", "decision_sha256": SHA(search),
                                       "states": evaluations, "q0": q0, "against_q0": summary, "direct": pairs,
                                       "compact_archive_readback": witnesses})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "out", "plan", "previous", "gate"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    if not READ(args.gate)["advance"]:
        p.error("E14-A did not meet its progression gate")
    run(args)
