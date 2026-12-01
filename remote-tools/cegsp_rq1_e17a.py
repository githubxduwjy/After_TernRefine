#!/usr/bin/env python3
"""E17-A fixed-budget module comparison, using immutable E16-B inputs."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

import cegsp_rq1_e16_objective as e16
import cegsp_rq1_e16_stage1 as stage1

WINDOWS = ("pilot1", "pilot2", "pilot3")
PROJECTIONS = {
    "q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj",
    "o": "self_attn.o_proj", "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj",
}
ARMS = {
    "qk_r128": ("q", "k"), "vo_r128": ("v", "o"), "mlp_r128": ("gate", "up", "down"),
    "full_r128": tuple(PROJECTIONS),
}
DEFAULT_GROUPS = (("q", "k"), ("v", "o", "down"), ("gate", "up"))
DEVICE = e16.DEVICE
GROUP = 128
SCALE = 128.0
BATCH_SIZE = 4


@dataclass
class Module:
    weight: torch.nn.Parameter
    t: torch.Tensor
    mu: torch.Tensor
    alpha: torch.Tensor
    perm: torch.Tensor


class RemovalBook:
    def __init__(self, modules, q0):
        self.modules = modules
        self.q0 = q0
        self.sparse = {q0: []}

    def register(self, actions, *, require_removal=True):
        if not actions:
            return self.q0
        tag = e16.e09.state_id(self.q0, actions)
        coords, groups, assignments = set(), Counter(), defaultdict(list)
        for layer, proj, row, col, old, new, score in actions:
            key = layer, proj
            m = self.modules[key]
            block, offset = divmod(col, GROUP)
            if not (0 <= row < m.t.shape[0] and 0 <= block < m.t.shape[1]):
                raise RuntimeError(f"coordinate outside Q0: {key}/{row}/{col}")
            actual_col = int(m.perm[col])
            coord = (*key, row, actual_col)
            if (coord in coords or int(m.t[row, block, offset]) != old
                    or old not in (-1, 0, 1) or new not in (-1, 0, 1)
                    or (old == 0) == (new == 0) or (require_removal and new != 0)
                    or not math.isfinite(score)):
                raise RuntimeError(f"invalid transition: {coord}/{old}/{new}")
            mu, alpha = m.mu[row, block, 0], m.alpha[row, block, 0]
            before, after = (mu + alpha * torch.tensor([old, new])).to(m.weight.dtype).tolist()
            if not (alpha > 0 and math.isfinite(before) and math.isfinite(after) and before != after):
                raise RuntimeError(f"transition has no native weight change: {coord}")
            coords.add(coord)
            groups[(*key, row, block)] += 1
            assignments[key].append((row, actual_col, before, after))
        if max(groups.values()) > 2:
            raise RuntimeError("group cap exceeded")
        sparse = []
        for key, edits in assignments.items():
            row, col, before, after = zip(*edits)
            w = self.modules[key].weight
            i, j = (torch.tensor(v, device=DEVICE, dtype=torch.long) for v in (row, col))
            v0, v1 = (torch.tensor(v, device=DEVICE, dtype=w.dtype) for v in (before, after))
            if not torch.equal(w[i, j], v0):
                raise RuntimeError(f"Q0/native coordinate mismatch: {key}")
            sparse.append((w, i, j, v0, v1))
        self.sparse[tag] = sparse
        return tag

    @contextmanager
    def applied(self, tag, *, verify=False):
        sparse = self.sparse[tag]
        if verify and any(not torch.equal(w[i, j], v0) for w, i, j, v0, _ in sparse):
            raise RuntimeError(f"Q0 mismatch before patch {tag}")
        e16.orig.apply(sparse, True)
        try:
            if verify and any(not torch.equal(w[i, j], v1) for w, i, j, _, v1 in sparse):
                raise RuntimeError(f"patch write failed {tag}")
            yield
        finally:
            e16.orig.apply(sparse, False)
            if verify and any(not torch.equal(w[i, j], v0) for w, i, j, v0, _ in sparse):
                raise RuntimeError(f"patch revert failed {tag}")


def read_inputs(root, pilot, source):
    audit_file = root / "RQ1-LLAMA-PT2-PREP-20261127-42143/q0/FULL_PT2_Q0_AUDIT.json"
    health = e16.read_json(audit_file.with_name("RQ1_Q0_HEALTH.json"))
    audit = e16.read_json(audit_file)
    checkpoint = audit["checkpoint"]
    pilot_manifest = pilot / "pilot_frozen_endpoints.json"
    package = e16.read_json(pilot_manifest)
    window_file = pilot / "pilot_lm_windows.json"
    data = e16.read_json(window_file)
    q0 = checkpoint["sha256"]
    doc_path = source / "dev_task_doc_ids.json"
    if (not health["mechanism_replication_gate"] or package["status"] != "frozen"
            or package["provenance"]["q0"] != q0
            or package["provenance"]["lm_windows_sha256"] != e16.SHA(window_file)
            or package["provenance"]["downstream_doc_ids_sha256"] != e16.SHA(doc_path)
            or package["provenance"]["selector_sha256"] != e16.SHA(source / "e16a_selector_scores.json")
            or package["provenance"]["stage1_cache_sha256"] != e16.SHA(source / "stage1/stage1_task_scores.jsonl.gz")):
        raise RuntimeError("E16 input provenance mismatch")
    historical = {}
    for key in WINDOWS:
        path = pilot / f"{key}_endpoints.json"
        if e16.SHA(path) != package["windows"][key]:
            raise RuntimeError(f"historical endpoint manifest changed: {key}")
        reference = e16.read_json(path)["endpoints"]
        historical[key] = {"free128": reference["lm_ce"], "removal_sdc": reference["removal_sdc"]}
    return audit, data, historical, {
        "q0": q0, "pt2_audit_sha256": e16.SHA(audit_file),
        "pilot_manifest_sha256": e16.SHA(pilot_manifest),
        "lm_windows_sha256": e16.SHA(window_file), "doc_ids_sha256": e16.SHA(doc_path),
        "e16a_selector_sha256": package["provenance"]["selector_sha256"],
    }


def load_windows(audit, frozen):
    from datasets import load_from_disk

    cfg = audit["config"]
    sys.path.insert(0, cfg["pt2_root"])
    data = importlib.import_module("pt2_llm.data")
    data.DATA_ROOT = cfg["pt2_data_root"]
    train = load_from_disk(str(Path(data.DATA_ROOT) / "wikitext/traindata"))
    tokenizer = data.get_tokenizer(cfg["model"])
    tokens = tokenizer(" ".join(train["text"]), return_tensors="np")["input_ids"][0]
    if e16.orig.fingerprint(torch.from_numpy(tokens)) != frozen["stream_sha256"]:
        raise RuntimeError("WikiText train stream differs from E16-B")
    sequences = {}
    for key in WINDOWS:
        w = frozen["windows"][key]
        span = tokens[w["start"]:w["stop_exclusive"]]
        if (e16.orig.fingerprint(torch.from_numpy(span)) != w["sha256"]
                or len(span) - 1 != w["target_tokens"]):
            raise RuntimeError(f"LM window mismatch for {key}")
        sequences[key] = [span[i:i + 513].tolist() for i in range(0, len(span) - 1, 512)]

    settings = dict(nsamples=128, seed=cfg["seed"], seqlen=2048, model=cfg["model"])
    _, w2 = data.get_loaders("wikitext2", **settings)
    _, c4 = data.get_loaders("c4", **settings)
    return sequences, {"w2": e16.orig.batches(w2.input_ids, 32), "c4": e16.orig.batches(c4.input_ids, 32)}


def load_model_and_book(audit, q0):
    cfg = audit["config"]
    p1 = e16.orig.p1
    checkpoint_path = Path(audit["checkpoint"]["path"])
    if e16.SHA(checkpoint_path) != q0:
        raise RuntimeError("frozen Q0 checkpoint SHA mismatch")
    model, tokenizer = e16.e10.load_model(cfg["model"], torch.float16)
    model.requires_grad_(False)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    coverage = {record["module_id"]: record for record in audit["coverage"]["modules"]}
    if (payload["format"] != "CEGSP_PT2_FULL_STATE_V3_COMPACT_NO_MASK"
            or len(coverage) != 224 or set(payload["modules"]) != set(coverage)):
        raise RuntimeError("unexpected compact PT2 module manifest")
    layers = p1.get_decoder_layers(model)
    name_to_key = {name: key for key, name in PROJECTIONS.items()}
    modules = {}
    for mid, row in payload["modules"].items():
        layer, name = int(row["layer"]), row["name"]
        shape = tuple(row["original_shape"])
        w = p1.module_by_name(layers[layer], name).weight
        t = row["T"].view(shape[0], shape[1] // GROUP, GROUP)
        mu, alpha, perm = row["mu"].float(), row["alpha"].float(), row["perm"].long()
        inverse = torch.argsort(perm)
        if (tuple(w.shape) != shape or list(shape) != coverage[mid]["shape"] or shape[1] % GROUP
                or row["group_size"] != GROUP or row["encoding"] != "affine_ternary"
                or not torch.equal(perm[inverse], torch.arange(shape[1]))
                or (not coverage[mid]["ssr"] and not torch.equal(perm, torch.arange(shape[1])))
                or mu.shape != (*t.shape[:2], 1) or alpha.shape != mu.shape
                or t.dtype != torch.int8 or int(t.min()) < -1 or int(t.max()) > 1
                or not torch.isfinite(mu).all() or not torch.isfinite(alpha).all()):
            raise RuntimeError(f"invalid checkpoint module {mid}")
        deployed = (mu + alpha * t.float()).view(shape)[:, inverse].to(dtype=w.dtype)
        if p1.sha256_tensor(deployed) != coverage[mid]["checkpoint_reload_weight_sha256"]:
            raise RuntimeError(f"Q0 module hash mismatch {mid}")
        w.copy_(deployed)
        modules[layer, name_to_key[name]] = Module(w, t, mu, alpha, perm)
        del deployed
    if set(modules) != {(l, k) for l in range(32) for k in PROJECTIONS}:
        raise RuntimeError("projection coverage mismatch")
    print("Q0 restored and 224 native module hashes verified", flush=True)
    return model, tokenizer, RemovalBook(modules, q0)


def native_transition(module):
    t = module.t.to(DEVICE)
    mu, alpha = module.mu.to(DEVICE), module.alpha.to(DEVICE)
    zero = mu.to(module.weight.dtype).float()
    before = (mu + alpha * t).to(module.weight.dtype).float()
    delta = zero - before
    legal = t.ne(0) & alpha.gt(0) & delta.ne(0)
    return delta, legal


def transition_audit(book, out):
    path = out / "projection_audit.json"
    if path.exists():
        value = e16.read_json(path)
        if value.get("q0") != book.q0 or len(value["modules"]) != 224:
            raise RuntimeError("projection audit resume provenance mismatch")
        return
    rows = {}
    for (layer, proj), m in sorted(book.modules.items()):
        delta, legal = native_transition(m)
        n = int(legal.sum())
        if n < 4:
            raise RuntimeError(f"{layer}/{proj} has too few legal moves")
        alpha = m.alpha.flatten().numpy()
        # Regular coordinate sample of absolute native changes, with exact legal counts.
        stride = max(1, delta.numel() // 32768)
        sample = delta.flatten()[::stride][legal.flatten()[::stride]].abs().cpu().numpy()
        occupied = int(torch.count_nonzero(m.t))
        rows[f"{layer}.{proj}"] = {
            "coordinates": m.t.numel(), "occupied": occupied, "occupancy": occupied / m.t.numel(),
            "legal_removals": n, "native_zero_step_or_invalid": occupied - n,
            "nonpositive_scale_groups": int(np.count_nonzero(alpha <= 0)),
            "scale_percentiles_0_50_100": np.percentile(alpha, [0, 50, 100]).tolist(),
            "sample_abs_native_delta_percentiles_0_50_100": np.percentile(sample, [0, 50, 100]).tolist(),
            "sample_abs_native_delta_n": len(sample), "shape": list(m.weight.shape),
            "nonidentity_ssr": not torch.equal(m.perm, torch.arange(m.perm.numel())),
        }
    e16.atomic_json(path, {"q0": book.q0, "modules": rows})
    print("224 projection legality and occupancy audits complete", flush=True)


def rank_module(key, m, grad):
    delta, legal = native_transition(m)
    scores = grad.index_select(1, m.perm.to(DEVICE)).view_as(delta).float()
    scores.mul_(delta).div_(-SCALE).masked_fill_(~legal, -torch.inf)
    vals, offsets = e16.orig.two_best(scores)
    vals, offsets = vals.flatten().cpu().numpy(), offsets.flatten().cpu().numpy()
    result = []
    for i in e16.orig.stable_top(vals, 8):
        gain = float(vals[i])
        if not math.isfinite(gain):
            break
        row, block = divmod(int(i) // 2, m.t.shape[1])
        offset = int(offsets[i])
        result.append((*key, row, block * GROUP + offset, int(m.t[row, block, offset]), 0, gain))
    return result


def run_gradient_group(model, tokenizer, book, sequences, group, label):
    begin = time.perf_counter()
    model.requires_grad_(False)
    active = {key: m for key, m in book.modules.items() if key[1] in group}
    for m in active.values():
        m.weight.requires_grad_(True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    denom = sum(len(seq) - 1 for seq in sequences)
    losses, pairs = [], {}
    count = 0
    try:
        for offset in range(0, len(sequences), BATCH_SIZE):
            batch = sequences[offset:offset+BATCH_SIZE]
            ids, mask, lengths = e16.pad_batch(batch, tokenizer.pad_token_id, DEVICE)
            logits = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
            loss, _ = e16.seq_ce_sum(logits, batch, lengths)
            (loss * (SCALE / denom)).backward()
            losses.append(float(loss.detach()) / denom)
            count += 1
            del ids, mask, logits, loss
        for key, m in sorted(active.items()):
            grad = m.weight.grad
            if grad is None or not torch.isfinite(grad).all():
                raise RuntimeError(f"missing/invalid gradient for {label}/{key}")
            m.weight.grad = None
            pairs[key] = rank_module(key, m, grad)
            del grad
    finally:
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        model.gradient_checkpointing_disable()
        model.eval()
    torch.cuda.synchronize()
    profile = {
        "projections": list(group), "backwards": count, "forward_tokens": denom,
        "fit_nll": math.fsum(losses), "seconds": time.perf_counter() - begin,
        **e16.e09.profile_peak(),
    }
    print(f"{label} gradient complete {profile}", flush=True)
    return pairs, profile


def build_window(model, tokenizer, book, sequences, historical, key, out, provenance, groups):
    path = out / f"{key}_endpoints.json"
    previous = e16.read_json(path)
    if previous:
        if previous["provenance"] != provenance:
            raise RuntimeError(f"resume provenance changed for {key}")
        for row in previous["endpoints"].values():
            if book.register(row["actions"]) != row["tag"]:
                raise RuntimeError(f"saved patch hash differs for {key}")
            with book.applied(row["tag"], verify=True):
                pass
        return previous
    pools, profiles = {}, []
    for group in groups:
        name = f"{key} {'/'.join(group)}"
        print(f"{name} gradient starting", flush=True)
        ranked, profile = run_gradient_group(model, tokenizer, book, sequences, group, name)
        pools.update(ranked)
        profiles.append(profile)
    if model.config.attention_dropout != 0 or len(pools) != 224:
        raise RuntimeError("gradient coverage or dropout mismatch")
    if max(p["fit_nll"] for p in profiles) - min(p["fit_nll"] for p in profiles) > 2e-6:
        raise RuntimeError("different fitting objective across projection groups")

    def actions(projections, count):
        result = []
        for layer in range(32):
            best = e16.core.rank([a for p in projections for a in pools[layer, p]])[:count]
            if len(best) != count:
                raise RuntimeError(f"{key}/{layer}/{projections} legal candidate exhaustion")
            result.extend(best)
        return result

    qk128 = actions(ARMS["qk_r128"], 4)
    qk256 = actions(ARMS["qk_r128"], 8)
    incumbent = historical["removal_sdc"]
    if incumbent["changed"] != 256 or incumbent["path"]["accepted_blocks"] != [0, 1, 2, 3]:
        raise RuntimeError("E16-B reference must be the complete accepted 256 prefix")
    # Historical path concatenates the first three progressive blocks, then the final block.
    expected128 = incumbent["actions"][:128]
    expected256 = incumbent["actions"]
    coordset = lambda rows: {tuple(a[:6]) for a in rows}
    parity = {"qk128_prefix_matches": coordset(qk128) == coordset(expected128),
              "qk256_prefix_matches": coordset(qk256) == coordset(expected256)}
    old = {tuple(a[:6]): a[6] for a in expected256}
    new = {tuple(a[:6]): a[6] for a in qk256}
    e16.atomic_json(out / f"{key}_qk_parity.json", {
        **parity, "overlap_128": len(coordset(qk128) & coordset(expected128)),
        "overlap_256": len(old.keys() & new.keys()),
        "max_abs_common_score_delta": max((abs(old[k] - new[k]) for k in old.keys() & new.keys()), default=None),
        "historical_128_tag": incumbent["path"]["stages"][2]["proposal"]["tag"],
        "recomputed_128_tag": e16.e09.state_id(book.q0, qk128),
        "edits_only_in_historical_128": [a for a in expected128 if tuple(a[:6]) not in coordset(qk128)],
        "edits_only_in_recomputed_128": [a for a in qk128 if tuple(a[:6]) not in coordset(expected128)],
    })
    if not all(parity.values()):
        raise RuntimeError(f"{key} QK E16-B gradient parity failed: {parity}")

    endpoints = {}
    for name, projections in ARMS.items():
        patch = actions(projections, 4)
        tag = book.register(patch)
        with book.applied(tag, verify=True):
            pass
        endpoints[name] = {
            "tag": tag, "actions": patch, "changed": len(patch),
            "projection_counts": dict(Counter(a[1] for a in patch)),
            "predicted_gain": math.fsum(a[6] for a in patch),
            "nonpositive_score_edits": sum(a[6] <= 0 for a in patch),
            "patch_apply_revert_verified": True,
        }
    record = {"provenance": provenance, "endpoints": endpoints, "profiles": profiles,
              "qk_e16b_parity": parity}
    e16.atomic_json(path, record)
    print(f"{key} complete, QK prefixes match E16-B: {[(m, v['tag'][:12]) for m, v in endpoints.items()]}", flush=True)
    return record


def evaluate(model, tokenizer, book, held, windows, historical, source, pilot, out):
    roles = {}
    for key in WINDOWS:
        roles[key] = {name: row["tag"] for name, row in windows[key]["endpoints"].items()}
        for name, row in historical[key].items():
            if book.register(row["actions"], require_removal=name != "free128") != row["tag"]:
                raise RuntimeError(f"historical patch identity failed: {key}/{name}")
            roles[key][name] = row["tag"]
    role_path = out / "evaluation_roles.json"
    role_manifest = {"q0": book.q0, "windows": roles}
    if role_path.exists() and e16.read_json(role_path) != role_manifest:
        raise RuntimeError("evaluation role manifest changed")
    e16.atomic_json(role_path, role_manifest)
    tags = dict.fromkeys([book.q0, *(tag for mapping in roles.values() for tag in mapping.values())])
    stage1.DOC_IDS = e16.read_json(source / "dev_task_doc_ids.json")
    stage_cache = source / "stage1/stage1_task_scores.jsonl.gz"
    previous, expected = stage1.load_progress(stage_cache, stage1.DOC_IDS)
    ledger_dir = out / "downstream"
    ledger_dir.mkdir(exist_ok=True)
    language_path = out / "language_nll.json"
    nll = e16.read_json(language_path, {})
    lm = None
    torch.cuda.empty_cache()

    for i, tag in enumerate(tags, 1):
        print(f"E17A evaluation {i}/{len(tags)} {tag}", flush=True)
        if tag not in nll:
            with book.applied(tag, verify=True):
                nll[tag] = {name: e16.orig.nll(model, seqs) for name, seqs in held.items()}
            e16.atomic_json(language_path, nll)
        path = ledger_dir / f"{tag}.jsonl.gz"
        if path.is_file():
            current, _ = stage1.load_progress(path, stage1.DOC_IDS)
            if set(current) != {(tag, task) for task in stage1.TASKS}:
                raise RuntimeError(f"incomplete committed task cache for {tag}")
            continue
        tmp = path.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        progress = {}
        from_pilot = pilot / "downstream" / f"{tag}.jsonl.gz"
        pilot_rows, _ = stage1.load_progress(from_pilot, stage1.DOC_IDS)
        for task in stage1.TASKS:
            lookup = tag, task
            if lookup in pilot_rows:
                row = pilot_rows[lookup]
                stage1.add_task_row(tmp, progress, expected, tag, task, row["scores"],
                                    "E16B_compatible_cache", str(from_pilot))
            elif lookup in previous:
                row = previous[lookup]
                stage1.add_task_row(tmp, progress, expected, tag, task, row["scores"],
                                    "E16A_compatible_cache", str(stage_cache))
        missing = [t for t in stage1.TASKS if (tag, t) not in progress]
        if missing:
            if lm is None:
                e16.orig.downstream.patch_lm_eval_text_only_imports()
                from lm_eval.models.huggingface import HFLM
                lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=8,
                          max_length=2048, add_bos_token=False)
            from types import SimpleNamespace
            stage1.score_missing_tasks(SimpleNamespace(book=book), lm, tag, missing, e16, tmp, progress, expected)
        tmp.replace(path)
    print("E17A evaluation complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "pilot", "out", "plan"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--gradient-groups", default=";".join(",".join(g) for g in DEFAULT_GROUPS))
    args = p.parse_args()
    groups = tuple(tuple(g.split(",")) for g in args.gradient_groups.split(";"))
    if Counter(x for g in groups for x in g) != Counter(PROJECTIONS.keys()):
        raise ValueError("gradient groups must partition the seven projections")
    start = time.perf_counter()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    e16.set_seed(20261130)
    audit, data, historical, provenance = read_inputs(args.root, args.pilot, args.source)
    provenance.update(plan_sha256=e16.SHA(args.plan), runner_sha256=e16.SHA(Path(__file__)),
                      gradient_groups=[list(g) for g in groups])
    print("Rebuilding the three frozen E16-B LM windows", flush=True)
    sequences, held = load_windows(audit, data)
    anchor = e16.read_json(args.root / "RQ1-E09-LLAMA-PT2-20261127-42143/frozen_decisions.json")
    for name, seqs in held.items():
        if [e16.orig.fingerprint(s) for s in seqs] != anchor["eval_window_sha256"][name]:
            raise RuntimeError(f"{name} held-out windows differ from E09/E16")
    print("Loading model and verifying complete frozen Q0", flush=True)
    model, tokenizer, book = load_model_and_book(audit, provenance["q0"])
    if model.config.attention_dropout != 0:
        raise RuntimeError("gradient passes require zero dropout")
    transition_audit(book, args.out)
    windows = {key: build_window(model, tokenizer, book, sequences[key], historical[key], key,
                                 args.out, provenance, groups) for key in WINDOWS}
    package = {"status": "frozen", "provenance": provenance,
               "windows": {k: e16.SHA(args.out / f"{k}_endpoints.json") for k in WINDOWS}}
    path = args.out / "e17a_frozen_endpoints.json"
    if path.exists() and e16.read_json(path) != package:
        raise RuntimeError("frozen endpoint manifest changed")
    e16.atomic_json(path, package)
    print("E17A 12 endpoint roles frozen, starting independent evaluation", flush=True)
    evaluate(model, tokenizer, book, held, windows, historical, args.source, args.pilot, args.out)
    e16.atomic_json(args.out / "run_profile.json", {"invocation_seconds": time.perf_counter() - start,
                                                    "gpu": torch.cuda.get_device_name(0)})


if __name__ == "__main__":
    main()
