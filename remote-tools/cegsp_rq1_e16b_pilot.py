#!/usr/bin/env python3
"""Run fixed-budget E16-B Pilot and freeze states before downstream evaluation."""
import argparse
from collections import defaultdict
import importlib
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr

import cegsp_rq1_e16_objective as e16
import cegsp_rq1_e16_stage1 as stage1
from prepare_rq1_e16b_pilot import SPLITS, SEED, prepare

METHODS = ("lm_ce", "answer_ce", "decision_ce")
WINDOWS = SPLITS[:3]
SCORE_SAMPLE = 16384
LOSS_SCALE = 128.0
DEVICE = e16.DEVICE


def freeze_lm_windows(root, out, grouped):
    from datasets import load_from_disk

    audit = e16.read_json(root / "RQ1-LLAMA-PT2-PREP-20261127-42143/q0/FULL_PT2_Q0_AUDIT.json")
    config = audit["config"]
    sys.path.insert(0, config["pt2_root"])
    data = importlib.import_module("pt2_llm.data")
    data.DATA_ROOT = config["pt2_data_root"]
    train = load_from_disk(str(Path(config["pt2_data_root"]) / "wikitext/traindata"))
    tokenizer = data.get_tokenizer(config["model"])
    tokens = tokenizer(" ".join(train["text"]), return_tensors="np")["input_ids"][0]
    historical_calibration, _ = data.get_loaders(
        "wikitext2", nsamples=128, seed=config["seed"], seqlen=2048, model=config["model"]
    )
    forbidden = []
    historical = {}
    for key, (batch, _) in enumerate(historical_calibration):
        if e16.orig.fingerprint(batch) != audit["data"]["sample_sha256"][key]:
            raise RuntimeError(f"PT2 calibration data at index {key} changed")
        matches = []
        seq = batch.flatten().numpy()
        starts = np.flatnonzero(tokens[:len(tokens) - len(seq) + 1] == seq[0])
        for start in starts:
            if np.array_equal(tokens[start:start + len(seq)], seq):
                matches.append([int(start), int(start) + len(seq)])
        historical[str(key)] = matches
        forbidden.extend(matches)
    if not all(historical.values()):
        raise RuntimeError(f"historical WikiText fit windows could not all be excluded: {historical}")
    rng = np.random.default_rng(SEED)
    frozen, sequences = {}, {}
    for key in WINDOWS:
        n_targets = sum(len(item["full_token_ids"]) - 1 for item in grouped[key])
        max_start = len(tokens) - n_targets - 1
        for _ in range(10000):
            start = int(rng.integers(0, max_start + 1))
            stop = start + n_targets + 1
            if all(stop <= a or start >= b for a, b in forbidden):
                break
        else:
            raise RuntimeError("cannot choose disjoint LM fit slice")
        forbidden.append([start, stop])
        window = tokens[start:stop]
        frozen[key] = {"start": start, "stop_exclusive": stop, "target_tokens": n_targets,
                       "sha256": e16.orig.fingerprint(torch.from_numpy(window.copy()))}
        sequences[key] = [window[i:i+513].tolist() for i in range(0, n_targets, 512)]
    payload = {"windows": frozen, "excluded_historical_ranges": historical,
               "stream_sha256": e16.orig.fingerprint(torch.from_numpy(tokens)),
               "tokenization": "official PT2 Wikitext-2 train stream with its original tokenizer and space join"}
    path = out / "pilot_lm_windows.json"
    if path.exists() and e16.read_json(path) != payload:
        raise RuntimeError("LM windows changed on resume")
    e16.atomic_json(path, payload)
    return sequences


def score_module(ctx, key, grad, sample_seed, want_removal):
    layer, projection = key
    book = ctx.book
    code = book.codes[layer][projection]
    dtype = book.weights[key].dtype
    permuted = grad.index_select(1, book.perms[layer][projection].to(DEVICE)).reshape_as(code.T).float()
    base = code.T.to(DEVICE)
    mu, alpha = code.mu.to(DEVICE), code.alpha.to(DEVICE)
    sign = torch.where(code.fp_padded.to(DEVICE) >= mu, 1, -1)
    target = torch.where(base != 0, 0, sign)
    delta = (mu + alpha * target).to(dtype).float()
    delta.sub_((mu + alpha * base).to(dtype).float())
    legal = code.valid.to(DEVICE) & (alpha > 0) & (delta != 0)
    scores = permuted.mul_(delta).div_(-LOSS_SCALE).masked_fill_(~legal, -torch.inf)
    rng = np.random.default_rng(sample_seed)
    trial = rng.choice(scores.numel(), min(2 * SCORE_SAMPLE, scores.numel()), replace=False)
    indices = torch.from_numpy(trial).to(DEVICE)
    values = scores.flatten()[indices]
    sample = values[torch.isfinite(values)][:SCORE_SAMPLE].cpu().numpy()
    if len(sample) < SCORE_SAMPLE:
        legal_idx = torch.nonzero(legal.flatten(), as_tuple=True)[0]
        picked = rng.choice(len(legal_idx), min(SCORE_SAMPLE, len(legal_idx)), replace=False)
        sample = scores.flatten()[legal_idx[torch.from_numpy(picked).to(DEVICE)]].cpu().numpy()
    removal = []
    if want_removal:
        removal = e16.core.group_top(scores.masked_fill(base == 0, -torch.inf), code, layer, projection, 8)
    top = e16.core.group_top(scores, code, layer, projection, 4)
    return top, removal, sample


def gradient(ctx, method, lm_sequences, items, previous, sample_seed):
    model, book, tokenizer = ctx.model, ctx.book, ctx.tokenizer
    started = time.perf_counter()
    model.requires_grad_(False)
    for param in book.weights.values():
        param.requires_grad_(True)
    if model.config.attention_dropout:
        raise RuntimeError("expected zero attention dropout")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    torch.cuda.reset_peak_memory_stats()
    is_lm, is_decision = method == "lm_ce", method == "decision_ce"
    if is_lm:
        records, batch_size = lm_sequences, 4
        denom = sum(len(seq) - 1 for seq in records)
    else:
        records, batch_size = items, (4 if is_decision else 8)
        denom = len(items)
    pad = tokenizer.pad_token_id
    num_tokens = backwards = 0
    fit_loss = 0.0
    rows, removals = defaultdict(list), defaultdict(list)
    raw, samples, dots = {}, [], defaultdict(float)
    norm2 = 0.0
    try:
        with book.applied(book.q0):
            for offset in range(0, len(records), batch_size):
                batch = records[offset:offset + batch_size]
                if is_decision:
                    losses, choices, output = e16.decision_batch_loss(model, batch, tokenizer, with_grad=True)
                    loss = losses.sum()
                    num_tokens += sum(len(item["prefix_token_ids"]) + len(choice)
                                      for item in batch for choice in item["choice_token_ids"])
                    del choices, output, losses
                else:
                    if is_lm:
                        seqs = batch
                    else:
                        seqs = [row["full_token_ids"] for row in batch]
                        answers = [row["gold_answer_token_ids"] for row in batch]
                        prefixes = [seq[:-len(answer)] for seq, answer in zip(seqs, answers)]
                    ids, mask, lengths = e16.pad_batch(seqs, pad, DEVICE)
                    logits = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
                    if is_lm:
                        loss, _ = e16.seq_ce_sum(logits, seqs, lengths)
                    else:
                        loss = -torch.stack(e16.answer_log_scores(logits, seqs, lengths, prefixes, answers)).sum()
                    num_tokens += sum(n - 1 for n in lengths)
                    del logits, ids, mask
                (loss * (LOSS_SCALE / denom)).backward()
                fit_loss += float(loss.detach()) / denom
                backwards += 1
                del loss
                if backwards % 16 == 0:
                    print(f"  {method} microbatch {backwards}, records {min(offset + len(batch), len(records))}/{len(records)}", flush=True)
        for order, (key, param) in enumerate(sorted(book.weights.items())):
            if param.grad is None or not torch.isfinite(param.grad).all():
                raise RuntimeError(f"{method} missing or nonfinite gradient: {key}")
            grad = param.grad.detach()
            vec = grad.flatten().float()
            norm2 += float(torch.dot(vec, vec))
            for prev, snapshot in previous.items():
                other = snapshot["raw"][key].to(DEVICE).flatten().float()
                dots[prev] += float(torch.dot(vec, other))
            del vec
            if not is_decision:
                raw[key] = grad.cpu()
            top, removal, score_sample = score_module(ctx, key, grad, sample_seed + order, is_lm)
            rows[key[0]].extend(top)
            removals[key[0]].extend(removal)
            samples.append(score_sample)
            param.grad = None
    finally:
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        model.gradient_checkpointing_disable()
        model.eval()
    torch.cuda.synchronize()
    if norm2 <= 0 or not math.isfinite(fit_loss):
        raise RuntimeError(f"invalid {method} gradient snapshot")
    profile = {"seconds": time.perf_counter() - started, "snapshot_count": 1,
               "microbatch_backwards": backwards, "forward_tokens": num_tokens,
               "loss_denominator": denom, "fit_loss": fit_loss,
               "gradient_norm": math.sqrt(norm2) / LOSS_SCALE, **e16.e09.profile_peak()}
    print(f"  {method} profile {profile}", flush=True)
    return {"rows": rows, "removals": removals, "raw": raw, "norm2": norm2,
            "dots": dots, "scores": np.concatenate(samples), "profile": profile}


def build_window(ctx, key, items, lm_sequences, out, provenance):
    path = out / f"{key}_endpoints.json"
    record = e16.read_json(path)
    if record:
        if record["provenance"] != provenance:
            raise RuntimeError(f"resume provenance changed for {key}")
        for row in record["endpoints"].values():
            if e16.canonical_state_tag(ctx.book, [tuple(a) for a in row["actions"]]) != row["tag"]:
                raise RuntimeError(f"resume state changed for {key}")
        return record
    snapshots, endpoints, coordinates, diag = {}, {}, {}, {}
    for method in METHODS:
        print(f"{key}: {method} Q0 gradient", flush=True)
        snapshot = gradient(ctx, method, lm_sequences, items, snapshots, SEED + 2000)
        actions = [a for layer in sorted(ctx.book.codes)
                   for a in e16.core.rank(snapshot["rows"][layer])[:4]]
        if len(actions) != 128 or any(sum(a[0] == l for a in actions) != 4 for l in range(32)):
            raise RuntimeError(f"{key}/{method} did not produce four edits in all 32 layers")
        tag = e16.canonical_state_tag(ctx.book, actions)
        coordinates[method] = {tuple(a[:4]) for a in actions}
        endpoints[method] = {"tag": tag, "profile": snapshot["profile"], **ctx.book.states[tag]}
        for prev, other in snapshots.items():
            sample_a, sample_b = other["scores"], snapshot["scores"]
            a, b = coordinates[prev], coordinates[method]
            diag[f"{prev}_vs_{method}"] = {
                "full_qk_gradient_cosine": snapshot["dots"][prev] / math.sqrt(snapshot["norm2"] * other["norm2"]),
                "legal_score_spearman": float(spearmanr(sample_a, sample_b).statistic),
                "legal_score_sign_agreement": float(np.mean(np.sign(sample_a) == np.sign(sample_b))),
                "legal_score_sample_n": len(sample_a),
                "top128_intersection": len(a & b), "top128_jaccard": len(a & b) / len(a | b),
            }
        snapshots[method] = snapshot

    removal_pool = {layer: e16.core.rank(rows)[:8]
                    for layer, rows in snapshots["lm_ce"]["removals"].items()}
    selection = e16.e10.Selection(ctx, ctx.zero)
    path_info = selection.staged(e16.e10.blocks(removal_pool, e16.e10.PROGRESSIVE))
    selected = path_info["selected"]
    state = ctx.book.states[selected]
    selected = e16.canonical_state_tag(ctx.book, state["actions"])
    endpoints["removal_sdc"] = {"tag": selected, "path": path_info,
                                "selection_nll": selection.nll[path_info["selected"]], **state}
    record = {"provenance": provenance, "endpoints": endpoints, "gradient_diagnostics": diag}
    e16.atomic_json(path, record)
    print(f"{key} frozen {[(m, v['tag'][:12], v['changed']) for m, v in endpoints.items()]}", flush=True)
    return record


def evaluate(ctx, source, out, q0, windows, items):
    ordered = dict.fromkeys([q0] + [row["tag"] for w in windows.values() for row in w["endpoints"].values()])
    stage1.DOC_IDS = e16.read_json(source / "dev_task_doc_ids.json")
    q0_path = source / "stage1/stage1_task_scores.jsonl.gz"
    previous, expected = stage1.load_progress(q0_path, stage1.DOC_IDS)
    cache_dir = out / "downstream"
    cache_dir.mkdir(exist_ok=True)
    loss_path = out / "pilot_validation_losses.json"
    losses = e16.read_json(loss_path, {})
    lm = None
    torch.cuda.empty_cache()
    for i, tag in enumerate(ordered, 1):
        if tag not in losses:
            with ctx.book.applied(tag):
                losses[tag] = {"lm_nll": float(ctx.score(ctx.held["w2"])),
                               "answer_ce": e16.capability_answer_loss(ctx.model, items, ctx.tokenizer)["loss"],
                               "decision_ce": e16.decision_loss(ctx.model, items, ctx.tokenizer)["loss"]}
            e16.atomic_json(loss_path, losses)
        print(f"Pilot evaluation {i}/{len(ordered)} {tag} validation={losses[tag]}", flush=True)
        ledger = cache_dir / f"{tag}.jsonl.gz"
        if ledger.exists():
            progress, _ = stage1.load_progress(ledger, stage1.DOC_IDS)
            if set(progress) != {(tag, t) for t in stage1.TASKS}:
                raise RuntimeError(f"incomplete committed task ledger {tag}")
            continue
        tmp = ledger.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        progress = {}
        for task in stage1.TASKS:
            row = previous.get((tag, task))
            if row:
                stage1.add_task_row(tmp, progress, expected, tag, task, row["scores"],
                                    "E16A_stage1_compatible_cache", str(q0_path))
        missing = [task for task in stage1.TASKS if (tag, task) not in progress]
        if missing:
            if lm is None:
                e16.orig.downstream.patch_lm_eval_text_only_imports()
                from lm_eval.models.huggingface import HFLM
                lm = HFLM(pretrained=ctx.model, tokenizer=ctx.tokenizer, batch_size=8,
                          max_length=2048, add_bos_token=False)
            stage1.score_missing_tasks(ctx, lm, tag, missing, e16, tmp, progress, expected)
        tmp.replace(ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "out", "plan"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    e16.set_seed(SEED)
    prepare(args.root, args.source, args.out, args.plan)
    grouped = defaultdict(list)
    for row in e16.read_gzip_jsonl(args.out / "pilot_capability.jsonl.gz"):
        grouped[row["set"]].append(row["example"])
    lm_sequences = freeze_lm_windows(args.root, args.out, grouped)
    print("Pilot LM fit windows frozen; excluded all 128 PT2 calibration ranges", flush=True)
    print("Loading frozen Llama-2-7B PT2 Q0", flush=True)
    ctx = e16.e10.load_llama(args.root, args.out)
    source_scores = args.source / "e16a_selector_scores.json"
    stage_analysis = e16.read_json(args.source / "stage1/stage1_analysis.json")
    if e16.SHA(source_scores) != stage_analysis["selector_scores_sha256"]:
        raise RuntimeError("historical selector ledger changed")
    q0 = e16.canonical_state_tag(ctx.book, [])
    ctx.zero = e16.read_json(source_scores)[q0]["lm_nll"]
    provenance = {"q0": q0, "script_sha256": e16.SHA(Path(__file__)),
                  "plan_sha256": e16.SHA(args.plan),
                  "data_sha256": e16.SHA(args.out / "pilot_data_manifest.json"),
                  "lm_windows_sha256": e16.SHA(args.out / "pilot_lm_windows.json"),
                  "selector_sha256": e16.SHA(source_scores),
                  "stage1_cache_sha256": e16.SHA(args.source / "stage1/stage1_task_scores.jsonl.gz"),
                  "downstream_doc_ids_sha256": e16.SHA(args.source / "dev_task_doc_ids.json")}
    windows = {key: build_window(ctx, key, grouped[key], lm_sequences[key], args.out, provenance)
               for key in WINDOWS}
    package = {"status": "frozen", "provenance": provenance,
               "windows": {k: e16.SHA(args.out / f"{k}_endpoints.json") for k in WINDOWS}}
    path = args.out / "pilot_frozen_endpoints.json"
    if path.exists() and e16.read_json(path) != package:
        raise RuntimeError("published endpoint manifest changed")
    e16.atomic_json(path, package)
    print("Pilot endpoints frozen; starting validation and downstream evaluation", flush=True)
    evaluate(ctx, args.source, args.out, q0, windows, grouped["validation"])
    print("Pilot evaluation complete", flush=True)


if __name__ == "__main__":
    main()
