#!/usr/bin/env python3
"""RQ1-E16: capability-aligned data, objectives, and model selection.

The script reuses the frozen Llama-2-7B PT2 codebook and E09-E15 sparse-state
archives.  It is resumable by phase and stores compact state/evaluation ledgers.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from scipy.stats import spearmanr
from transformers import set_seed

import cegsp_rq1_e14_gradient_audit as core

e10, e09, orig = core.e10, core.e09, core.orig
READ, WRITE, SHA = core.READ, core.WRITE, core.SHA
DEVICE = core.DEVICE
FIT_IDS = (0, 17, 33, 49, 65, 81)
CAP_SOURCES = ("commonsense_qa", "cosmos_qa", "qasc", "social_i_qa")
DEV_TASKS = ("piqa", "arc_easy", "hellaswag", "winogrande")
CONFIRM_TASKS = ("arc_challenge", "mmlu", "gsm8k")
METHODS = ("lm_match_b", "lm_match_d", "cap_full", "cap_answer", "cap_decision")
METHOD_LABELS = {
    "lm_match_b": "A_LM_token_matched",
    "lm_match_d": "A_cost_matched",
    "cap_full": "B_cap_full_text_CE",
    "cap_answer": "C_cap_answer_only_CE",
    "cap_decision": "D_cap_decision_CE",
}
CAP_BUDGETS = (1, 2, 4, 6, 8)
CAP_LIMIT = 256
SEED = 20261129
TASK_COUNTS = {"piqa": 1838, "arc_easy": 2376, "hellaswag": 1024, "winogrande": 1267}


def canonical_state_tag(book, actions):
    """Map the empty edit set to the frozen Q0 model-state hash."""
    if actions:
        return book.register(actions)
    # The upstream state_id(q0, []) is an edit-ledger hash, distinct from the
    # frozen checkpoint hash. Keep Q0 directly addressable by StateBook.applied.
    book.sparse.setdefault(book.q0, [])
    book.states.setdefault(book.q0, {
        "actions": [], "changed": 0, "additions": 0, "removals": 0,
        "layer_counts": {}, "predicted_gain": 0.0,
    })
    return book.q0


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else default


def append_gzip_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "at", encoding="utf-8", compresslevel=2) as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def read_gzip_jsonl(path):
    path = Path(path)
    if not path.is_file():
        return []
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def norm_text(text):
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return " ".join(re.sub(r"[^\w]+", " ", text, flags=re.UNICODE).split())


def item_fingerprint(question, choices):
    payload = norm_text(question) + "\n" + "\n".join(sorted(norm_text(x) for x in choices))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def rows_from_dataset(repo, config=None, trust_remote_code=True):
    kwargs = {"trust_remote_code": trust_remote_code}
    if config:
        ds = load_dataset(repo, config, **kwargs)
    else:
        ds = load_dataset(repo, **kwargs)
    return ds


def raw_choice_record(source, split, index, row):
    def choice_list(value):
        if isinstance(value, dict):
            labels, texts = value.get("label", []), value.get("text", [])
            return [(str(label), str(text)) for label, text in zip(labels, texts)]
        return [(chr(ord("A") + n), str(text)) for n, text in enumerate(value or [])]

    if source == "commonsense_qa":
        question = row["question"]
        if isinstance(question, dict):
            question = question.get("stem", "")
        choices = choice_list(row["choices"])
        answer = str(row["answerKey"])
    elif source == "openbookqa":
        question = row.get("question_stem", row.get("question", ""))
        choices = choice_list(row["choices"])
        answer = str(row["answerKey"])
    elif source == "qasc":
        question = row.get("formatted_question") or row.get("question", "")
        choices = choice_list(row["choices"])
        answer = str(row["answerKey"])
    elif source == "cosmos_qa":
        context = str(row.get("context", "")).strip()
        stem = str(row.get("question", "")).strip()
        question = (context + "\n" + stem).strip()
        choices = [(chr(ord("A") + n), str(row[f"answer{n}"])) for n in range(4)]
        label = row["label"]
        answer = chr(ord("A") + int(label)) if isinstance(label, (int, np.integer)) else str(label)
    elif source == "social_i_qa":
        context = str(row.get("context", "")).strip()
        question = str(row.get("question", "")).strip()
        question = (context + "\n" + question).strip()
        choices = [(chr(ord("A") + n), str(row[f"answer{x}"]))
                   for n, x in enumerate(("A", "B", "C"))]
        answer = str(row["label"])
        if answer.isdigit():
            answer = chr(ord("A") + int(answer) - 1)
    else:
        raise ValueError(source)
    labels = [label for label, _ in choices]
    if answer not in labels:
        raise ValueError(f"{source}/{split}/{index}: answer {answer!r} not in {labels}")
    texts = [text.strip() for _, text in choices]
    if not question or len(texts) < 2 or any(not x for x in texts):
        raise ValueError(f"invalid QA row {source}/{split}/{index}")
    uid = str(row.get("id", row.get("qid", row.get("question_id", index))))
    return {"uid": f"{source}:{split}:{uid}", "source": source, "source_split": split,
            "question": str(question).strip(), "choices": texts,
            "choice_labels": labels, "gold": labels.index(answer),
            "fingerprint": item_fingerprint(question, texts)}


def eval_record(task, row):
    if task == "piqa":
        return row.get("goal", ""), [row.get("sol1", ""), row.get("sol2", "")]
    if task.startswith("arc_"):
        q = row.get("question", "")
        if isinstance(q, dict):
            q = q.get("stem", "")
        choices = row.get("choices", {})
        return q, choices.get("text", []) if isinstance(choices, dict) else []
    if task == "hellaswag":
        ctx = str(row.get("ctx_a", "")) + " " + str(row.get("ctx_b", "")).capitalize()
        ctx = ctx.strip().replace(" [title]", ". ")
        ctx = re.sub(r"\[.*?\]", "", ctx).replace("  ", " ")
        activity = str(row.get("activity_label", "")).strip()
        question = (activity + ": " + ctx).strip(": ")
        choices = []
        for ending in row.get("endings", []):
            ending = str(ending).strip().replace(" [title]", ". ")
            ending = re.sub(r"\[.*?\]", "", ending).replace("  ", " ")
            choices.append(ending)
        return question, choices
    if task == "winogrande":
        return row.get("sentence", ""), [row.get("option1", ""), row.get("option2", "")]
    if task == "mmlu":
        return row.get("question", ""), row.get("choices", [])
    if task == "gsm8k":
        return row.get("question", ""), [row.get("answer", "")]
    raise ValueError(task)


def load_eval_text_hashes(out):
    """Load benchmark problem/answer text from every dataset split for leakage filtering."""
    cache_file = Path(out) / "benchmark_text_dedup_manifest.json"
    question_hashes, full_hashes = set(), set()
    sources = [
        ("piqa", "baber/piqa", None),
        ("arc_easy", "allenai/ai2_arc", "ARC-Easy"),
        ("arc_challenge", "allenai/ai2_arc", "ARC-Challenge"),
        ("hellaswag", "Rowan/hellaswag", None),
        ("winogrande", "allenai/winogrande", "winogrande_xl"),
        ("mmlu", "cais/mmlu", "all"),
        ("gsm8k", "gsm8k", "main"),
    ]
    manifest = {"datasets": {}, "normalization": "Unicode NFKC; lowercase; non-word separators to spaces; exact hash"}
    for task, repo, config in sources:
        print(f"E16 overlap scan: {task} from {repo}/{config or 'default'}", flush=True)
        ds = rows_from_dataset(repo, config)
        splits = ds.keys() if hasattr(ds, "keys") else ("train",)
        records = 0
        for split in splits:
            part = ds[split] if hasattr(ds, "__getitem__") else ds
            for row in part:
                question, choices = eval_record(task, row)
                qn = norm_text(question)
                if not qn:
                    continue
                question_hashes.add(hashlib.sha256(qn.encode()).hexdigest())
                full_hashes.add(item_fingerprint(question, choices))
                records += 1
        manifest["datasets"][task] = {"repo": repo, "config": config, "splits": list(splits),
                                       "records_scanned": records}
    manifest["unique_question_hashes"] = len(question_hashes)
    manifest["unique_problem_answer_hashes"] = len(full_hashes)
    manifest["manifest_sha256"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    atomic_json(cache_file, manifest)
    return question_hashes, full_hashes, manifest


def build_capability_data(tokenizer, out, plan_path):
    data_file = Path(out) / "capability_data.jsonl.gz"
    manifest_file = Path(out) / "capability_data_manifest.json"
    old = read_json(manifest_file)
    if data_file.is_file() and old and old.get("plan_sha256") == SHA(plan_path):
        if SHA(data_file) == old["data_sha256"]:
            rows = read_gzip_jsonl(data_file)
            grouped = defaultdict(list)
            for row in rows:
                grouped[row["set"]].append(row["example"])
            return grouped, old

    blocked_q, blocked_full, overlap_manifest = load_eval_text_hashes(out)
    train_by_source, valid_by_source = {}, {}
    source_info = {}
    for source in CAP_SOURCES:
        if source == "commonsense_qa":
            repo, cfg = "tau/commonsense_qa", None
        elif source == "cosmos_qa":
            repo, cfg = "allenai/cosmos_qa", None
        elif source == "qasc":
            repo, cfg = "allenai/qasc", None
        else:
            repo, cfg = "allenai/social_i_qa", None
        print(f"E16 loading capability source: {repo}/{cfg or 'default'}", flush=True)
        ds = rows_from_dataset(repo, cfg)
        clean = {"train": [], "validation": []}
        counts = {"train": len(ds["train"]), "validation": len(ds["validation"])}
        for split in ("train", "validation"):
            for index, raw in enumerate(ds[split]):
                try:
                    item = raw_choice_record(source, split, index, raw)
                except (KeyError, TypeError, ValueError) as exc:
                    raise RuntimeError(f"bad capability row {repo}/{split}/{index}: {exc}") from exc
                qhash = hashlib.sha256(norm_text(item["question"]).encode()).hexdigest()
                if qhash in blocked_q or item["fingerprint"] in blocked_full:
                    continue
                if item["fingerprint"] in source_info:
                    continue
                source_info[item["fingerprint"]] = item["uid"]
                item["set"] = split
                item["question_sha256"] = qhash
                item["choice_token_ids"] = [tokenizer.encode(" " + text, add_special_tokens=False)
                                             for text in item["choices"]]
                labels = ["(" + chr(ord("A") + n) + ") " + text for n, text in enumerate(item["choices"])]
                item["prompt"] = ("Question: " + item["question"] + "\nChoices:\n" +
                                  "\n".join(labels) + "\nAnswer:")
                item["prefix_token_ids"] = tokenizer.encode(item["prompt"], add_special_tokens=False)
                item["gold_answer_token_ids"] = item["choice_token_ids"][item["gold"]]
                item["full_token_ids"] = ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []) + \
                    item["prefix_token_ids"] + item["gold_answer_token_ids"]
                for choice in item["choice_token_ids"]:
                    if not choice:
                        raise RuntimeError(f"empty choice encoding: {item['uid']}")
                clean[split].append(item)
        train_by_source[source] = clean["train"]
        valid_by_source[source] = clean["validation"]
        source_info[source] = {"repo": repo, "config": cfg, "rows_before": counts,
                               "rows_after_exact_target_dedup": {k: len(v) for k, v in clean.items()}}

    # Fixed 256-question capability selector: 64 held-out validation examples per source.
    selector_rows = []
    for source_i, source in enumerate(CAP_SOURCES):
        pool = sorted(valid_by_source[source], key=lambda r: r["uid"])
        rng = random.Random(SEED + 100 + source_i)
        rng.shuffle(pool)
        if len(pool) < 64:
            raise RuntimeError(f"not enough capability validation examples after dedup: {source}={len(pool)}")
        selector_rows.extend({**r, "set": "selector"} for r in pool[:64])

    # Six disjoint fit windows, each balanced across the four source domains.
    fit_windows = {}
    for fit_index in FIT_IDS:
        per_fit = []
        for source_i, source in enumerate(CAP_SOURCES):
            pool = sorted(train_by_source[source], key=lambda r: r["uid"])
            rng = random.Random(SEED + 10000 + fit_index * 101 + source_i)
            rng.shuffle(pool)
            if len(pool) < 64:
                raise RuntimeError(f"not enough capability training examples after dedup: {source}={len(pool)}")
            # Global UID check below guarantees no overlap across windows.
            reserved = {item["uid"] for prior in fit_windows.values() for item in prior}
            pick = next((r for r in pool if r["uid"] not in reserved), None)
            del pick
            # Stable no-replacement stream is created once per source below.
            source_used = set()
            for prior in fit_windows.values():
                source_used.update(x["uid"] for x in prior if x["source"] == source)
            selected = [r for r in pool if r["uid"] not in source_used][:64]
            if len(selected) != 64:
                raise RuntimeError(f"fit window sampling exhausted source {source}")
            per_fit.extend({**r, "set": f"fit{fit_index}", "fit_index": fit_index} for r in selected)
        fit_windows[fit_index] = per_fit

    all_fit_ids = [r["uid"] for rows in fit_windows.values() for r in rows]
    if len(all_fit_ids) != len(set(all_fit_ids)):
        raise RuntimeError("capability fit windows overlap")
    selector_ids = {r["uid"] for r in selector_rows}
    if selector_ids.intersection(all_fit_ids):
        raise RuntimeError("fit and selector capability items overlap")

    payload = []
    for fit_index, rows in fit_windows.items():
        payload.extend({"set": f"fit{fit_index}", "example": r} for r in rows)
    payload.extend({"set": "selector", "example": r} for r in selector_rows)
    with gzip.open(data_file, "wt", encoding="utf-8", compresslevel=3) as f:
        for row in payload:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {
        "status": "frozen", "plan_sha256": SHA(plan_path), "data_sha256": SHA(data_file),
        "seed": SEED, "fit_ids": list(FIT_IDS), "items_per_fit": 256,
        "fit_source_balance": {s: 64 for s in CAP_SOURCES}, "selector_items": 256,
        "selector_source_balance": {s: 64 for s in CAP_SOURCES},
        "fit_windows_pairwise_disjoint": True, "selector_fit_disjoint": True,
        "sources": source_info, "target_overlap_scan": overlap_manifest,
        "fit_uid_sha256": {str(i): hashlib.sha256("\n".join(sorted(r["uid"] for r in fit_windows[i])).encode()).hexdigest()
                            for i in FIT_IDS},
        "selector_uid_sha256": hashlib.sha256("\n".join(sorted(selector_ids)).encode()).hexdigest(),
    }
    atomic_json(manifest_file, manifest)
    grouped = defaultdict(list)
    for row in payload:
        grouped[row["set"]].append(row["example"])
    print("E16 capability data frozen", {k: len(v) for k, v in grouped.items()}, flush=True)
    return grouped, manifest


def read_candidate_sources(root, ctx):
    sources = [
        ("E09", Path(root) / "RQ1-E09-LLAMA-PT2-20261127-42143/frozen_decisions.json", "states", "actions"),
        ("E10", Path(root) / "RQ1-E10-SDCX-20261127-42143/llama/frozen_decisions.json", "states", "actions"),
        ("E11", Path(root) / "RQ1-E11-E12-LLAMA-PT2-20261127-42143/frozen_oracle_decisions.json", "state_actions", None),
        ("E14C", Path(root) / "RQ1-E14C-LLAMA-PT2-20261127-42143/frozen_decisions.json", "states", None),
        ("E15-original", Path(root) / "RQ1-E15-LLAMA-PT2-42151/original/frozen_decisions.json", "states", None),
        ("E15-new", Path(root) / "RQ1-E15-LLAMA-PT2-42151/new/frozen_decisions.json", "states", None),
    ]
    pool, excluded = {}, Counter()
    for name, path, field, nested in sources:
        if not path.is_file():
            raise RuntimeError(f"candidate archive missing: {path}")
        data = READ(path)
        q0 = data.get("q0", data.get("q0_sha256"))
        if q0 != ctx.book.q0:
            raise RuntimeError(f"candidate archive Q0 mismatch: {name}")
        if data.get("status") not in (None, "complete"):
            raise RuntimeError(f"candidate archive incomplete: {name}")
        states = data[field]
        for tag, value in states.items():
            actions = value[nested] if nested else value
            if len(actions) > CAP_LIMIT:
                excluded["over_256"] += 1
                continue
            if any(a[1] not in ("q", "k") for a in actions):
                excluded["outside_qk"] += 1
                continue
            if any(int(a[4]) != 0 and int(a[5]) != 0 for a in actions):
                excluded["sign_flip"] += 1
                continue
            try:
                rebuilt = ctx.book.register([tuple(a) for a in actions])
            except RuntimeError as exc:
                message = str(exc)
                if "illegal QGP action" in message:
                    excluded["illegal_qgp_action_or_edge"] += 1
                    continue
                if "candidate exceeds the common group cap" in message:
                    excluded["over_group_cap"] += 1
                    continue
                raise RuntimeError(f"candidate cannot be reconstructed under frozen Q0/QGP: {name}/{tag}: {message}") from exc
            # Historical files used state_id(q0, []) for the zero-edit state,
            # while E16 uses the checkpoint's Q0 SHA. They are the same model.
            if actions and rebuilt != tag:
                raise RuntimeError(f"state hash failed to rebuild: {name}/{tag}")
            if not actions and tag not in (rebuilt, ctx.book.q0):
                raise RuntimeError(f"empty-state hash is not a known Q0 alias: {name}/{tag}")
            canonical_tag = ctx.book.q0 if not actions else rebuilt
            if not actions:
                canonical_state_tag(ctx.book, actions)
            if len(actions) > CAP_LIMIT:
                raise RuntimeError("candidate edit budget violation")
            row = pool.setdefault(canonical_tag, {"tag": canonical_tag, "actions": actions,
                                                    "sources": [], "fit_ids": []})
            # A state hash represents deployed edits, not source-specific
            # gradient-score metadata. Same edits can carry different scores
            # in separate historical runs, so compare the first six fields.
            prior_edits = sorted(tuple(a[:6]) for a in row["actions"])
            current_edits = sorted(tuple(a[:6]) for a in actions)
            if prior_edits != current_edits:
                raise RuntimeError(f"deduplicated state edit payload differs: {tag}")
            row["sources"].append(name)
        print(f"E16 candidate source {name}: {len(states)} archived states", flush=True)

    # Attach fit-window provenance by finding any state tag referenced in each frozen fit record.
    archives = [READ(path) for _, path, _, _ in sources]
    tags = set(pool)
    empty_aliases = {ctx.book.register([]): ctx.book.q0}
    def collect(node, found):
        if isinstance(node, str):
            candidate_tag = empty_aliases.get(node, node)
            if candidate_tag in tags:
                found.add(candidate_tag)
        elif isinstance(node, dict):
            for value in node.values():
                collect(value, found)
        elif isinstance(node, list):
            for value in node:
                collect(value, found)
    for archive in archives:
        fits = archive.get("fits", {})
        for fit_id, record in fits.items():
            found = set()
            collect(record, found)
            for tag in found:
                pool[tag]["fit_ids"].append(int(fit_id))
    for row in pool.values():
        row["sources"] = sorted(set(row["sources"]))
        row["fit_ids"] = sorted(set(row["fit_ids"]))
    canonical_state_tag(ctx.book, [])
    pool.setdefault(ctx.book.q0, {"tag": ctx.book.q0, "actions": [], "sources": ["Q0"], "fit_ids": list(FIT_IDS)})
    if "Q0" not in pool[ctx.book.q0]["sources"]:
        pool[ctx.book.q0]["sources"].append("Q0")
    tags = list(pool)
    if len(tags) != 305:
        print(f"E16 frozen candidate count differs from local preflight: {len(tags)}", flush=True)
    result = {"status": "frozen", "q0": ctx.book.q0, "candidate_count": len(tags),
              "states": pool, "excluded_counts": dict(excluded),
              "sources": {name: {"path": str(path), "sha256": SHA(path)} for name, path, _, _ in sources},
              "state_order": sorted(tags)}
    return result


def freeze_inputs(ctx, args):
    data_path = Path(args.out) / "candidate_pool.json"
    manifest_path = Path(args.out) / "candidate_pool_manifest.json"
    existing = read_json(manifest_path)
    if data_path.is_file() and existing and existing.get("plan_sha256") == SHA(args.plan):
        if SHA(data_path) == existing["pool_sha256"]:
            pool = READ(data_path)
            for tag, row in pool["states"].items():
                if canonical_state_tag(ctx.book, [tuple(a) for a in row["actions"]]) != tag:
                    raise RuntimeError(f"resumed candidate state mismatch {tag}")
            return pool, existing
    pool = read_candidate_sources(args.root, ctx)
    WRITE(data_path, pool)
    manifest = {"status": "frozen", "plan_sha256": SHA(args.plan), "pool_sha256": SHA(data_path),
                "candidate_count": pool["candidate_count"], "q0": ctx.book.q0,
                "exclusions": pool["excluded_counts"], "sources": pool["sources"]}
    atomic_json(manifest_path, manifest)
    return pool, manifest


def make_prompt(item):
    return item["prompt"]


def encoded_sequences(item, tokenizer):
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    prefix = item.get("prefix_token_ids") or tokenizer.encode(make_prompt(item), add_special_tokens=False)
    choices = item.get("choice_token_ids") or [tokenizer.encode(" " + x, add_special_tokens=False)
                                                for x in item["choices"]]
    return prefix, choices, bos


def pad_batch(sequences, pad_id, device):
    lengths = [len(x) for x in sequences]
    if not sequences or min(lengths) <= 1:
        raise RuntimeError("empty token sequence in E16 objective")
    width = max(lengths)
    ids = torch.full((len(sequences), width), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((len(sequences), width), dtype=torch.long, device=device)
    for i, seq in enumerate(sequences):
        ids[i, :len(seq)] = torch.as_tensor(seq, dtype=torch.long, device=device)
        mask[i, :len(seq)] = 1
    return ids, mask, lengths


def seq_ce_sum(logits, sequences, lengths):
    total = logits.new_zeros((), dtype=torch.float32)
    count = 0
    for i, (seq, length) in enumerate(zip(sequences, lengths)):
        target = torch.as_tensor(seq[1:length], device=logits.device, dtype=torch.long)
        total = total + F.cross_entropy(logits[i, :length-1].float(), target, reduction="sum")
        count += length - 1
    return total, count


def answer_log_scores(logits, sequences, lengths, prefixes, continuations, average=True):
    scores = []
    for i, (length, prefix, continuation) in enumerate(zip(lengths, prefixes, continuations)):
        n = len(continuation)
        start = len(prefix) - 1
        if n <= 0 or start < 0 or start + n > length - 1:
            raise RuntimeError("answer continuation span is invalid")
        target = torch.as_tensor(continuation, device=logits.device, dtype=torch.long)
        token_logits = logits[i, start:start+n].float()
        lp = F.log_softmax(token_logits, dim=-1).gather(1, target[:, None]).squeeze(1)
        scores.append(lp.mean() if average else lp.sum())
    return scores


def decision_batch_loss(model, items, tokenizer, device=DEVICE, with_grad=False):
    flat_sequences, owners, prefixes, continuations = [], [], [], []
    golds, n_choices = [], []
    for owner, item in enumerate(items):
        prefix, choices, bos = encoded_sequences(item, tokenizer)
        if bos and (not prefix or prefix[0] != bos[0]):
            full_prefix = bos + prefix
        else:
            full_prefix = prefix
        n_choices.append(len(choices))
        golds.append(int(item["gold"]))
        for choice in choices:
            flat_sequences.append(full_prefix + choice)
            owners.append(owner)
            prefixes.append(full_prefix)
            continuations.append(choice)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids, mask, lengths = pad_batch(flat_sequences, pad_id, device)
    result = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False)
    logits = result.logits
    ans_scores = answer_log_scores(logits, flat_sequences, lengths, prefixes, continuations)
    losses, per_item_scores = [], []
    cursor = 0
    for owner, n in enumerate(n_choices):
        scores = torch.stack(ans_scores[cursor:cursor+n])
        cursor += n
        losses.append(F.cross_entropy(scores[None, :], torch.tensor([golds[owner]], device=device)))
        per_item_scores.append(scores)
    return torch.stack(losses), per_item_scores, result


@torch.no_grad()
def decision_loss(model, items, tokenizer, batch_questions=4):
    model.eval()
    loss_sum, correct = 0.0, 0
    all_margins = []
    for start in range(0, len(items), batch_questions):
        batch = items[start:start+batch_questions]
        losses, scores, result = decision_batch_loss(model, batch, tokenizer, with_grad=False)
        loss_sum += float(losses.sum())
        for row, item in zip(scores, batch):
            correct += int(int(torch.argmax(row)) == int(item["gold"]))
            gold = row[int(item["gold"])]
            other = torch.cat((row[:int(item["gold"])], row[int(item["gold"])+1:]))
            all_margins.append(float(gold - other.max()))
        del result, losses, scores
    return {"loss": loss_sum / len(items), "accuracy": correct / len(items),
            "mean_margin": float(np.mean(all_margins)) if all_margins else None}


@torch.no_grad()
def capability_full_loss(model, items, tokenizer, pad_id, batch_size=8):
    model.eval()
    seqs = []
    for item in items:
        prefix, choices, bos = encoded_sequences(item, tokenizer)
        full_prefix = bos + prefix if bos and (not prefix or prefix[0] != bos[0]) else prefix
        seqs.append(full_prefix + choices[int(item["gold"])])
    loss_sum, token_count = 0.0, 0
    for start in range(0, len(seqs), batch_size):
        batch = seqs[start:start+batch_size]
        ids, mask, lengths = pad_batch(batch, pad_id, DEVICE)
        logits = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
        loss, n = seq_ce_sum(logits, batch, lengths)
        loss_sum += float(loss)
        token_count += n
    return {"loss": loss_sum / token_count, "target_tokens": token_count}


@torch.no_grad()
def capability_answer_loss(model, items, tokenizer, batch_size=8):
    model.eval()
    seqs, prefixes, answers = [], [], []
    for item in items:
        prefix, choices, bos = encoded_sequences(item, tokenizer)
        full_prefix = bos + prefix if bos and (not prefix or prefix[0] != bos[0]) else prefix
        answer = choices[int(item["gold"])]
        seqs.append(full_prefix + answer)
        prefixes.append(full_prefix)
        answers.append(answer)
    loss_sum = 0.0
    for start in range(0, len(seqs), batch_size):
        bseq = seqs[start:start+batch_size]
        bpre = prefixes[start:start+batch_size]
        bans = answers[start:start+batch_size]
        ids, mask, lengths = pad_batch(bseq, tokenizer.pad_token_id or tokenizer.eos_token_id, DEVICE)
        logits = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
        vals = answer_log_scores(logits, bseq, lengths, bpre, bans)
        loss_sum += float((-torch.stack(vals)).sum())
    return {"loss": loss_sum / len(items), "examples": len(items)}


def encode_cap_rows(items, tokenizer):
    # Ensure tokenized data is deterministic and serialized once for exact resume.
    for item in items:
        if "prefix_token_ids" not in item:
            item["prefix_token_ids"] = tokenizer.encode(item["prompt"], add_special_tokens=False)
            item["choice_token_ids"] = [tokenizer.encode(" " + text, add_special_tokens=False)
                                        for text in item["choices"]]
        item["full_token_ids"] = ([tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []) + \
            item["prefix_token_ids"] + item["choice_token_ids"][int(item["gold"])]
    return items


def full_text_gradient(ctx, items, scale=128.0, batch_size=8):
    model, tokenizer, book = ctx.model, ctx.tokenizer, ctx.book
    seqs = [item["full_token_ids"] for item in items]
    total_tokens = sum(len(x)-1 for x in seqs)
    if total_tokens <= 0:
        raise RuntimeError("empty full-text CE training budget")
    return token_sequence_gradient(ctx, seqs, total_tokens, scale, batch_size, "cap_full")


def answer_only_gradient(ctx, items, scale=128.0, batch_size=8):
    model, tokenizer, book = ctx.model, ctx.tokenizer, ctx.book
    seqs, prefixes, answers = [], [], []
    for item in items:
        prefix, choices, bos = encoded_sequences(item, tokenizer)
        full_prefix = bos + prefix if bos and (not prefix or prefix[0] != bos[0]) else prefix
        ans = choices[int(item["gold"])]
        seqs.append(full_prefix + ans)
        prefixes.append(full_prefix)
        answers.append(ans)
    return answer_only_sequence_gradient(ctx, seqs, prefixes, answers, scale, batch_size)


def token_sequence_gradient(ctx, sequences, denom, scale, batch_size, objective):
    model, book, tokenizer = ctx.model, ctx.book, ctx.tokenizer
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model.requires_grad_(False)
    for param in book.weights.values():
        param.requires_grad_(True)
    if model.config.attention_dropout:
        raise RuntimeError("gradient checkpointing requires zero attention dropout")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    backward_batches = 0
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    try:
        with book.applied(book.q0):
            for offset in range(0, len(sequences), batch_size):
                batch = sequences[offset:offset+batch_size]
                ids, mask, lengths = pad_batch(batch, pad_id, DEVICE)
                logits = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
                loss, _ = seq_ce_sum(logits, batch, lengths)
                (loss * (scale / denom)).backward()
                backward_batches += 1
                del logits, loss, ids, mask
        snapshot = collect_gradient_rows(ctx, scale, backward_batches, objective, total_forward_tokens=denom)
    finally:
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        model.gradient_checkpointing_disable()
        model.eval()
    torch.cuda.synchronize()
    snapshot["profile"].update({"seconds": time.perf_counter()-start, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                                "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30})
    return snapshot


def answer_only_sequence_gradient(ctx, sequences, prefixes, answers, scale, batch_size):
    model, book, tokenizer = ctx.model, ctx.book, ctx.tokenizer
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model.requires_grad_(False)
    for param in book.weights.values():
        param.requires_grad_(True)
    if model.config.attention_dropout:
        raise RuntimeError("gradient checkpointing requires zero attention dropout")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    backward_batches = 0
    try:
        with book.applied(book.q0):
            for offset in range(0, len(sequences), batch_size):
                bseq = sequences[offset:offset+batch_size]
                bpre = prefixes[offset:offset+batch_size]
                bans = answers[offset:offset+batch_size]
                ids, mask, lengths = pad_batch(bseq, tokenizer.pad_token_id or tokenizer.eos_token_id, DEVICE)
                logits = model(input_ids=ids[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
                vals = answer_log_scores(logits, bseq, lengths, bpre, bans)
                loss = -torch.stack(vals).sum() / len(sequences)
                (loss * scale).backward()
                backward_batches += 1
                del logits, vals, loss, ids, mask
        forward_tokens = sum(len(s)-1 for s in sequences)
        snapshot = collect_gradient_rows(ctx, scale, backward_batches, "cap_answer", forward_tokens)
    finally:
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        model.gradient_checkpointing_disable()
        model.eval()
    torch.cuda.synchronize()
    snapshot["profile"].update({"seconds": time.perf_counter()-start, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                                "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30})
    return snapshot


def decision_gradient(ctx, items, scale=128.0, batch_questions=4):
    model, book, tokenizer = ctx.model, ctx.book, ctx.tokenizer
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    model.requires_grad_(False)
    for param in book.weights.values():
        param.requires_grad_(True)
    if model.config.attention_dropout:
        raise RuntimeError("gradient checkpointing requires zero attention dropout")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    choices_seen, input_tokens, backward_batches = 0, 0, 0
    try:
        with book.applied(book.q0):
            for offset in range(0, len(items), batch_questions):
                batch = items[offset:offset+batch_questions]
                losses, _, result = decision_batch_loss(model, batch, tokenizer, with_grad=True)
                (losses.sum() * (scale / len(items))).backward()
                backward_batches += 1
                for item in batch:
                    prefix, options, bos = encoded_sequences(item, tokenizer)
                    full_prefix = bos + prefix if bos and (not prefix or prefix[0] != bos[0]) else prefix
                    choices_seen += len(options)
                    input_tokens += sum(len(full_prefix) + len(option) - 1 for option in options)
                del result, losses
        snapshot = collect_gradient_rows(ctx, scale, backward_batches, "cap_decision", input_tokens)
        snapshot["profile"]["choice_candidates"] = choices_seen
    finally:
        model.zero_grad(set_to_none=True)
        model.requires_grad_(False)
        model.gradient_checkpointing_disable()
        model.eval()
    torch.cuda.synchronize()
    snapshot["profile"].update({"seconds": time.perf_counter()-start, "peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
                                "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30})
    return snapshot


def collect_gradient_rows(ctx, scale, backward_batches, objective, total_forward_tokens):
    rows = defaultdict(list)
    for (layer, proj), param in ctx.book.weights.items():
        if param.grad is None:
            raise RuntimeError(f"missing gradient for {layer}/{proj}")
        code = ctx.book.codes[layer][proj]
        grad = param.grad.detach().index_select(1, ctx.book.perms[layer][proj].to(DEVICE)).reshape_as(code.T).float()
        param.grad = None
        if not torch.isfinite(grad).all():
            raise RuntimeError(f"nonfinite E16 gradient for {layer}/{proj}")
        base = code.T.to(DEVICE)
        mu, alpha = code.mu.to(DEVICE), code.alpha.to(DEVICE)
        sign = torch.where(code.fp_padded.to(DEVICE) >= mu, 1, -1)
        target = torch.where(base != 0, 0, sign)
        base_value = (mu + alpha * base).to(param.dtype).float()
        next_value = (mu + alpha * target).to(param.dtype).float()
        delta = next_value - base_value
        valid = code.valid.to(DEVICE) & (alpha > 0) & (delta != 0)
        score = (grad * delta / -scale).masked_fill(~valid, -torch.inf)
        values, offsets = orig.two_best(score)
        values, offsets = values.flatten().cpu().numpy(), offsets.flatten().cpu().numpy()
        groups, picked = Counter(), []
        for flat_idx in orig.stable_top(values, 128):
            val = float(values[flat_idx])
            if not math.isfinite(val) or val <= 0:
                continue
            if groups[int(flat_idx)] >= 2:
                continue
            row, block = divmod(int(flat_idx) // 2, code.T.shape[1])
            offset = int(offsets[flat_idx])
            old = int(code.T[row, block, offset])
            new = 0 if old else int(sign[row, block, offset])
            picked.append((layer, proj, row, block * 128 + offset, old, new, val))
            groups[int(flat_idx)] += 1
            if len(picked) >= 64:
                break
        rows[layer].extend(picked)
    for layer in rows:
        rows[layer].sort(key=lambda a: (-a[6], *a[:6]))
    return {"rows": dict(rows), "profile": {"anchor": ctx.book.q0, "objective": objective,
            "backwards": backward_batches, "forward_tokens": int(total_forward_tokens),
            "positive_candidates_by_layer": {str(k): len(v) for k,v in sorted(rows.items())}}}


def token_budget_lm_gradient(ctx, token_ids, total_targets, scale=128.0, batch_tokens=512):
    # Construct contiguous one-token-shifted sequences with exactly total_targets labels.
    sequences, pos, remain = [], 0, total_targets
    while remain:
        target_count = min(batch_tokens, remain)
        seq = token_ids[pos:pos+target_count+1]
        if len(seq) != target_count + 1:
            raise RuntimeError("WikiText-2 train token budget exceeds available tokens")
        sequences.append(seq.tolist())
        pos += target_count
        remain -= target_count
    return token_sequence_gradient(ctx, sequences, total_targets, scale, 4, "lm_ce")


def tokenize_general_text(ctx, max_targets):
    words = core.orig.common.joined_text(core.orig.common.load_dataset("wikitext", "wikitext-2-raw-v1", split="train"))
    ids = ctx.tokenizer(words, add_special_tokens=False, return_tensors="pt")["input_ids"][0].cpu()
    if ids.numel() < max_targets + max_targets // 512 + 4:
        raise RuntimeError("WikiText-2 train has too few tokens for E16 cost matching")
    return ids


def build_layer_balanced_states(ctx, snapshot):
    base = canonical_state_tag(ctx.book, [])
    per_layer = snapshot["rows"]
    layers = sorted(per_layer)
    states = {0: {"tag": base, "actions": [], "edits": 0}}
    max_per_layer = min(8, min((len(per_layer[l]) for l in layers), default=0))
    if max_per_layer == 0:
        return states
    for per in CAP_BUDGETS:
        if per > max_per_layer:
            continue
        actions = [tuple(a) for layer in layers for a in per_layer[layer][:per]]
        tag = canonical_state_tag(ctx.book, actions)
        states[per * len(layers)] = {"tag": tag, "actions": actions, "edits": len(actions)}
    return states


def select_from_pool(ctx, tokens, items, rows, lm_cache, cap_cache):
    records = []
    for edits, candidate in sorted(rows.items()):
        tag = candidate["tag"]
        if tag not in lm_cache:
            with ctx.book.applied(tag):
                lm_cache[tag] = float(ctx.score(ctx.val))
        if tag not in cap_cache:
            with ctx.book.applied(tag):
                cap_cache[tag] = decision_loss(ctx.model, items, ctx.tokenizer)["loss"]
        records.append({"tag": tag, "edits": int(edits), "lm_nll": lm_cache[tag], "cap_ce": cap_cache[tag]})
    lm_selected = min(records, key=lambda r: (r["lm_nll"], r["edits"], r["tag"]))
    cap_selected = min(records, key=lambda r: (r["cap_ce"], r["edits"], r["tag"]))
    return {"candidates": records, "selected_lm": lm_selected, "selected_cap": cap_selected}


def load_e15_removal(ctx, root):
    result = {}
    for cohort in ("original", "new"):
        path = Path(root) / "RQ1-E15-LLAMA-PT2-42151" / cohort / "frozen_decisions.json"
        dec = READ(path)
        if dec.get("q0") != ctx.book.q0:
            raise RuntimeError("E15 baseline Q0 mismatch")
        for fit_id in dec["fits"]:
            fit = dec["fits"][fit_id]
            tag = fit["methods"]["removal_sdc"]["tag"]
            result[int(fit_id)] = tag
            if canonical_state_tag(ctx.book, [tuple(a) for a in dec["states"][tag]]) != tag:
                raise RuntimeError(f"E15 Removal SDC state mismatch: {fit_id}")
    return result


def task_sample_values(raw, task, metric):
    values, keys = [], []
    for sample in raw["samples"][task]:
        key = sample.get("doc_hash")
        if key is None:
            key = str(sample.get("doc_id", len(keys)))
        if key in keys:
            key = f"{key}:{sample.get('doc_id', len(keys))}"
        values.append(float(sample[metric]))
        keys.append(key)
    if not values:
        raise RuntimeError(f"lm-eval returned no samples for {task}")
    aggregate_keys = [k for k in raw["results"][task] if k.startswith(metric + ",")]
    if aggregate_keys and abs(float(np.mean(values)) - float(raw["results"][task][aggregate_keys[0]])) > 1e-8:
        raise RuntimeError(f"lm-eval sample mean differs from aggregate for {task}")
    return keys, values


def score_dev_tasks(ctx, lm, out, tag):
    orig.downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    common = dict(model=lm, num_fewshot=0, bootstrap_iters=0, log_samples=True,
                  random_seed=orig.SEED, numpy_random_seed=orig.SEED,
                  torch_random_seed=orig.SEED, fewshot_random_seed=orig.SEED)
    with ctx.book.applied(tag):
        regular = lm_eval.simple_evaluate(tasks=["piqa", "arc_easy", "winogrande"], **common)
        hs = lm_eval.simple_evaluate(tasks=["hellaswag"], limit=1024, **common)
    raw_by_task = {t: regular for t in ("piqa", "arc_easy", "winogrande")}
    raw_by_task["hellaswag"] = hs
    result, ids = {}, {}
    metrics = {"piqa": "acc_norm", "arc_easy": "acc_norm", "hellaswag": "acc_norm", "winogrande": "acc"}
    for task in DEV_TASKS:
        keys, values = task_sample_values(raw_by_task[task], task, metrics[task])
        expected = TASK_COUNTS[task]
        if len(values) != expected:
            raise RuntimeError(f"{task} sample count {len(values)} != {expected}")
        ids[task], result[task] = keys, values
    return {"tag": tag, "scores": result}, ids


MMLU_CACHE = None


def fixed_mmlu_test_rows():
    global MMLU_CACHE
    if MMLU_CACHE is not None:
        return MMLU_CACHE
    ds = rows_from_dataset("cais/mmlu", "all")
    rows = list(ds["test"])
    by_subject = defaultdict(list)
    for row in rows:
        by_subject[str(row["subject"])].append(row)
    subjects = sorted(by_subject)
    if not subjects:
        raise RuntimeError("MMLU test split has no subject field")
    base, remainder = divmod(512, len(subjects))
    chosen = []
    for i, subject in enumerate(subjects):
        pool = list(by_subject[subject])
        rng = random.Random(SEED + i)
        rng.shuffle(pool)
        count = base + int(i < remainder)
        if len(pool) < count:
            raise RuntimeError(f"MMLU subject too small for frozen subset: {subject}")
        chosen.extend(pool[:count])
    if len(chosen) != 512:
        raise RuntimeError(f"fixed MMLU subset has {len(chosen)} rows, expected 512")
    MMLU_CACHE = chosen
    return chosen


@torch.no_grad()
def score_mmlu_fixed(ctx, items, batch_questions=4):
    model, tokenizer = ctx.model, ctx.tokenizer
    model.eval()
    scores, ids = [], []
    for row in items:
        question = str(row["question"]).strip()
        choices = [str(x) for x in row["choices"]]
        if len(choices) != 4:
            raise RuntimeError("MMLU row did not contain four choices")
        prompt = (question + "\nA. " + choices[0] + "\nB. " + choices[1] +
                  "\nC. " + choices[2] + "\nD. " + choices[3] + "\nAnswer:")
        prefix = tokenizer.encode(prompt, add_special_tokens=False)
        continuations = [tokenizer.encode(letter, add_special_tokens=False) for letter in "ABCD"]
        if any(not x for x in continuations):
            raise RuntimeError("empty MMLU answer-letter tokenization")
        gold = row["answer"]
        gold = int(gold) if isinstance(gold, (int, np.integer)) else "ABCD".index(str(gold).strip().upper())
        uid = hashlib.sha256((str(row["subject"]) + "\n" + question).encode()).hexdigest()
        ids.append(uid)
        row["_e16_prompt_ids"] = prefix
        row["_e16_continuations"] = continuations
        row["_e16_gold"] = gold
    for start in range(0, len(items), batch_questions):
        batch = items[start:start+batch_questions]
        flat, prefixes, conts, owners = [], [], [], []
        golds = []
        for owner, row in enumerate(batch):
            pfx = row["_e16_prompt_ids"]
            golds.append(row["_e16_gold"])
            for continuation in row["_e16_continuations"]:
                flat.append(pfx + continuation)
                prefixes.append(pfx)
                conts.append(continuation)
                owners.append(owner)
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        ids_batch, mask, lengths = pad_batch(flat, pad_id, DEVICE)
        logits = model(input_ids=ids_batch[:, :-1], attention_mask=mask[:, :-1], use_cache=False).logits
        ll = answer_log_scores(logits, flat, lengths, prefixes, conts, average=False)
        for i in range(len(batch)):
            choice_scores = torch.stack(ll[i*4:(i+1)*4])
            scores.append(float(int(torch.argmax(choice_scores)) == int(golds[i])))
        del ids_batch, mask, logits, ll
    for row in items:
        row.pop("_e16_prompt_ids", None)
        row.pop("_e16_continuations", None)
        row.pop("_e16_gold", None)
    return {"task":"mmlu", "scores":scores}, ids


def score_confirm_tasks(ctx, lm, tag):
    orig.downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    common = dict(model=lm, num_fewshot=0, bootstrap_iters=0, log_samples=True,
                  random_seed=SEED, numpy_random_seed=SEED,
                  torch_random_seed=SEED, fewshot_random_seed=SEED)
    result, ids = {}, {}
    configs = [("arc_challenge", None, "acc_norm"), ("gsm8k", 256, None)]
    with ctx.book.applied(tag):
        for task, limit, metric in configs:
            raw = lm_eval.simple_evaluate(tasks=[task], limit=limit, **common)
            if task == "gsm8k":
                all_keys = list(raw["results"][task])
                matches = [x for x in all_keys if x.startswith("exact_match,")]
                metric = next((x for x in matches if "strict" in x), matches[0] if matches else None)
                if metric is None:
                    raise RuntimeError(f"no exact-match GSM8K aggregate metric: {all_keys}")
            keys, values = task_sample_values(raw, task, metric)
            expected = {"arc_challenge": 1172, "mmlu": 512, "gsm8k": 256}[task]
            if len(values) != expected:
                raise RuntimeError(f"confirmation sample count mismatch for {task}: {len(values)} != {expected}")
            ids[task], result[task] = keys, values
        mmlu_row, mmlu_ids = score_mmlu_fixed(ctx, fixed_mmlu_test_rows())
        if len(mmlu_row["scores"]) != 512:
            raise RuntimeError("fixed MMLU sample count changed")
        ids["mmlu"], result["mmlu"] = mmlu_ids, mmlu_row["scores"]
    return {"tag": tag, "scores": result}, ids


def load_score_ledger(path):
    rows = read_gzip_jsonl(path)
    return {r["tag"]: r for r in rows}


def downstream_pool(ctx, pool, out, target_tags=None):
    out = Path(out)
    path = out / "dev_task_scores.jsonl.gz"
    ids_path = out / "dev_task_doc_ids.json"
    scores = load_score_ledger(path)
    expected_ids = read_json(ids_path)
    tags = target_tags if target_tags is not None else pool["state_order"]
    orig.downstream.patch_lm_eval_text_only_imports()
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=ctx.model, tokenizer=ctx.tokenizer, batch_size=8, max_length=2048, add_bos_token=False)
    for i, tag in enumerate(tags, 1):
        if tag in scores:
            continue
        print(f"E16 dev eval {i}/{len(tags)} {tag[:12]}", flush=True)
        row, task_ids = score_dev_tasks(ctx, lm, out, tag)
        if expected_ids is None:
            expected_ids = task_ids
            atomic_json(ids_path, expected_ids)
        elif expected_ids != task_ids:
            raise RuntimeError("E16 downstream document IDs changed across candidate states")
        append_gzip_jsonl(path, row)
        scores[tag] = row
    return scores, expected_ids


def task_macro(scores):
    return {tag: float(np.mean([np.mean(scores[task]) for task in DEV_TASKS])) for tag, scores in scores.items()}


def topk_recall(order_selector, order_oracle, k):
    return len(set(order_selector[:k]) & set(order_oracle[:k])) / min(k, len(order_oracle))


def analyze_e16a(pool, selector_scores, dev_scores, out, ctx):
    acc = task_macro({tag: row["scores"] for tag, row in dev_scores.items()})
    tags = [t for t in pool["state_order"] if t in selector_scores and t in acc]
    oracle_order = sorted(tags, key=lambda t: (-acc[t], t))
    lm_order = sorted(tags, key=lambda t: (selector_scores[t]["lm_nll"], t))
    cap_order = sorted(tags, key=lambda t: (selector_scores[t]["cap_ce"], t))
    lm_rho = spearmanr([selector_scores[t]["lm_nll"] for t in tags], [acc[t] for t in tags])
    cap_rho = spearmanr([selector_scores[t]["cap_ce"] for t in tags], [acc[t] for t in tags])
    selected_lm, selected_cap, oracle = lm_order[0], cap_order[0], oracle_order[0]
    doc_ids = READ(Path(out) / "dev_task_doc_ids.json")
    all_rates = {tag: {task: dict(zip(doc_ids[task], row["scores"][task])) for task in DEV_TASKS}
                 for tag, row in dev_scores.items()}
    direct = orig.contrast.paired_contrast([all_rates[selected_cap]], [all_rates[selected_lm]], DEV_TASKS,
                                           np.random.default_rng(SEED))
    result = {
        "candidate_count": len(tags), "candidate_pool_sha256": SHA(Path(out)/"candidate_pool.json"),
        "selector_lm_vs_accuracy_spearman": float(lm_rho.statistic),
        "selector_cap_vs_accuracy_spearman": float(cap_rho.statistic),
        "selector_lm_pvalue_descriptive": float(lm_rho.pvalue),
        "selector_cap_pvalue_descriptive": float(cap_rho.pvalue),
        "selected_lm": selected_lm, "selected_cap": selected_cap,
        "oracle_diagnostic_only": oracle,
        "accuracy_macro": {"lm": acc[selected_lm], "cap": acc[selected_cap], "oracle": acc[oracle]},
        "selection_regret_pp": {"lm": 100*(acc[oracle]-acc[selected_lm]),
                                "cap": 100*(acc[oracle]-acc[selected_cap])},
        "cap_minus_lm_paired_dev": direct,
        "topk_recall_vs_accuracy_oracle": {
            "lm": {str(k): topk_recall(lm_order, oracle_order, k) for k in (1,5,10)},
            "cap": {str(k): topk_recall(cap_order, oracle_order, k) for k in (1,5,10)},
        },
        "per_candidate": {t: {"source": pool["states"][t]["sources"],
                               "fit_ids": pool["states"][t]["fit_ids"],
                               "edits": len(pool["states"][t]["actions"]),
                               "lm_nll": selector_scores[t]["lm_nll"],
                               "cap_ce": selector_scores[t]["cap_ce"], "dev_macro": acc[t]}
                          for t in tags},
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="remote results/remote-runs directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "e16a", "optimize", "confirm", "all"), default="all")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    set_seed(SEED)

    ctx = e10.load_llama(args.root, args.out)
    pool, pool_manifest = freeze_inputs(ctx, args)
    grouped, cap_manifest = build_capability_data(ctx.tokenizer, args.out, args.plan)
    if args.phase == "prepare":
        print(json.dumps({"candidate_count": pool["candidate_count"], "q0": pool["q0"],
                          "cap_data": {k: len(v) for k,v in grouped.items()},
                          "cap_data_sha256": cap_manifest["data_sha256"]}, indent=2), flush=True)
        return

    # Load the immutable saved examples, then tokenize the complete fit and selector sets.
    for key in list(grouped):
        grouped[key] = encode_cap_rows(grouped[key], ctx.tokenizer)
    selector_items = grouped["selector"]
    selector_scores_path = args.out / "e16a_selector_scores.json"
    selector_scores = read_json(selector_scores_path, {})
    lm_cache = {tag: float(row["lm_nll"]) for tag,row in selector_scores.items()}
    cap_cache = {tag: float(row["cap_ce"]) for tag,row in selector_scores.items()}
    if args.phase in ("e16a", "all"):
        print(f"E16-A selector scoring: {pool['candidate_count']} common states", flush=True)
        for i, tag in enumerate(pool["state_order"], 1):
            if tag in selector_scores:
                continue
            with ctx.book.applied(tag):
                lm_nll = float(ctx.score(ctx.val))
                cap_ce = decision_loss(ctx.model, selector_items, ctx.tokenizer)["loss"]
            selector_scores[tag] = {"lm_nll": lm_nll, "cap_ce": cap_ce}
            lm_cache[tag], cap_cache[tag] = lm_nll, cap_ce
            if i % 10 == 0 or i == pool["candidate_count"]:
                atomic_json(selector_scores_path, selector_scores)
                print(f"E16-A selector {i}/{pool['candidate_count']}", flush=True)
        atomic_json(selector_scores_path, selector_scores)
        dev_scores, _ = downstream_pool(ctx, pool, args.out)
        e16a = analyze_e16a(pool, selector_scores, dev_scores, args.out, ctx)
        atomic_json(args.out / "e16a_analysis.json", e16a)
        print("E16-A complete", {k:v for k,v in e16a.items() if k != "per_candidate"}, flush=True)

    if args.phase not in ("optimize", "confirm", "all"):
        return

    # Compute the exact input-token budgets from the six frozen capability windows.
    seq_budget_b, seq_budget_d = {}, {}
    for fit_id in FIT_IDS:
        items = grouped[f"fit{fit_id}"]
        full_tokens = sum(len(r["full_token_ids"])-1 for r in items)
        decision_tokens = 0
        for item in items:
            prefix, options, bos = encoded_sequences(item, ctx.tokenizer)
            full_prefix = bos + prefix if bos and (not prefix or prefix[0] != bos[0]) else prefix
            decision_tokens += sum(len(full_prefix)+len(x)-1 for x in options)
        seq_budget_b[fit_id], seq_budget_d[fit_id] = full_tokens, decision_tokens
    max_budget = max(seq_budget_d.values())
    general_ids = tokenize_general_text(ctx, max_budget)

    opt_path = args.out / "optimization_candidates.json"
    optimization = read_json(opt_path, {"status":"in_progress", "fit_windows":{}, "lm_cache":lm_cache,
                                         "cap_cache":cap_cache, "candidate_states":{}})
    # Align caches written during the E16-A phase.
    optimization["lm_cache"].update(lm_cache)
    optimization["cap_cache"].update(cap_cache)
    for tag, row in optimization["candidate_states"].items():
        if canonical_state_tag(ctx.book, [tuple(a) for a in row["actions"]]) != tag:
            raise RuntimeError(f"resumed E16 state hash mismatch: {tag}")
    for fit_id in FIT_IDS:
        fit_key = str(fit_id)
        if fit_key in optimization["fit_windows"]:
            continue
        items = grouped[f"fit{fit_id}"]
        print(f"E16 optimization fit {fit_id}: 5 frozen one-snapshot objectives", flush=True)
        snapshots = {}
        for method in METHODS:
            if method == "lm_match_b":
                snapshots[method] = token_budget_lm_gradient(ctx, general_ids, seq_budget_b[fit_id])
            elif method == "lm_match_d":
                snapshots[method] = token_budget_lm_gradient(ctx, general_ids, seq_budget_d[fit_id])
            elif method == "cap_full":
                snapshots[method] = full_text_gradient(ctx, items)
            elif method == "cap_answer":
                snapshots[method] = answer_only_gradient(ctx, items, batch_size=8)
            elif method == "cap_decision":
                snapshots[method] = decision_gradient(ctx, items, batch_questions=4)
            snapshots[method]["profile"]["processed_tokens"] = (seq_budget_b[fit_id] if method == "lm_match_b" else
                                                                   seq_budget_d[fit_id] if method == "lm_match_d" else
                                                                   sum(len(x["full_token_ids"])-1 for x in items) if method == "cap_full" else
                                                                   sum(sum(len(x["prefix_token_ids"])+len(c)-1 for c in x["choice_token_ids"]) for x in items) if method == "cap_decision" else
                                                                   sum(len(x["full_token_ids"])-1 for x in items))
            states = build_layer_balanced_states(ctx, snapshots[method])
            selected = select_from_pool(ctx, ctx.val, selector_items, states,
                                        optimization["lm_cache"], optimization["cap_cache"])
            for candidate in selected["candidates"]:
                optimization["candidate_states"][candidate["tag"]] = {
                    "tag": candidate["tag"], "actions": ctx.book.states[candidate["tag"]]["actions"],
                    "sources": ["E16:"+method], "fit_ids": [fit_id]}
            snapshots[method] = {"profile": snapshots[method]["profile"],
                                 "states": {str(k): {"tag": v["tag"], "edits": v["edits"]} for k,v in states.items()},
                                 "selection": selected}
        optimization["fit_windows"][fit_key] = {
            "fit_items_sha256": hashlib.sha256("\n".join(sorted(x["uid"] for x in items)).encode()).hexdigest(),
            "fit_counts_by_source": dict(Counter(x["source"] for x in items)),
            "token_budgets": {"cap_full": seq_budget_b[fit_id], "lm_match_b": seq_budget_b[fit_id],
                              "decision": seq_budget_d[fit_id], "lm_match_d": seq_budget_d[fit_id]},
            "methods": snapshots,
        }
        atomic_json(opt_path, optimization)
        print(f"E16 optimization fit {fit_id} frozen", flush=True)
    optimization["status"] = "complete"
    optimization["plan_sha256"] = SHA(args.plan)
    optimization["pool_sha256"] = SHA(Path(args.out)/"candidate_pool.json")
    optimization["cap_data_sha256"] = cap_manifest["data_sha256"]
    optimization["selector_score_sha256"] = SHA(selector_scores_path)
    atomic_json(opt_path, optimization)

    # Freeze all selections before accessing any confirmation benchmark.
    selections = {"status":"frozen", "plan_sha256":SHA(args.plan), "optimization_sha256":SHA(opt_path),
                  "e16a_analysis_sha256":SHA(args.out/"e16a_analysis.json") if (args.out/"e16a_analysis.json").exists() else None,
                  "fit_windows":{}, "e16a":{}}
    if selector_scores:
        e16a = read_json(args.out/"e16a_analysis.json", {})
        selections["e16a"] = {"selected_lm": e16a.get("selected_lm"), "selected_cap":e16a.get("selected_cap"),
                               "oracle_diagnostic_only":e16a.get("oracle_diagnostic_only")}
    for fit_id in FIT_IDS:
        methods = optimization["fit_windows"][str(fit_id)]["methods"]
        selections["fit_windows"][str(fit_id)] = {}
        for method in METHODS:
            sel = methods[method]["selection"]
            selections["fit_windows"][str(fit_id)][method] = {
                "lm_nll": sel["selected_lm"], "cap_ce": sel["selected_cap"],
            }
    frozen_sel_path = args.out / "frozen_selections.json"
    atomic_json(frozen_sel_path, selections)

    # Score only delivered endpoints plus Q0/Removal SDC on the development tasks.
    dev_tags = {ctx.book.q0}
    removal_tags = load_e15_removal(ctx, args.root)
    dev_tags.update(removal_tags.values())
    for fit_id in FIT_IDS:
        methods = selections["fit_windows"][str(fit_id)]
        for method in METHODS:
            dev_tags.add(methods[method]["cap_ce"]["tag"])
        # E16-C needs both crossed selector endpoints for the two frozen pools.
        # lm_match_d is retained as the compute-matched E16-B control.
        for method in ("lm_match_b", "lm_match_d", "cap_decision"):
            dev_tags.add(methods[method]["lm_nll"]["tag"])
    e16a = read_json(args.out/"e16a_analysis.json", {})
    for key in ("selected_lm", "selected_cap"):
        if e16a.get(key):
            dev_tags.add(e16a[key])
    dev_scores, _ = downstream_pool(ctx, pool, args.out, sorted(dev_tags))
    atomic_json(args.out/"dev_selected_tags.json", {"tags":sorted(dev_tags), "sha256":SHA(args.out/"frozen_selections.json")})

    # Prepare the confirmation set from the frozen choices; no confirmation tasks are read before this file exists.
    confirm = {"status":"frozen", "selections_sha256":SHA(frozen_sel_path), "tags":set()}
    confirm["tags"].add(ctx.book.q0)
    for fit_id in FIT_IDS[3:]:
        confirm["tags"].add(removal_tags[fit_id])
        for method in METHODS:
            confirm["tags"].add(selections["fit_windows"][str(fit_id)][method]["cap_ce"]["tag"])
        for method in ("lm_match_b", "lm_match_d", "cap_decision"):
            confirm["tags"].add(selections["fit_windows"][str(fit_id)][method]["lm_nll"]["tag"])
    if e16a.get("selected_lm"):
        confirm["tags"].add(e16a["selected_lm"])
    if e16a.get("selected_cap"):
        confirm["tags"].add(e16a["selected_cap"])
    confirm["tags"] = sorted(confirm["tags"])
    atomic_json(args.out/"frozen_confirmation_set.json", confirm)

    # Report optimizer vs selector effects on the four development tasks.
    dev_doc_ids = READ(args.out/"dev_task_doc_ids.json")
    dev_rates = {tag: {task: dict(zip(dev_doc_ids[task], row["scores"][task])) for task in DEV_TASKS}
                 for tag, row in dev_scores.items()}
    rows = []
    for fit_id in FIT_IDS:
        baseline = removal_tags[fit_id]
        method_rows = optimization["fit_windows"][str(fit_id)]["methods"]
        for method in METHODS:
            cap_tag = selections["fit_windows"][str(fit_id)][method]["cap_ce"]["tag"]
            lm_tag = selections["fit_windows"][str(fit_id)][method]["lm_nll"]["tag"]
            for selector, tag in (("cap",cap_tag),("lm",lm_tag)):
                if tag not in dev_scores:
                    continue
                rows.append({"fit_id":fit_id,"method":method,"selector":selector,"tag":tag,
                             "edits":ctx.book.states[tag]["changed"],
                             "task_accuracy":{t:float(np.mean(dev_scores[tag]["scores"][t])) for t in DEV_TASKS},
                             "macro":float(np.mean([np.mean(dev_scores[tag]["scores"][t]) for t in DEV_TASKS])),
                             "baseline_removal_tag":baseline,
                             "baseline_macro":float(np.mean([np.mean(dev_scores[baseline]["scores"][t]) for t in DEV_TASKS])) if baseline in dev_scores else None,
                             "direct_vs_removal":orig.contrast.paired_contrast([dev_rates[tag]], [dev_rates[baseline]], DEV_TASKS,
                                                                                np.random.default_rng(SEED+fit_id)) if baseline in dev_rates else None})
    atomic_json(args.out/"e16b_dev_endpoints.json", {"status":"complete","selections_sha256":SHA(frozen_sel_path),"rows":rows})

    # Explicitly report the preregistered data/objective contrasts and the E16-C
    # gradient-objective x selector 2x2 on the same paired evaluation documents.
    e16b_dev, e16c_dev = {}, {}
    for fit_id in FIT_IDS:
        selected = selections["fit_windows"][str(fit_id)]
        def contrast_dev(tag_a, tag_b, salt):
            return orig.contrast.paired_contrast([dev_rates[tag_a]], [dev_rates[tag_b]], DEV_TASKS,
                                                  np.random.default_rng(SEED + fit_id + salt))
        a = selected["lm_match_b"]["cap_ce"]["tag"]
        b = selected["cap_full"]["cap_ce"]["tag"]
        c = selected["cap_answer"]["cap_ce"]["tag"]
        d = selected["cap_decision"]["cap_ce"]["tag"]
        cost = selected["lm_match_d"]["cap_ce"]["tag"]
        e16b_dev[str(fit_id)] = {
            "B_minus_A": contrast_dev(b, a, 100), "C_minus_B": contrast_dev(c, b, 200),
            "D_minus_C": contrast_dev(d, c, 300), "A_cost_match_minus_D": contrast_dev(cost, d, 400),
        }
        cell_a = selected["lm_match_b"]["lm_nll"]["tag"]
        cell_b = a
        cell_c = selected["cap_decision"]["lm_nll"]["tag"]
        cell_d = d
        e16c_dev[str(fit_id)] = {
            "cells": {"A_LMgrad_LMselector": cell_a, "B_LMgrad_Capselector": cell_b,
                      "C_Decisiongrad_LMselector": cell_c, "D_Decisiongrad_Capselector": cell_d},
            "B_minus_A_selector_effect_on_LM_pool": contrast_dev(cell_b, cell_a, 500),
            "C_minus_A_gradient_effect_under_LM_selector": contrast_dev(cell_c, cell_a, 600),
            "D_minus_B_gradient_effect_under_Cap_selector": contrast_dev(cell_d, cell_b, 700),
            "D_minus_C_selector_effect_on_Decision_pool": contrast_dev(cell_d, cell_c, 800),
        }
    atomic_json(args.out/"e16b_e16c_dev_contrasts.json", {"e16b":e16b_dev,"e16c":e16c_dev})

    if args.phase == "optimize":
        print("E16-A/B/C candidate optimization and development evaluations complete", flush=True)
        return

    if args.phase not in ("confirm", "all"):
        return

    # Only after frozen_confirmation_set.json is written do we score confirmation datasets.
    confirm_path = args.out / "confirmation_task_scores.jsonl.gz"
    confirm_scores = load_score_ledger(confirm_path)
    orig.downstream.patch_lm_eval_text_only_imports()
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=ctx.model, tokenizer=ctx.tokenizer, batch_size=8, max_length=2048, add_bos_token=False)
    tags = confirm["tags"]
    for i, tag in enumerate(tags, 1):
        if tag in confirm_scores:
            continue
        print(f"E16 confirmation eval {i}/{len(tags)} {tag[:12]}", flush=True)
        row, task_ids = score_confirm_tasks(ctx, lm, tag)
        expected_ids_path = args.out / "confirmation_doc_ids.json"
        expected_ids = read_json(expected_ids_path)
        if expected_ids is None:
            atomic_json(expected_ids_path, task_ids)
        elif expected_ids != task_ids:
            raise RuntimeError("confirmation benchmark sample IDs changed across states")
        append_gzip_jsonl(confirm_path, row)
        confirm_scores[tag] = row

    # Aggregate endpoint and direct-baseline differences with per-example paired bootstrap.
    confirm_doc_ids = READ(args.out/"confirmation_doc_ids.json")
    confirm_rates = {tag: {task: dict(zip(confirm_doc_ids[task], row["scores"][task])) for task in CONFIRM_TASKS}
                     for tag, row in confirm_scores.items()}
    method_summary = {}
    e16b_confirm, e16c_confirm = {}, {}
    for fit_id in FIT_IDS[3:]:
        baseline = removal_tags[fit_id]
        method_summary[str(fit_id)] = {}
        for method in METHODS:
            tag = selections["fit_windows"][str(fit_id)][method]["cap_ce"]["tag"]
            direct = orig.contrast.paired_contrast([confirm_rates[tag]],
                                                   [confirm_rates[baseline]],
                                                   CONFIRM_TASKS, np.random.default_rng(SEED+fit_id))
            method_summary[str(fit_id)][method] = {"tag":tag,"removal_tag":baseline,"direct_vs_removal":direct,
                "accuracy":{t:float(np.mean(confirm_scores[tag]["scores"][t])) for t in CONFIRM_TASKS}}
        def contrast_confirm(tag_a, tag_b, salt):
            return orig.contrast.paired_contrast([confirm_rates[tag_a]], [confirm_rates[tag_b]], CONFIRM_TASKS,
                                                  np.random.default_rng(SEED + fit_id + salt))
        a = selections["fit_windows"][str(fit_id)]["lm_match_b"]["cap_ce"]["tag"]
        b = selections["fit_windows"][str(fit_id)]["cap_full"]["cap_ce"]["tag"]
        c = selections["fit_windows"][str(fit_id)]["cap_answer"]["cap_ce"]["tag"]
        d = selections["fit_windows"][str(fit_id)]["cap_decision"]["cap_ce"]["tag"]
        cost = selections["fit_windows"][str(fit_id)]["lm_match_d"]["cap_ce"]["tag"]
        e16b_confirm[str(fit_id)] = {
            "B_minus_A": contrast_confirm(b, a, 100), "C_minus_B": contrast_confirm(c, b, 200),
            "D_minus_C": contrast_confirm(d, c, 300), "A_cost_match_minus_D": contrast_confirm(cost, d, 400),
        }
        cell_a = selections["fit_windows"][str(fit_id)]["lm_match_b"]["lm_nll"]["tag"]
        cell_b = a
        cell_c = selections["fit_windows"][str(fit_id)]["cap_decision"]["lm_nll"]["tag"]
        cell_d = d
        e16c_confirm[str(fit_id)] = {
            "cells": {"A_LMgrad_LMselector": cell_a, "B_LMgrad_Capselector": cell_b,
                      "C_Decisiongrad_LMselector": cell_c, "D_Decisiongrad_Capselector": cell_d},
            "B_minus_A_selector_effect_on_LM_pool": contrast_confirm(cell_b, cell_a, 500),
            "C_minus_A_gradient_effect_under_LM_selector": contrast_confirm(cell_c, cell_a, 600),
            "D_minus_B_gradient_effect_under_Cap_selector": contrast_confirm(cell_d, cell_b, 700),
            "D_minus_C_selector_effect_on_Decision_pool": contrast_confirm(cell_d, cell_c, 800),
        }
    e16a = read_json(args.out/"e16a_analysis.json", {})
    e16a_confirm = {}
    if e16a.get("selected_lm") and e16a.get("selected_cap"):
        for k in ("selected_lm","selected_cap"):
            tag=e16a[k]
            e16a_confirm[k]={"tag":tag,"accuracy":{t:float(np.mean(confirm_scores[tag]["scores"][t])) for t in CONFIRM_TASKS}}
    result = {"status":"complete", "run_id":"RQ1-E16-LLAMA-PT2-42151",
              "plan_sha256":SHA(args.plan), "runner_sha256":SHA(Path(__file__)),
              "pool_sha256":SHA(args.out/"candidate_pool.json"),
              "cap_data_sha256":cap_manifest["data_sha256"],
              "selector_scores_sha256":SHA(selector_scores_path),
              "frozen_selections_sha256":SHA(frozen_sel_path),
              "confirmation_set_sha256":SHA(args.out/"frozen_confirmation_set.json"),
              "e16a":read_json(args.out/"e16a_analysis.json"),
              "development_endpoints":rows,
              "e16b_development_contrasts":e16b_dev,
              "e16c_development_contrasts":e16c_dev,
              "confirmation":method_summary,
              "e16b_confirmation_contrasts":e16b_confirm,
              "e16c_confirmation_contrasts":e16c_confirm,
              "e16a_confirmation":e16a_confirm,
              "compute":{fit:optimization["fit_windows"][fit]["methods"] for fit in optimization["fit_windows"]}}
    # Keep the final compact summary bounded; per-candidate scores remain in the dedicated pool file.
    result["e16a"].pop("per_candidate", None)
    atomic_json(args.out/"analysis.json", result)
    print("E16 complete", json.dumps({"candidate_count":pool["candidate_count"],
                                     "e16a_selected_lm":e16a.get("selected_lm"),
                                     "e16a_selected_cap":e16a.get("selected_cap"),
                                     "dev_endpoints":len(rows),"confirm_states":len(tags)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
