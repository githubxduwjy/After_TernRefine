#!/usr/bin/env python3
"""Exact finite-block optimality audit plus sampled logit composability."""
import argparse
import gzip
import hashlib
import itertools
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

import cegsp_rq1_e10_sdc as e10

e09, orig = e10.e09, e10.orig
READ, WRITE, SHA = e10.READ, e10.WRITE, e10.SHA
FITS, SPACES, DEVICE = e10.FIT_IDS, e10.SPACES, e10.DEVICE
PROGRESSIVE = e10.PROGRESSIVE


def candidate_name(kind, mask):
    return f"{kind}_{mask:02x}"


def union_blocks(chunks, mask):
    return [action for j, block in enumerate(chunks) if mask & (1 << j) for action in block]


def action_counts(actions, n_layers):
    by_layer = Counter(a[0] for a in actions)
    groups = Counter((a[0], a[1], a[2], a[3] // 128) for a in actions)
    return by_layer, groups


def validate_combination(actions, n_layers, max_per_layer=8, max_total=256):
    coordinates = [tuple(a[:4]) for a in actions]
    if len(coordinates) != len(set(coordinates)) or len(actions) > max_total:
        return False
    by_layer, groups = action_counts(actions, n_layers)
    return (max(by_layer.values(), default=0) <= max_per_layer
            and max(groups.values(), default=0) <= 2)


def response_positions(sequence):
    n = sequence.shape[1] - 1
    values = torch.linspace(0, n - 1, steps=256, dtype=torch.float64).round().long()
    if values.unique().numel() != 256:
        raise RuntimeError("response probe positions are repeated")
    return values


@torch.no_grad()
def forward_state(context, tag, positions, keep_samples=True):
    model = context.model
    full_loss_sum = 0.0
    targets_total = 0
    samples, sample_targets = [], []
    with context.book.applied(tag):
        for sequence in context.val:
            sequence = sequence.to(DEVICE)
            result = model(input_ids=sequence[:, :-1], use_cache=False)
            logits = result.logits[0].float()
            target = sequence[0, 1:].long()
            full_loss_sum += F.cross_entropy(logits, target, reduction="sum").item()
            targets_total += target.numel()
            if keep_samples:
                picked = logits.index_select(0, positions.to(DEVICE))
                samples.append(picked.detach().cpu())
                sample_targets.append(target.index_select(0, positions.to(DEVICE)).detach().cpu())
            del result, logits, target, sequence
    return full_loss_sum / targets_total, samples, sample_targets


def sample_ce(logits, targets):
    return float(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                 targets.reshape(-1).long(), reduction="mean"))


def proxy_metrics(actual, targets, base, responses, basis_ids):
    actual_full = torch.cat(actual).to(DEVICE, non_blocking=True).float()
    target_full = torch.cat(targets).to(DEVICE, non_blocking=True).long()
    sample_target_nll = sample_ce(actual_full, target_full)
    base_nll = sample_ce(torch.cat(base).to(DEVICE, non_blocking=True), target_full)
    per_block = {key: sample_ce(torch.cat(responses[key]).to(DEVICE, non_blocking=True)
                                + torch.cat(base).to(DEVICE, non_blocking=True), target_full)
                 for key in basis_ids}
    predicted = torch.cat(base).to(DEVICE, non_blocking=True).float().clone()
    for key in basis_ids:
        predicted.add_(torch.cat(responses[key]).to(DEVICE, non_blocking=True).float())
    proxy_nll = sample_ce(predicted, target_full)
    err = predicted - actual_full
    actual_response = actual_full - torch.cat(base).to(DEVICE, non_blocking=True).float()
    err_norm = torch.linalg.vector_norm(err)
    response_norm = torch.linalg.vector_norm(actual_response)
    predicted_response = predicted - torch.cat(base).to(DEVICE, non_blocking=True).float()
    cosine = F.cosine_similarity(predicted_response.reshape(1, -1), actual_response.reshape(1, -1)).item()
    singles_sum_delta = math.fsum(per_block[key] - base_nll for key in basis_ids)
    loss_nonlinearity = proxy_nll - base_nll - singles_sum_delta
    network_nonlinearity = sample_target_nll - proxy_nll
    composition = sample_target_nll - base_nll - singles_sum_delta
    if abs(composition - loss_nonlinearity - network_nonlinearity) > 2e-6:
        raise RuntimeError("logit composability decomposition does not close")
    result = {
        "sampled_actual_nll": sample_target_nll, "sampled_proxy_nll": proxy_nll,
        "sampled_proxy_delta": proxy_nll - base_nll,
        "loss_nonlinearity": loss_nonlinearity,
        "network_nonlinearity": network_nonlinearity,
        "total_composition_residual": composition,
        "logit_mae": err.abs().mean().item(),
        "logit_rmse": (err.square().mean().sqrt()).item(),
        "relative_response_rmse": (err_norm / response_norm.clamp_min(1e-12)).item(),
        "response_cosine": cosine,
    }
    del actual_full, target_full, predicted, err, actual_response, predicted_response
    return result


def rank_metrics(rows):
    exact = np.asarray([row["true_full_nll"] for row in rows], dtype=np.float64)
    sample = np.asarray([row["sampled_actual_nll"] for row in rows], dtype=np.float64)
    proxy = np.asarray([row["sampled_proxy_nll"] for row in rows], dtype=np.float64)
    spearman_sample = float(spearmanr(sample, proxy).statistic)
    spearman_full = float(spearmanr(exact, proxy).statistic)
    true_order = np.argsort(exact, kind="stable")
    proxy_order = np.argsort(proxy, kind="stable")
    proxy_best = rows[int(proxy_order[0])]
    true_best = rows[int(true_order[0])]
    top = {}
    for k in (1, 5, 10):
        recall = len(set(true_order[:k]) & set(proxy_order[:k])) / min(k, len(rows))
        top[str(k)] = recall
    errors = np.asarray([row["sampled_proxy_nll"] - row["sampled_actual_nll"] for row in rows])
    nonlinear = {
        key: {
            "mean": float(np.mean([r[key] for r in rows])),
            "median": float(np.median([r[key] for r in rows])),
            "p90_abs": float(np.quantile(np.abs([r[key] for r in rows]), .9)),
        }
        for key in ("loss_nonlinearity", "network_nonlinearity", "total_composition_residual")
    }
    return {
        "combination_count": len(rows),
        "spearman_proxy_vs_sampled_true": spearman_sample,
        "spearman_proxy_vs_full_true": spearman_full,
        "proxy_nll_mae_sampled": float(np.mean(np.abs(errors))),
        "proxy_nll_rmse_sampled": float(np.mean(errors ** 2) ** .5),
        "proxy_best_id": proxy_best["id"], "proxy_best_true_full_nll": proxy_best["true_full_nll"],
        "true_best_id": true_best["id"], "true_best_full_nll": true_best["true_full_nll"],
        "proxy_top1_full_regret": proxy_best["true_full_nll"] - true_best["true_full_nll"],
        "top_k_oracle_recall_full": top, "nonlinearity": nonlinear,
        "mean_logit_rmse": float(np.mean([r["logit_rmse"] for r in rows])),
        "mean_relative_response_rmse": float(np.mean([r["relative_response_rmse"] for r in rows])),
        "mean_response_cosine": float(np.mean([r["response_cosine"] for r in rows])),
    }


def result_rows_for_fit(rows, prefix):
    return [row for row in rows if row["family"] == prefix]


def build_fit_candidates(context, fit_index, pools, old):
    free_blocks = e10.blocks(pools["free"], PROGRESSIVE)
    add_blocks = e10.blocks(pools["addition"], PROGRESSIVE)
    remove_blocks = e10.blocks(pools["removal"], PROGRESSIVE)
    n_layers = len(context.book.codes)
    specs, by_id = [], {}

    def add(label, family, actions, basis_ids, mask=None):
        tag = context.book.register(actions)
        if tag not in by_id:
            record = {"id": label, "tag": tag, "family": family, "mask": mask,
                      "basis_ids": list(basis_ids), "actions": actions}
            by_id[tag] = record
            specs.append(record)
        else:
            existing = by_id[tag]
            existing.setdefault("aliases", []).append(label)
        return tag

    a_masks = []
    for mask in range(16):
        actions = union_blocks(free_blocks, mask)
        tag = add(candidate_name("A", mask), "A", actions,
                  [f"free_{i}" for i in range(4) if mask & (1 << i)], mask)
        a_masks.append({"id": candidate_name("A", mask), "mask": mask, "tag": tag})

    b_masks = []
    rejected = Counter()
    for mask in range(256):
        actions = union_blocks(add_blocks, mask & 0x0F) + union_blocks(remove_blocks, (mask >> 4) & 0x0F)
        if len(actions) > 256:
            rejected["total_budget"] += 1
            continue
        by_layer, groups = action_counts(actions, n_layers)
        if max(by_layer.values(), default=0) > 8:
            rejected["layer_budget"] += 1
            continue
        if max(groups.values(), default=0) > 2:
            rejected["group_cap"] += 1
            continue
        basis = [f"addition_{i}" for i in range(4) if mask & (1 << i)]
        basis += [f"removal_{i}" for i in range(4) if mask & (1 << (i + 4))]
        tag = add(candidate_name("B", mask), "B", actions, basis, mask)
        b_masks.append({"id": candidate_name("B", mask), "mask": mask, "tag": tag})
    if not b_masks or b_masks[0]["tag"] != context.book.register([]):
        raise RuntimeError("joint enumeration omitted Q0")

    legacy_map = {}
    previous = old["fits"][str(fit_index)]
    for key in ("a_apg", "a_prefix4", "a_sdc", "c_addition_sdc", "c_removal_sdc",
                "c_free_prefix", "c_free_sdc", "c_free_x", "c_cpsr_sdc"):
        tag = previous["policies"][key]["selected"]
        action_set = old["states"][tag]["actions"]
        rebuilt = context.book.register(action_set)
        if rebuilt != tag:
            raise RuntimeError(f"E10 state does not reload: fit{fit_index}/{key}")
        add(key, "legacy", action_set, [])
        legacy_map[key] = tag

    oracle_a_tags = {row["tag"] for row in a_masks}
    oracle_b_tags = oracle_a_tags | {row["tag"] for row in b_masks} | set(legacy_map.values())
    return {
        "free_blocks": free_blocks, "addition_blocks": add_blocks, "removal_blocks": remove_blocks,
        "basis_actions": {
            **{f"free_{i}": block for i, block in enumerate(free_blocks)},
            **{f"addition_{i}": block for i, block in enumerate(add_blocks)},
            **{f"removal_{i}": block for i, block in enumerate(remove_blocks)},
        },
        "specs": specs, "by_id": by_id, "A_masks": a_masks, "B_masks": b_masks,
        "oracle_A_tags": oracle_a_tags, "oracle_B_tags": oracle_b_tags,
        "legacy": legacy_map, "rejected_masks": dict(rejected),
        "raw_B_masks": 256, "feasible_B_masks": len(b_masks),
    }


def load_basis(path, context, candidates, positions):
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        return saved
    tags = {
        "Q0": context.book.register([]),
        **{key: context.book.register(actions) for key, actions in candidates["basis_actions"].items()},
    }
    base_full, base, targets = forward_state(context, tags["Q0"], positions)
    reference = context.old_e09["selection_nll_q0"]
    if abs(base_full - reference) > 2e-5:
        raise RuntimeError("E11 full selection Q0 differs from E09")
    response, single = {}, {}
    for key, tag in tags.items():
        if key == "Q0":
            continue
        full, logits, _ = forward_state(context, tag, positions)
        response[key] = [item.float() - zero.float() for item, zero in zip(logits, base, strict=True)]
        single[key] = {"true_full_nll": full,
                       "sampled_nll": sample_ce(torch.cat(logits).to(DEVICE),
                                                torch.cat(targets).to(DEVICE))}
        print(f"Logit basis {key} fit={path.stem}: single full ΔNLL={full-base_full:+.6f}", flush=True)
    saved = {
        "fit": int(path.stem.replace("fit", "").replace("_logit_basis", "")),
        "positions": positions.cpu(), "targets": targets,
        "base_full_nll": base_full, "base_sampled_nll": sample_ce(torch.cat(base).to(DEVICE), torch.cat(targets).to(DEVICE)),
        "base_logits": base, "responses": response, "single": single, "basis_state_tags": tags,
    }
    torch.save(saved, path.with_suffix(".partial.pt"))
    path.with_suffix(".partial.pt").replace(path)
    return saved


def prepare_saved_basis(saved):
    base = [tensor.to(DEVICE, non_blocking=True) for tensor in saved["base_logits"]]
    response = {key: [tensor.to(DEVICE, non_blocking=True) for tensor in values]
                for key, values in saved["responses"].items()}
    targets = [t.to(DEVICE, non_blocking=True) for t in saved["targets"]]
    return base, response, targets


def evaluate_candidates(context, fit_index, out, candidates, basis):
    states_path = out / f"fit{fit_index}_enumeration.jsonl"
    existing = {}
    if states_path.is_file():
        with states_path.open() as stream:
            for line in stream:
                record = json.loads(line)
                existing[record["tag"]] = record
    base, responses, targets = prepare_saved_basis(basis)
    all_specs = candidates["specs"]
    per_tag = {}
    for spec in all_specs:
        per_tag.setdefault(spec["tag"], []).append(spec)
    n_calls = len(existing) * 2
    with states_path.open("a") as stream:
        for tag, specs in per_tag.items():
            if tag in existing:
                continue
            full, actual, _ = forward_state(context, tag, basis["positions"])
            actual_sampled_nll = sample_ce(torch.cat(actual).to(DEVICE), torch.cat(targets))
            variants = []
            for spec in specs:
                if spec["family"] == "legacy":
                    proxy = None
                else:
                    proxy = proxy_metrics(actual, basis["targets"], basis["base_logits"],
                                          basis["responses"], spec["basis_ids"])
                    proxy["sampled_actual_nll"] = actual_sampled_nll
                    proxy.update({"id": spec["id"], "family": spec["family"],
                                  "basis_ids": spec["basis_ids"], "mask": spec["mask"]})
                    variants.append(proxy)
            entry = {"tag": tag, "true_full_nll": full, "sampled_actual_nll": actual_sampled_nll,
                     "ids": [s["id"] for s in specs], "families": [s["family"] for s in specs],
                     "proxy_variants": variants}
            stream.write(json.dumps(entry, allow_nan=False) + "\n")
            stream.flush()
            existing[tag] = entry
            n_calls += 2
            if n_calls % 40 == 0:
                print(f"Enumerated fit={fit_index}: {n_calls//2} distinct states", flush=True)
    if context.score(context.val) - basis["base_full_nll"] > 2e-5:
        raise RuntimeError("model did not return to PT² Q0 after enumeration")
    return existing, n_calls


def fit_summary(context, fit_index, candidate, measured, basis):
    nll = {tag: entry["true_full_nll"] for tag, entry in measured.items()}
    oracle_a = min(candidate["oracle_A_tags"], key=nll.__getitem__)
    oracle_b = min(candidate["oracle_B_tags"], key=nll.__getitem__)
    proxy_rows = [{**variant, "true_full_nll": entry["true_full_nll"]}
                  for entry in measured.values() for variant in entry["proxy_variants"]
                  if variant["family"] == "B"]
    proxy = min(proxy_rows, key=lambda row: row["sampled_proxy_nll"])
    all_b = [row for row in proxy_rows if row["mask"] is not None]
    ranks = rank_metrics(sorted(all_b, key=lambda row: row["id"]))
    # The legacy policies are taken from the E10 incumbent map when the
    # candidate lattice is built; E09's frozen file has a different schema.
    methods = candidate["legacy"]
    rows = {
        "oracle_A": {"tag": oracle_a, "true_full_nll": nll[oracle_a],
                     "candidate_count": 16},
        "oracle_B": {"tag": oracle_b, "true_full_nll": nll[oracle_b],
                     "candidate_count": len(candidate["oracle_B_tags"])},
        "proxy_B": {"tag": next(spec["tag"] for spec in candidate["specs"] if spec["id"] == proxy["id"]),
                    "true_full_nll": proxy["true_full_nll"], "proxy": proxy,
                    "full_oracle_regret": proxy["true_full_nll"] - nll[oracle_b]},
        "legacy": {key: {"tag": tag, "true_full_nll": nll[tag],
                         "regret_A": nll[tag] - nll[oracle_a],
                         "regret_B": nll[tag] - nll[oracle_b]} for key, tag in methods.items()},
        "gap_SDC_to_A": nll[methods["a_sdc"]] - nll[oracle_a],
        "gain_A_to_B": nll[oracle_a] - nll[oracle_b],
        "A_exact": sorted(({"id": row["id"], "mask": row["mask"], "tag": row["tag"],
                            "nll": nll[row["tag"]]} for row in candidate["A_masks"]),
                          key=lambda row: (row["nll"], row["id"])),
        "B_exact": sorted(({"id": row["id"], "mask": row["mask"], "tag": row["tag"],
                            "nll": nll[row["tag"]]} for row in candidate["B_masks"]),
                          key=lambda row: (row["nll"], row["id"])),
        "rank_metrics_B": ranks,
        "nll_by_tag": nll,
        "state_evaluation_count": len(nll),
        "basis_single": basis["single"],
    }
    return rows


def aggregate_results(out, ctx, candidates_by_fit, summaries, evaluations, started):
    fits = {}
    for i in FITS:
        fits[str(i)] = summaries[i]
    return {
        "status": "complete", "model": "Llama-2-7B + official PT² ATQ+SSR",
        "q0_sha256": ctx.book.q0, "new_backward_calls": 0,
        "source": {"qgp": ctx.sources, "e09": ctx.old_e09["frozen_sha256"],
                   "protocol_sha256": SHA(out / "EXPERIMENT_PLAN_E11_20261127.md"),
                   "script_sha256": SHA(Path(__file__))},
        "selection_q0_nll": ctx.old_e09["selection_nll_q0"],
        "fit_indices": FITS, "fits": fits, "final_evaluations": evaluations,
        "total_seconds": time.time() - started,
        "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }


def evaluate_final(context, out, summaries):
    final_tags = {}
    final_tags.setdefault(context.book.register([]), []).append("Q0")
    for i, row in summaries.items():
        for label in ("oracle_A", "oracle_B", "proxy_B"):
            final_tags.setdefault(row[label]["tag"], []).append(f"fit{i}_{label}")
        final_tags.setdefault(row["legacy"]["a_sdc"]["tag"], []).append(f"fit{i}_Free_SDC")
    old_e10_root = out.parent / "RQ1-E10-SDCX-20261127-42143" / "llama"
    e10_analysis = READ(old_e10_root / "analysis.json")
    old_samples = e10_analysis["downstream"]["states"]
    e10_decisions = READ(old_e10_root / "frozen_decisions.json")
    baseline = old_samples[e10_decisions["base"]]["samples_sha256"]
    holdout_q0 = context.reference["holdout"]
    final = {}
    task_samples = {}
    orig.downstream.patch_lm_eval_text_only_imports()
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    lm = HFLM(pretrained=context.model, tokenizer=context.tokenizer, batch_size=8,
              max_length=2048, add_bos_token=False)
    for tag, labels in final_tags.items():
        with context.book.applied(tag):
            holdout = {key: orig.nll(context.model, seqs) for key, seqs in context.held.items()}
        previous_source = None
        sample_path = out / f"state_{tag}_samples.jsonl.gz"
        if tag in old_samples:
            source = old_e10_root / old_samples[tag]["filename"]
            if SHA(source) != old_samples[tag]["samples_sha256"]:
                raise RuntimeError("reused E10 downstream hash mismatch")
            sample_path.write_bytes(source.read_bytes())
            previous_source = "E10"
        elif tag == context.book.register([]):
            previous_source = context.previous(tag, sample_path)
        else:
            previous_source = context.previous(tag, sample_path)
        if previous_source is None:
            with context.book.applied(tag):
                values, digest = orig.score_tasks(lm_eval, lm, out, f"state_{tag}")
            previous_source = "new"
        else:
            values = e09.load_scores(sample_path)
            digest = SHA(sample_path)
        if tag == context.book.register([]) and digest != baseline:
            raise RuntimeError("Q0 downstream samples disagree with baseline")
        task_samples[tag] = values
        final[tag] = {"labels": labels, "holdout_nll": holdout,
                      "holdout_delta": {k: holdout[k] - holdout_q0[k] for k in holdout},
                      "samples_file": sample_path.name, "samples_sha256": digest, "source": previous_source}
    if any(task_samples[tag][t].keys() != task_samples[context.book.register([])][t].keys()
           for tag in task_tags_without_q0(task_samples, context.book.register([])) for t in orig.TASKS):
        raise RuntimeError("final downstream sample alignment mismatch")

    def pair(left, right):
        return orig.contrast.paired_contrast(left, right, orig.TASKS, np.random.default_rng(orig.SEED))
    q0tag = context.book.register([])
    selected_labels = {}
    for fit, row in summaries.items():
        for key in ("oracle_A", "oracle_B", "proxy_B", "legacy"):
            if key == "legacy":
                tag = row["legacy"]["a_sdc"]["tag"]
                label = "Free_SDC"
            else:
                tag = row[key]["tag"]
                label = key
            selected_labels.setdefault(label, []).append(task_samples[tag])
    contrasts = {
        key: pair(values, [task_samples[q0tag]] * len(values))
        for key, values in selected_labels.items()
    }
    direct = {}
    for left, right in (("oracle_A", "oracle_B"), ("proxy_B", "oracle_B"),
                        ("Free_SDC", "oracle_B"), ("oracle_A", "Free_SDC")):
        name = left + "_vs_" + right
        direct[name] = pair(selected_labels[left], selected_labels[right])
    return {
        "q0_samples_sha256": baseline, "q0_accuracy": {
            t: float(np.mean(list(task_samples[q0tag][t].values()))) for t in orig.TASKS},
        "sample_counts": {t: len(task_samples[q0tag][t]) for t in orig.TASKS},
        "vs_q0": contrasts, "direct": direct, "states": final,
    }


def task_tags_without_q0(samples, q0):
    return [tag for tag in samples if tag != q0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    out, started = args.out, time.time()
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    context = e10.load_llama(args.root, out)
    torch.cuda.reset_peak_memory_stats()
    if torch.cuda.get_device_properties(0).total_memory < 23 * 2**30:
        raise RuntimeError("E11 requires the registered 24 GiB GPU")
    old_root = args.root / "RQ1-E10-SDCX-20261127-42143" / "llama"
    old = READ(old_root / "frozen_decisions.json")
    if old["q0"] != context.book.q0:
        raise RuntimeError("E11 Q0 differs from E10")
    basis_path = out / "frozen_basis_manifest.json"
    frozen_meta = {
        # JSON round-trips tuples as lists; normalize before frozen-input comparisons.
        "q0": context.book.q0, "fit_indices": list(FITS),
        "selection_windows": context.data, "new_backward_calls": 0,
        "candidate_cache_sha256": {str(i): context.sources[i]["cache_sha256"] for i in FITS},
        "runner_sha256": SHA(Path(__file__)),
        "state_book_sha256": SHA(Path(e09.__file__)),
        "protocol_sha256": SHA(out / "EXPERIMENT_PLAN_E11_20261127.md"),
        "response_probe_positions": 256, "response_probe_windows": 2,
        "budgets": {"global": 256, "layer": 8, "group": 2},
        "e10_decisions_sha256": SHA(old_root / "frozen_decisions.json"),
    }
    frozen_path = out / "frozen_inputs.json"
    if frozen_path.exists():
        existing_meta = READ(frozen_path)
        comparable_saved = {key: value for key, value in existing_meta.items() if key != "runner_sha256"}
        comparable_current = {key: value for key, value in frozen_meta.items() if key != "runner_sha256"}
        if comparable_saved != comparable_current:
            raise RuntimeError("E11 frozen inputs changed during resume")
        if existing_meta["runner_sha256"] != frozen_meta["runner_sha256"]:
            WRITE(out / "resume_code_manifest.json", {
                "first_runner_sha256": existing_meta["runner_sha256"],
                "resume_runner_sha256": frozen_meta["runner_sha256"],
                "change_scope": "Normalize frozen fit indices after JSON round-trip; fix proxy aggregation, E10 legacy schema, basis summary input, and downstream sample indexing. Existing fit0 forward and loss records were reused without recomputation.",
            })
    else:
        WRITE(frozen_path, frozen_meta)
    candidate_objects, summaries = {}, {}
    for i in FITS:
        print(f"E11 fit={i} building frozen candidate lattice", flush=True)
        pools = e10.load_pools(Path(context.sources[i]["file"]), context.book.codes, context.fields)
        candidate = build_fit_candidates(context, i, pools, old)
        candidate_objects[i] = candidate
        positions = response_positions(context.val[0])
        basis_file = out / f"fit{i}_logit_basis.pt"
        basis = load_basis(basis_file, context, candidate, positions)
        frozen_candidates = {
            "fit": i, "A_masks": candidate["A_masks"], "B_masks": candidate["B_masks"],
            "feasible_B_masks": candidate["feasible_B_masks"],
            "raw_B_masks": candidate["raw_B_masks"], "rejected_masks": candidate["rejected_masks"],
            "legacy": candidate["legacy"], "state_tags": {
                tag: {"actions": context.book.states[tag]["actions"],
                      "changed": context.book.states[tag]["changed"]}
                for tag in {x["tag"] for x in candidate["specs"]}},
        }
        WRITE(out / f"fit{i}_candidate_manifest.json", frozen_candidates)
        evaluated, calls = evaluate_candidates(context, i, out, candidate, basis)
        summary = fit_summary(context, i, candidate, evaluated, basis)
        summary.update({
            "raw_B_masks": candidate["raw_B_masks"], "feasible_B_masks": candidate["feasible_B_masks"],
            "rejected_B_masks": candidate["rejected_masks"], "actual_unique_states": len(evaluated),
            "model_forward_calls": calls + 2 * len(basis["basis_state_tags"]),
            "logit_basis_sha256": SHA(basis_file), "logit_basis_bytes": basis_file.stat().st_size,
        })
        summaries[i] = summary
        WRITE(out / "partial_summary.json", {"fits": {str(k): v for k, v in summaries.items()}})
        print(f"E11 fit={i} exact A/B={summary['oracle_A']['true_full_nll']:.8f}/"
              f"{summary['oracle_B']['true_full_nll']:.8f}, "
              f"SDC gap={summary['gap_SDC_to_A']:+.6f}, "
              f"valid B={candidate['feasible_B_masks']}, "
              f"proxy/full regret={summary['proxy_B']['full_oracle_regret']:.6f}", flush=True)
    decision_payload = {
        **frozen_meta,
        "fits": {str(i): {
            "oracle_A": summaries[i]["oracle_A"],
            "oracle_B": summaries[i]["oracle_B"],
            "proxy_B": summaries[i]["proxy_B"],
            "A_exact": summaries[i]["A_exact"], "B_exact": summaries[i]["B_exact"],
        } for i in FITS},
        "state_actions": {tag: context.book.states[tag]["actions"]
                          for i in FITS for tag in (
                              summaries[i]["oracle_A"]["tag"], summaries[i]["oracle_B"]["tag"],
                              summaries[i]["proxy_B"]["tag"], summaries[i]["legacy"]["a_sdc"]["tag"])},
    }
    decision_path = out / "frozen_oracle_decisions.json"
    WRITE(decision_path, decision_payload)
    decision_sha = SHA(decision_path)
    print(f"Frozen oracle and proxy choices {decision_sha}", flush=True)
    final_evaluations = evaluate_final(context, out, summaries)
    result = {
        "status": "complete", **frozen_meta,
        "total_seconds": time.time() - started,
        "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "decision_sha256": decision_sha, "fits": {str(i): s for i, s in summaries.items()},
        "final_evaluations": final_evaluations,
    }
    WRITE(out / "analysis.json", result)
    print(f"E11/E12 complete in {result['total_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
