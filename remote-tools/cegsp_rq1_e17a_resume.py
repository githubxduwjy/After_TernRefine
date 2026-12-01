#!/usr/bin/env python3
"""Resume frozen E17-A evaluation and record nonfinite endpoints explicitly."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
import time
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import cegsp_rq1_e17a as e17
import cegsp_rq1_e16_objective as e16
import cegsp_rq1_e16_stage1 as stage1

PROTOCOL = "finite-native-logprobs-v1"


class NonFiniteLogLikelihood(RuntimeError):
    pass


@torch.no_grad()
def trace_first_nonfinite(model, ids):
    events, hooks = [], []

    def make_hook(name):
        def trace(_module, _args, out):
            if events:
                return
            tensor = out[0] if isinstance(out, tuple) else out
            if torch.is_tensor(tensor) and tensor.is_floating_point() and not torch.isfinite(tensor).all():
                events.append({"module": name, "nan": int(torch.isnan(tensor).sum()),
                               "inf": int(torch.isinf(tensor).sum())})
        return trace

    for name, mod in model.named_modules():
        if not list(mod.children()) or name.startswith("model.layers.") and name.count(".") == 2:
            hooks.append(mod.register_forward_hook(make_hook(name)))
    try:
        result = model(input_ids=ids[:, :-1], use_cache=False).logits
        final = {"nan": int(torch.isnan(result).sum()), "inf": int(torch.isinf(result).sum())}
    finally:
        for hook in hooks:
            hook.remove()
    return {"first_nonfinite_observed": events[0] if events else None, "logits": final}


@torch.no_grad()
def evaluate_nll(model, held):
    scores, detail = {}, {}
    for corpus, seqs in held.items():
        bad, finite, witness = [], [], None
        for i, seq in enumerate(seqs):
            ids = seq.to(e17.DEVICE)
            logits = model(input_ids=ids[:, :-1], use_cache=False).logits.float()
            loss = float(F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()))
            if math.isfinite(loss):
                finite.append(loss)
            else:
                bad.append(i)
                if witness is None:
                    witness = (i, ids)
            del logits
        scores[corpus] = None if bad else math.fsum(finite) / len(seqs)
        if bad:
            detail[corpus] = {
                "nonfinite_sequence_indices": bad, "sequence_count": len(seqs),
                "finite_sequence_count": len(finite), "first_failed_sequence": witness[0],
                "witness": trace_first_nonfinite(model, witness[1]),
            }
    return scores, detail


def guarded_hflm(model, tokenizer):
    e16.orig.downstream.patch_lm_eval_text_only_imports()
    from lm_eval.models.huggingface import HFLM

    class CheckedHFLM(HFLM):
        def _loglikelihood_tokens(self, *args, **kwargs):
            hook = self.cache_hook

            class FiniteCheck:
                def add_partial(self, attr, request, result):
                    if attr == "loglikelihood" and not math.isfinite(result[0]):
                        raise NonFiniteLogLikelihood("nonfinite continuation log-likelihood observed; stopped this task")
                    return hook.add_partial(attr, request, result)

            self.cache_hook = FiniteCheck()
            try:
                scores = super()._loglikelihood_tokens(*args, **kwargs)
            finally:
                self.cache_hook = hook
            bad = sum(not math.isfinite(score) for score, _ in scores)
            if bad:
                raise NonFiniteLogLikelihood(f"{bad}/{len(scores)} nonfinite continuation log-likelihoods")
            return scores

    return CheckedHFLM(pretrained=model, tokenizer=tokenizer, batch_size=8,
                       max_length=2048, add_bos_token=False)


def archive_initial_ledgers(out, tags, cache_tags):
    original = out / "unguarded_initial_task_ledgers"
    original.mkdir(exist_ok=True)
    active = out / "downstream"
    active.mkdir(exist_ok=True)
    marker = out / "guarded_evaluation_setup.json"
    if not marker.exists():
        moved = []
        for tag in tags:
            path = active / f"{tag}.jsonl.gz"
            if path.is_file() and tag not in cache_tags:
                if (original / path.name).exists():
                    raise RuntimeError(f"archive already exists for {tag}")
                path.replace(original / path.name)
                moved.append(tag)
        e16.atomic_json(marker, {"protocol": PROTOCOL, "initial_ledgers_to_recheck": moved})
    return original


def evaluate(model, tokenizer, book, held, roles, source, pilot, out):
    tags = dict.fromkeys([book.q0, *(tag for d in roles.values() for tag in d.values())])
    stage1.DOC_IDS = e16.read_json(source / "dev_task_doc_ids.json")
    stage_cache = source / "stage1/stage1_task_scores.jsonl.gz"
    prior, expected = stage1.load_progress(stage_cache, stage1.DOC_IDS)
    cache_tags = {tag for tag in tags if (pilot / "downstream" / f"{tag}.jsonl.gz").is_file()
                  or all((tag, t) in prior for t in stage1.TASKS)}
    original = archive_initial_ledgers(out, tags, cache_tags)
    nll_file, diag_file = out / "language_nll.json", out / "language_nll_diagnostics.json"
    status_file = out / "evaluation_status.json"
    nll = e16.read_json(nll_file, {})
    diagnostic = e16.read_json(diag_file, {})
    status = e16.read_json(status_file, {})
    ledger_dir = out / "downstream"
    lm = None
    torch.cuda.empty_cache()
    for i, tag in enumerate(tags, 1):
        print(f"E17A evaluation {i}/{len(tags)} {tag}", flush=True)
        if tag not in nll:
            with book.applied(tag, verify=True):
                nll[tag], issue = evaluate_nll(model, held)
            if issue:
                diagnostic[tag] = issue
                e16.atomic_json(diag_file, diagnostic)
                print(f"E17A nonfinite NLL {tag[:12]} {issue}", flush=True)
            e16.atomic_json(nll_file, nll)
        path = ledger_dir / f"{tag}.jsonl.gz"
        progress, _ = stage1.load_progress(path, stage1.DOC_IDS)
        state_status = status.setdefault(tag, {})
        if set(state_status) == set(stage1.TASKS):
            complete = {task for task, row in state_status.items() if row["status"] == "complete"}
            failed = set(stage1.TASKS) - complete
            if ({t for key, t in progress if key == tag} != complete
                    or any(state_status[t]["status"] != "nonfinite_loglikelihood" for t in failed)):
                raise RuntimeError(f"task ledger/status mismatch {tag}")
            continue
        tmp = path.with_suffix(".tmp")
        tmp.unlink(missing_ok=True)
        from_pilot = pilot / "downstream" / f"{tag}.jsonl.gz"
        pilot_rows, _ = stage1.load_progress(from_pilot, stage1.DOC_IDS)
        current = dict(progress)
        if path.is_file():
            import shutil
            shutil.copyfile(path, tmp)
        for task in stage1.TASKS:
            key = tag, task
            if key in current or task in state_status:
                continue
            if key in pilot_rows:
                stage1.add_task_row(tmp, current, expected, tag, task, pilot_rows[key]["scores"],
                                    "E16B_compatible_cache", str(from_pilot))
            elif key in prior:
                stage1.add_task_row(tmp, current, expected, tag, task, prior[key]["scores"],
                                    "E16A_compatible_cache", str(stage_cache))
        missing = [t for t in stage1.TASKS if (tag, t) not in current and t not in state_status]
        if missing:
            if lm is None:
                lm = guarded_hflm(model, tokenizer)
            ctx = SimpleNamespace(book=book)
            # Group tasks for healthy held-out endpoints. If grouped scoring encounters a
            # failure, isolate only the uncommitted tasks to retain valid per-task results.
            if all(v is not None for v in nll[tag].values()):
                try:
                    stage1.score_missing_tasks(ctx, lm, tag, missing, e16, tmp, current, expected)
                except NonFiniteLogLikelihood:
                    pass
            for task in missing:
                if (tag, task) in current:
                    continue
                try:
                    stage1.score_missing_tasks(ctx, lm, tag, [task], e16, tmp, current, expected)
                except NonFiniteLogLikelihood as exc:
                    state_status[task] = {"status": "nonfinite_loglikelihood", "detail": str(exc)}
                    print(f"E17A task nonfinite {tag[:12]} {task} {exc}", flush=True)
        prior_file = original / path.name
        if prior_file.exists():
            before, _ = stage1.load_progress(prior_file, stage1.DOC_IDS)
            recheck = {t: ((tag, t) in current and current[tag, t]["scores"] == row["scores"])
                       for (key, t), row in before.items() if key == tag}
            print(f"E17A guard recheck {tag[:12]} {recheck}", flush=True)
        for t in stage1.TASKS:
            if (tag, t) in current:
                state_status[t] = {"status": "complete", "source": current[tag, t]["source"]}
        if set(state_status) != set(stage1.TASKS):
            raise RuntimeError(f"missing terminal task status for {tag}")
        if tmp.is_file():
            tmp.replace(path)
        e16.atomic_json(status_file, status)
        print(f"E17A state committed {i}/{len(tags)} {tag[:12]} "
              f"valid_tasks={len(current)} failure_tasks={sum(r['status'] != 'complete' for r in state_status.values())}", flush=True)
    if not diag_file.exists():
        e16.atomic_json(diag_file, {})
    print("E17A evaluation complete", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "pilot", "out", "plan"):
        p.add_argument("--" + name, required=True, type=Path)
    args = p.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(6)
    torch.backends.cuda.matmul.allow_tf32 = True
    e16.set_seed(20261130)
    audit, frozen, historical, input_provenance = e17.read_inputs(args.root, args.pilot, args.source)
    manifest_path = args.out / "e17a_frozen_endpoints.json"
    manifest = e16.read_json(manifest_path)
    expected = {**input_provenance, "plan_sha256": e16.SHA(args.plan), "runner_sha256": e16.SHA(Path(e17.__file__))}
    if manifest["status"] != "frozen" or any(manifest["provenance"][k] != v for k, v in expected.items()):
        raise RuntimeError("E17A frozen input provenance changed")
    print("Verifying frozen windows and Q0 for guarded evaluation", flush=True)
    _, held = e17.load_windows(audit, frozen)
    anchor = e16.read_json(args.root / "RQ1-E09-LLAMA-PT2-20261127-42143/frozen_decisions.json")
    for name, seqs in held.items():
        if [e16.orig.fingerprint(s) for s in seqs] != anchor["eval_window_sha256"][name]:
            raise RuntimeError(f"{name} held-out windows changed")
    model, tokenizer, book = e17.load_model_and_book(audit, expected["q0"])
    roles = {}
    for key in e17.WINDOWS:
        path = args.out / f"{key}_endpoints.json"
        if e16.SHA(path) != manifest["windows"][key]:
            raise RuntimeError(f"frozen endpoint bundle changed: {key}")
        endpoints = e16.read_json(path)["endpoints"]
        roles[key] = {}
        for name, row in {**endpoints, **historical[key]}.items():
            tag = book.register(row["actions"], require_removal=name != "free128")
            if tag != row["tag"]:
                raise RuntimeError(f"patch identity changed {key}/{name}")
            with book.applied(tag, verify=True):
                pass
            roles[key][name] = tag
    if e16.read_json(args.out / "evaluation_roles.json") != {"q0": book.q0, "windows": roles}:
        raise RuntimeError("frozen evaluation roles changed")
    evaluate(model, tokenizer, book, held, roles, args.source, args.pilot, args.out)
    e16.atomic_json(args.out / "run_profile.json", {
        "guarded_invocation_seconds": time.perf_counter() - start,
        "gpu": torch.cuda.get_device_name(0), "guarded_evaluator_sha256": e16.SHA(Path(__file__)),
    })


if __name__ == "__main__":
    main()
