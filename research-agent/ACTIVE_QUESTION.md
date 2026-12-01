# Active research question (provisional; user instructions take precedence)

**Updated:** 2026-12-01. **Status:** working project context, not an approved experiment or validated method.

## Current question

Can a **Q0-only**, teacher-free, post-quantization *discrete refinement* method improve genuinely unseen downstream generalization from an already quantized ternary language model, using a controlled edit budget and calibration text, without requiring access to the original FP model **during refinement**?

A full-precision source may be used **once in a separately declared preparation phase** to construct an Affine OPT-350M starting checkpoint. Save and reload the frozen ternary Q0, codebook, metadata, native precision, model revision and hashes; remove FP weights and FP-derived sign-label shortcuts from the V3 optimization interface. If this new Q0 differs from historical Q0, results are a **new protocol family**; regenerate matched baselines rather than borrowing historical scores.

## Minimum first experiment (conditional, not authorized by this document)

- Compare Q0-only frontier scoring with LM-CE scoring under **identical** Q0, legal edits/candidate pool, search, numeric precision, edit count, calibration partitions and compute budget.
- Include no-change Q0 and a matched-budget QGP Addition arm as separate reference, making its FP-side-label information access explicit if applicable.
- Hold fit/selection/test roles apart; do not select a patch using final downstream accuracy. Historical QA benchmarks are development-exposed.
- Pre-register the metric, falsification threshold, dataset IDs, source revision, stopping rules, and logging before model execution.
- Interpret actual finite-edit outcomes and any task regressions; CPU contract tests show implementability, not task generalization.

## Artifact and evidence boundaries

The public `main` repository contains historical TernRefine code and research files. Do **not** assume separately delivered V3 source/wheel, full Q0 states, original result caches, or production packer are in this checkout. If any required artifact is missing, report `START_BLOCKED`, name it precisely, and do not label the hypothesis failed.

Actual serialized deployment-byte neutrality is **not** established; do not claim it as an outcome without a real encoder/loader and complete accounting. It is distinct from the present Q0-only generalization question.

## Historical material

`RESEARCH_GOAL.md`, `RESEARCH_PLAN.md`, the E01–E18 analyses, and the old E19 deployment-byte hypothesis remain useful **historical** context. They do not automatically override the current user question or force pre-experiment deployment auditing.

## Resource gate

The default `research-agent/config.yaml` still permits **zero GPU minutes**, no new spend, and no network or external uploads. A current explicit user instruction and the actual execution permissions must resolve any requested resource use before running. This file grants no experiment authorization.
