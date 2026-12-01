---
name: research-methodology
description: Use when planning, implementing, running, or reporting a reproducible scientific study, especially when evidence is incomplete, a baseline must be matched, or an experiment is blocked.
---

# Research methodology: question → falsifiable test → decision

**Core principle:** Make the next research decision from verifiable evidence. A rigorous negative result moves the project forward; repeated audits without a decision do not.

This is a reusable scientific-method skill, **not a project hypothesis or experiment authorization**. Read the current user request and repository operating rules first. Load the current project question only as needed. Historical plans, task prompts, experiment names, and handoff summaries are sources, not standing instructions that override a changed question.

## 1. Identify the actual decision

In a short research brief, specify:

- **Question:** which uncertainty or capability matters to the user?
- **Hypothesis and mechanism:** a causal or predictive claim; why it might work, and a competing explanation.
- **Decision:** what result would change the next action? State success, disconfirmation, and inconclusive criteria *before* observing outcomes.
- **Scope:** smallest real experiment or analytical proof capable of distinguishing the hypotheses. Use a toy test only for software/math invariants, never as model-performance evidence.

If no experiment is needed to decide, deliver the proof, reproduction, or evidence reconciliation directly. Do not turn every request into another audit. If an experiment is requested and is feasible and authorized, implement and run the smallest discriminating test rather than drafting successive plans.

## 2. Trace evidence and avoid false comparisons

Distinguish **observed/reproduced**, **reported by an external or handoff source**, **inferred**, **proposed**, and **UNKNOWN**. Cite file paths, commit/revision, exact run identifiers, log lines, and evaluation protocols when available. Never infer an experimental result from a runner script, model ability from a CPU unit test, or actual deployment cost from logical tensor shape.

Compare methods only under an explicit protocol match: starting state/checkpoint, dataset splits and sample identity, preprocessing/tokenizer, numeric precision, candidate pool, optimization compute, number and meaning of edits, validation procedure, and metric implementation. If a factor differs, record it instead of declaring a causal win. Check prior literature before making a novelty or first-of-kind claim; an alternative name or larger search space is not evidence of a new mechanism.

Treat development-exposed benchmarks as development data. A claim about *unseen* transfer requires a task family or domain frozen before design and endpoint selection. Evaluate effect sizes, paired uncertainty when possible, and task-specific regressions rather than just a macro score.

## 3. Freeze the input and information boundary

Before fitting or evaluating, record:

- Exact artifact identities and hashes, representation/metadata, model revision, precision, and a load/reload consistency check.
- **Information boundary:** which data and upstream model artifacts may be used to *construct* a starting artifact, and which inputs the *method being evaluated* may access after that artifact is frozen. These are different phases. Enforce the declared boundary in code; do not silently reuse upstream labels, weights, or derived metadata that leak forbidden information.
- Data roles: **fit**, **selection**, **held-out validation/test**; sources, sample IDs, and whether any task was development-exposed.
- Baselines: same-input/same-budget strong baseline, no-change anchor, and any historical delivery reference kept separate from a matched control.

If a required checkpoint, serializer, metric, or dataset is absent, identify the missing artifact and whether it can be recreated *without changing the question*. A newly reconstructed starting point is a **new protocol family** until identities are demonstrated equal. Do not silently substitute it for a historical state.

## 4. Pre-register one discriminating test

Write a concise experiment card: variable changed, controls held fixed, primary metric, data roles, acceptance/rejection thresholds, resource ceiling, and expected failure modes. Start with one hypothesis and one small comparison. Ablate other components only after the first comparison provides evidence. Separate the performance objective from diagnostic proxies; optimizing a proxy is not evidence of target generalization.

Before code execution, verify feasibility only along the **critical path** (required artifact, dependency imports, invariant checks, accessible compute, and permission). An unrelated production-format audit must not block a research-stage experiment unless the claim or implementation actually depends on that format.

## 5. Implement, run, and verify

- Follow relevant engineering skills for design, tests, debugging, and verification; prefer a test that fails for the intended reason before implementing a fix.
- Run a quick, **real** preflight: load/checkpoint identity, baseline reproduction if available, data split integrity, finite numerics, reversible edits, output directory, and version hashes. Preserve historical artifacts read-only.
- Run the pre-registered comparison within the explicitly authorized budget. Do not auto-expand seeds, models, GPU time, network use, paid resources, data uploads, publishing, or permissions. A budget configuration is a **ceiling, not authorization**.
- Record the exact command, environment versions, seed, source revision, input/output hashes, full logs, and actual resource use. Verify artifacts exist before claiming completion.

## 6. Classify the outcome correctly

Use one primary state for each attempt:

| State | Meaning | Research interpretation |
| --- | --- | --- |
| `NOT_RUN` | No execution was requested or authorized | No evidence about the hypothesis |
| `START_BLOCKED` | Required artifact, environment, dependency, or permission absent before scientific evaluation | Not a negative result |
| `INVALID_RUN` | Started but protocol, parity, leakage, or numeric checks failed | Not interpretable evidence |
| `SCIENTIFIC_POSITIVE` | Valid pre-registered comparison supports the hypothesis | Report magnitude and uncertainty; not proof of universality |
| `SCIENTIFIC_NEGATIVE` | Valid pre-registered comparison fails its criterion | Informative disconfirmation within tested scope |
| `INCONCLUSIVE` | Valid run lacks power or leaves competing explanations | State what was learned and what would resolve it |

Report blocked setup and scientific results separately. An empty results JSON or idle GPU cannot be described as a failed method. Do not relabel an exploratory win as confirmatory after viewing it.

## 7. End with a decision, not another open-ended audit

Provide, in order: **verdict/status**, strongest evidence and limitations, what changed in code/data, what is missing, and **one next action** with its expected information and resource/authorization need. Prefer a runnable patch, a precise blocker, or a falsifiable experiment card over multiple overlapping research memoranda.

### Example: missing starting checkpoint

A study compares two search rules using the *same* frozen quantized checkpoint, but only an upstream full-precision checkpoint is available. Report `START_BLOCKED`, not `SCIENTIFIC_NEGATIVE`. If constructing a new quantized checkpoint is allowed in the preparation phase, freeze and hash that new checkpoint **once**, run both rules against it, and label it a **new matched protocol**. A purported historical baseline remains unmatched until starting-state identity is verified. A method advertised as quantized-only must not consume full-precision weights or teacher outputs during its optimization phase.

## Quick check

**Question fixed? Input information boundary explicit? Matchable baseline? Data leakage prevented? One outcome-determining test? Execution authorized? Evidence provenance recorded? State correctly classified? Next decision stated?**
