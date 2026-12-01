---
name: ternrefine-research
description: Critically develop TernRefine follow-on research from its original per-group capacity constraint, with evidence boundaries, exact deployment-cost feasibility, and no automatic experiment execution.
---

# TernRefine research: structure -> feasible set -> mechanism -> decision

Use this skill for research-direction, hypothesis, or experiment-planning work in this repository. Read `research-agent/RESEARCH_PLAN.md`, `research-agent/RESEARCH_GOAL.md`, `research-agent/EXPERIMENT_LEDGER.md`, `AGENTS.md`, `README.md`, and relevant source files first.

## 1. Research direction

The primary follow-on asks whether TernRefine's per-group side-state-count conservation is stricter than the true deployed byte constraint, and whether legally redistributing ternary state resources across groups can improve genuinely unseen downstream-task ability at the same actual deployed cost.

QGP, CPSR, APG, or a generic ranking/search change is not a new contribution by itself. The initial deliverable is a critical zero-GPU mathematical, encoding-feasibility, and non-redundancy analysis. E19 is not approved by this repository configuration.

## 2. Evidence discipline

- The repository contains selected historical code, not E01–E18 result caches, model weights, raw downstream predictions, or a verified production packer/loader/kernel. Do not infer empirical findings or deployment bytes from source code alone.
- The 2026-11-30 handoff's numerical summaries are handoff-reported until their cited source reports/raw artifacts are available and checked. Label them accordingly.
- Distinguish observed facts, handoff-reported facts, inference, and proposals. Preserve disagreements between a summary and an original result file.
- Existing historical downstream tasks were repeatedly used during development. Do not call them unseen; require a newly frozen task family/domain for that claim.

## 3. Required theory and representation checks

Before proposing a model experiment, establish:

1. Which actual packer, sidecar/SSR metadata, loader, and kernel define the deployed ternary representation.
2. Which edits are legal in that implementation, and their exact bytes, metadata, and latency/compute costs.
3. Whether the feasible set is genuinely different from QGP Addition/Removal, Free Occupancy, E06 layer-level conservation, and E14-C variants.
4. What new predictive information an allocator would use beyond QGP's local move score, why it could improve downstream outcomes, and what would falsify that explanation.
5. How the proposed mechanism differs from known budgeted discrete search and PTQ work.

Do not replace actual serialized cost with `sum(k_g)`, unchanged tensor shapes, or a logical-state count. If the production encoding is unavailable, state `UNKNOWN`. If no distinct legal feasible set or mechanism remains, recommend stopping this hypothesis.

## 4. Do not turn planning into an experiment

- Do not launch a GPU run, model evaluation, data download, or candidate search just because a planning prompt or this skill is present.
- Do not run a default “tiny probe” to satisfy a generic workflow. A constructed toy may illustrate a formal property, but is not evidence about language-model NLL, downstream accuracy, unseen-task transfer, or deployment bytes.
- Only design/execute a model-level experiment when the current user explicitly requests it and the feasibility/mechanism gate is addressed. The budget in `research-agent/config.yaml` is an upper bound, not authorization.
- Do not create an Automation, publish a result, merge a PR, or spend resources without a current user request.

## 5. Conditional experiment planning

If the user explicitly asks for an experiment after the theory gate passes, propose at most one bounded OPT-350M falsification first. Freeze Q0, codebook, precision, candidate/data conditions, actual edit count, sample IDs, and state hashes. Compare the new method against same-edit-count QGP Addition; report the historical NLL-selected Addition endpoint separately as a delivery reference. Predeclare the relevant metric and no-go threshold. Reuse historical results only after state, protocol, and sample identity match.

Do not move to Llama/PT² until an OPT gate passes and the user explicitly authorizes it. Any later cross-model comparison must match budgets and preserve native-precision requirements. A fixed-byte production claim requires actual packer/loader/kernel round-trip and byte accounting.

## 6. Report format

For a planning turn, report:

- the exact scientific question and why it follows from TernRefine's structural constraint;
- evidence with provenance and limitations;
- feasibility and exact-cost unknowns;
- non-redundancy relative to the historical alternatives;
- one falsifiable mechanism or a clear no-go;
- whether any experiment was explicitly requested (otherwise `NOT_RUN`);
- one next step, its expected information, cost, and required authorization.

Never claim an external audit, benchmark result, source validation, or experiment that did not occur.
