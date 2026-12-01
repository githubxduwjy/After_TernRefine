# TernRefine research workflow

This project workflow starts from TernRefine's structural constraint, not from a generic “idea → tiny experiment” loop. Read `RESEARCH_PLAN.md`, `RESEARCH_GOAL.md`, and `EXPERIMENT_LEDGER.md`; the root `AGENTS.md` and `.agents/skills/ternrefine-research/SKILL.md` define operating boundaries.

## Current direction

The central question is whether per-group side-state-count conservation is stricter than the actual deployed byte constraint, and whether legal cross-group state-resource redistribution can improve unseen-task capability at the same true serialized cost.

The first deliverable is a zero-GPU feasibility, mathematical, and non-redundancy analysis against existing Addition, Removal, Free Occupancy, E06, and E14-C results. The repo's default config does not authorize experiments. E19 is not approved, and no default CPU toy probe substitutes for the required analysis.

## Before using this workflow

1. Check whether the original handoff source reports, raw result caches, and production encoder/packer/loader/kernel are actually available. This repository contains selected source code but not those historical artifacts.
2. Reconcile the research question and no-go conditions in `RESEARCH_PLAN.md` with the current user request.
3. Keep the current default budget: CPU-only, 20 minutes, zero new spend, no network, and no external data upload. A higher limit requires explicit user authorization and a matching config update.
4. Do not launch an experiment, create a scheduled Automation, publish results, or merge a PR unless the current user explicitly asks.

## Files

- `RESEARCH_PLAN.md`: scientific direction, feasibility gates, conditional experiment sequence.
- `RESEARCH_GOAL.md`: concise research objective and evidence boundaries.
- `EXPERIMENT_LEDGER.md`: handoff-reported historical evidence and current status.
- `config.yaml`: budget and repository paths.
- `REPORT_TEMPLATE.md`: research/feasibility memo; experiment section is conditional on explicit authorization.
- `CODEX_TASK_PROMPT.md`: theory-first first task, no experiment by default.
- `AUTOMATION_PROMPT.md`: optional planning-only review prompt; no Automation is created by this repository update.
- `scripts/check_result.py`: structural check for a result JSON; it does not validate scientific evidence.
- `tests/test_check_result.py`: checker tests; not run during this documentation update.

The user-supplied handoff pack is not stored in this public repository. Its numbers remain handoff-reported until their source reports or raw artifacts are available and checked.
