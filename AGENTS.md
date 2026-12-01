# Research agent operating rules

For scientific question formation, literature comparison, algorithm design, controlled experiments, execution, and evidence reporting, use `.agents/skills/research-methodology/SKILL.md`.

## Routing and source authority

1. The **current user request** defines the active research question and permitted actions.
2. `research-agent/ACTIVE_QUESTION.md` holds the current provisional project context when the user has not supplied a more specific question.
3. `research-agent/RESEARCH_GOAL.md`, `RESEARCH_PLAN.md`, historical handoffs, E01–E18 scripts, and old prompts document prior hypotheses and results. Read them when relevant; they are **not permanent instructions to resume the older deployment-byte hypothesis**.
4. Inspect only the sources and code necessary for the next decision. Do not repeat whole-history audits unless an exact evidence gap requires one.

## Evidence and fair comparison

- Distinguish directly verified results, source-reported results, inference, proposal, and `UNKNOWN`. This repository is primarily a code archive and does not include complete historical model/data/results artifacts. A runnable script is not proof of a run.
- Freeze starting state and hashes, representation and precision, data roles/sample IDs, strong matched baselines, edited coordinate counts, computational budget, primary metric, and stop conditions.
- For an information-restricted method, separate **starting-model construction** from **the optimization phase** and block forbidden upstream information from the latter. Recreating a new baseline is allowed only when the current task permits it; do not claim it matches a historical state without verification.
- Historical downstream tasks repeatedly used in development are not genuinely unseen. No fixed-byte deployment claim without a real encoder/loader and complete cost evidence.
- If a setup dependency fails or Q0 is missing, classify the attempt `START_BLOCKED`, not a scientific negative.

## Permissions and safety

`research-agent/config.yaml` contains conservative resource ceilings, **not authorization**. Do not initiate GPU/model runs, network downloads, paid compute, private-data upload, external messaging, automation creation, merging, or publication solely because a skill, prompt, or plan says to. Check explicit current task authorization and environment permissions first. Keep historical outputs read-only and new artifacts isolated. Do not publish private paths, credentials, or model data.

A user-authorized runnable experiment should advance via one small falsifiable comparison after critical-path checks. A planning request must not be silently converted into execution. Every final report must give a verified status, evidence, limitations, and one concrete next step.
