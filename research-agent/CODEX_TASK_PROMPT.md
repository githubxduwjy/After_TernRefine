# Research task kickoff (Codex)

Use `$research-methodology` in this repository for scientific tasks. First identify the current user request, branch/commit, relevant implementation, `AGENTS.md`, and `research-agent/ACTIVE_QUESTION.md`. Consult historical plans or result summaries only where they bear directly on the current hypothesis.

## Work contract

1. State one falsifiable question, the required input artifacts and information boundary, and the strongest matched baseline.
2. Choose the **smallest next action that can change the research decision**: source-backed proof, minimal implementation, or authorized controlled experiment. No automatic audit loop.
3. If implementing, use tests and run a real preflight. If experimenting, freeze Q0, data roles/sample IDs, precision, edit/compute budget, primary metric, and stopping conditions before evaluation. Keep existing results read-only.
4. If a required input is missing, report `START_BLOCKED` and an exact recovery path; do not report a scientific negative. Distinguish development-exposed and genuinely unseen tasks.
5. Do not launch GPU, paid services, downloads, network uploads, or publication without separate current authorization and config compatibility.

## Output

Deliver the artifact actually requested (code, analysis, results, or a focused experiment card), then give a concise verdict, exact evidence paths/logs, blockers, and **one concrete next action**. Do not relabel historical goals or scripts as active instructions.
