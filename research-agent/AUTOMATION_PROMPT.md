# Optional Codex Automation prompt: planning-only review

If the user explicitly creates a recurring review, call `$ternrefine-research` in the same configured repository. Re-read `research-agent/RESEARCH_PLAN.md`, `RESEARCH_GOAL.md`, the ledger, and any newly available original source reports. Do not merely repeat a previous conclusion.

The default recurring task is **planning and evidence reconciliation only**. Reassess whether the cross-group, real-byte-budget question remains feasible and non-redundant; identify new evidence that changes its go/no-go status. Do not launch a toy probe, model evaluation, GPU run, data download, or new cloud resource. A future experiment requires a separate explicit user request.

Write a dated memo under `research-agent/runs/` only if the configured environment and data access are appropriate. Clearly label missing original reports, packer/loader/kernel, and task-family confirmation as `UNKNOWN`. Do not promote handoff summaries or source code into verified experimental findings.

Do not create the Automation from this prompt. Automation creation, external messages, public results, and budget increases require a separate user request.
