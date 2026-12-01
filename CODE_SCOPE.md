# Curated release scope

The public repository keeps code that is useful for inspecting or reproducing the core method and the completed RQ1 line:

1. The reusable implementation and representative examples from the later cleaned source snapshot.
2. The RQ1 E01–E18 Python source and the analysis dependencies needed to understand the historical sequence.
3. The post-E18 CPU-only evidence-audit implementation.

It intentionally excludes all raw experiment outputs, model weights, checkpoints, dataset/prediction caches, temporary profiles, cluster shell launchers, credentials, the vendored external PT2 checkout, unrelated exploratory branches, and generated figures. The selected experiment scripts are retained as source records and may require their original external assets and path layout. They are not represented as turnkey runs.

The historical RQ1 source archive does not define the current follow-on research direction. The current question is whether TernRefine's per-group side-state-count conservation is stricter than the real deployment-byte constraint, and whether lawful cross-group resource redistribution can improve unseen-task capability at the same deployed bytes. See `research-agent/RESEARCH_PLAN.md`. That direction remains a hypothesis; this repository does not contain the handoff's raw result evidence or an audited production packer/loader/kernel.

No license was added because none was specified in the request.
