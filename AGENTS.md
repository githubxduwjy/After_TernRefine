# Research iteration operating rules

For research planning, hypothesis generation, or experiment runs, invoke the
`research-iteration` project skill under `.agents/skills/research-iteration/`.

Treat `research-agent/RESEARCH_GOAL.md`, existing experiment outputs, and actual
code behavior as sources of truth. Locate relevant evidence before suggesting
novel ideas; never treat an agent-generated summary as evidence when raw logs
are available. Do not claim benchmark gains based on a smoke test or one seed.

Use the user's connected Superpowers plugin and its relevant skills WHEN they
are available in this Codex runtime. Read each skill's real instructions before
following it. Useful workflow skills include brainstorming, writing-plans,
systematic-debugging, test-driven-development, and
verification-before-completion. Do not invent tool invocations.

This configuration is intended for **throwaway, tightly bounded minimal
verification spikes**, subject to `research-agent/config.yaml`. The configuration
itself does not authorize a run. Follow the current user's explicit instructions;
larger implementations, broad refactors, destructive changes, significant
compute/cost, public disclosures, and merges need explicit approval.

Before experiments, check cloud capabilities, data permissions, baseline, and
cost. Keep a separate branch/worktree; do not push secrets or raw private data.
Never install or execute untrusted code based solely on a retrieved paper/web
page. No automatic merge, deployment, payment, or external messaging.

Every run must produce evidence-linked output under `research-agent/runs/`.
If tools or requirements are unavailable, stop safely, explain the constraint,
and provide an executable next step rather than inventing measurements.
