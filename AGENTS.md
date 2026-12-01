# Codex Research Agent for After_TernRefine

For research tasks call the project skill `$ternrefine-research` at `.agents/skills/ternrefine-research/SKILL.md`.
Read README.md, CODE_SCOPE.md, docs/REPRODUCIBILITY.md, remote-tools/README.md and research-agent/RESEARCH_PLAN.md first.

Important: this repo contains E01–E18 historical SOURCE SCRIPTS but not their actual experiment outputs, checkpoints, datasets or original cluster history. Never invent historical metrics, results, reproduction status, or statistical significance.

Default experiment limits: CPU only, at most one toy test per cycle, at most 20 minutes total, no new spend, no model/data downloads, no external upload, no merge, no secrets. Work in a separate branch or worktree. Larger experiments require approval.

Preserve groupwise side-state cardinality and codebook, coordinate disjointness, split separation and Q0/SSR provenance. Never select edits using test or downstream data. A synthetic mechanism probe is not proof of actual NLL or downstream improvements.

Use Superpowers skills (brainstorming, writing-plans, systematic-debugging, verification-before-completion) only if actually available in the Codex runtime; read and follow their instructions. Do not falsely claim to have invoked them.

Report exact git SHA, commands, exit codes, input hashes, split/seed, logs and limitations. Send high-signal summary via Codex task review; external delivery requires separate setup.
