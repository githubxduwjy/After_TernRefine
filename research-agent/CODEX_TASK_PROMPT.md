# Codex Cloud：科研自主迭代（首轮）

请在当前 **Codex Cloud 连接的目标仓库** 中执行 `$research-iteration`。
首先确认当前仓库、分支、git SHA 和云环境，然后认真阅读
`AGENTS.md`、`research-agent/config.yaml`、`research-agent/RESEARCH_GOAL.md`、
`.agents/skills/research-iteration/SKILL.md`。

如果你在本次 Codex 环境可以看到已连接的 Superpowers 插件，请实际读取并按需调用
`brainstorming`、`writing-plans`、`using-git-worktrees`、
`test-driven-development`、`systematic-debugging`、
`verification-before-completion`。遵守技能自身的审批门槛。
此提示词本身不授予实验授权。只有当前用户明确授权且满足预算时，才可执行独立分支上的 **throwaway mini-spike**；
超出范围需要征求批准。不得声称调用了未能访问的 Skill。

目标：基于研究目标、真实历史实验和代码状况，提出 3–5 个可证伪的研究 Idea，
按信息增益/可验证性/预算排序；选 1 个最值得验证的 Idea，
定义严格可比较的 baseline、primary metric 和预先判定准则，
在云端做 **至多一次** 最小实证验证。

总实验运行时间 ≤20 分钟；CPU-only（除非我后续授权），
新增付费资源成本为 0；不得访问/上传未授权数据，不自动合并。
如果无法满足指标、数据、环境、预算，改为可运行性检查或
NOT_RUN 报告，绝对不要捏造数字。

请将报告写到 `research-agent/runs/<UTC timestamp>/report.md`，
同时生成 `result.json`，运行结果校验，
并更新 `research-agent/runs/LATEST.md` 和实验台账。
向我报告时只呈现科研价值最高的发现、证据链接、必要决策和唯一推荐的下一轮实验。
没有真实运行日志时，不得称“最小验证通过”。
