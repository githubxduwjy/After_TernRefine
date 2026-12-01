# Codex Research Iteration Kit

本配置已合并到目标仓库根目录。此说明保留配置包的使用方法；仓库根 `README.md` 提供入口。
这套配置适用于机器学习/计算研究：读取目标与历史实验 → 给下一步 idea 排序 → 在 Codex Cloud 执行一次低成本验证 → 生成带证据的报告。

## 快速开始

1. 在 Codex Cloud 中连接**正确的 GitHub 仓库与分支**，配置仓库所需的基础环境和依赖（云端是否有 GPU 需单独确认）。
2. 本包的项目 Skill、`research-agent/` 配置与根 `AGENTS.md` 已安装。先审阅研究目标模板和预算，再决定是否使用。
3. 编辑 `research-agent/RESEARCH_GOAL.md`，写下研究问题、指标、当前最好结果、历史实验路径、约束。若仓库文档已明确这些信息，也可以先让 Codex 自动提取并填上供审核。
4. 编辑 `research-agent/config.yaml` 中的 `baseline_command` 与 `tiny_experiment_command`（如果项目有对应命令），或者允许 Codex 从现有脚本中选择低成本的等价命令并**明确记录选择依据**。
5. 只有当前用户明确授权后，才在 Codex 中开启云端任务并使用 `research-agent/CODEX_TASK_PROMPT.md`。先审核一轮报告和预算执行情况。
6. 周期 Automation 是可选项，必须在用户明确要求后单独创建；合并本配置包不会创建 Automation。通知能力因端侧设置而异；如需邮箱/聊天消息推送，请另外配置授权的消息集成。这里不会假装已经发出外部消息。

## 预设安全边界

- 默认 **CPU、单实验、20 分钟内、不得新增付费 GPU/云资源、不得泄露私有数据**。
- 没有配置研究目标、无法比较 baseline 或无法执行实验时：报告阻塞，不虚构效果。
- 修改保留在独立分支/工作树，不自动合并、删除历史成果或改动主分支。
- “最小实验通过”仅说明初步证据/可运行性；不能代替多 seed / 全规模 / 显著性验证。

## 内容结构

- `AGENTS.md` — 根目录通用约束；与仓库原有说明合并。
- `.agents/skills/research-iteration/SKILL.md` — Codex 项目级 Skill。
- `research-agent/RESEARCH_GOAL.md` — 研究目标与评价契约。
- `research-agent/config.yaml` — 预算、命令、路径、边界。
- `research-agent/EXPERIMENT_LEDGER.md` — 历史/未来实验台账。
- `research-agent/REPORT_TEMPLATE.md` — 证据化结果报告模板。
- `research-agent/CODEX_TASK_PROMPT.md` — 首次任务提示词。
- `research-agent/AUTOMATION_PROMPT.md` — 周期任务提示词。
- `research-agent/scripts/check_result.py` — 结果 JSON 的最小完整性检查。
- `research-agent/tests/test_check_result.py` — 检查器单元测试。

## 如何调用 Skills

Codex 可自动发现 `.agents/skills/` 下的项目级 Skill，也可以在任务描述中显式写出 `$research-iteration`。
如果你的 Codex 运行环境可用 **Superpowers** 插件，优先借用其真实可用的技能（例如 `brainstorming`、`writing-plans`、`systematic-debugging`、`verification-before-completion`），但不能仅仅写一句“调用了”却没有实际读取和执行。

Codex Cloud 是云端代码执行环境，不等于自动拥有 GPU、实验数据、外部网络或任意算力额度；以上都应以该仓库环境实测和预算为准。
