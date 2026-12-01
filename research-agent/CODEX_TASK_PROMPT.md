# TernRefine follow-on research: first task

在当前仓库中调用 `$ternrefine-research`。先确认仓库、分支和 commit，再阅读 `AGENTS.md`、`research-agent/RESEARCH_PLAN.md`、`research-agent/RESEARCH_GOAL.md`、`research-agent/EXPERIMENT_LEDGER.md`、核心实现与相关历史协议。

## 本轮目标

批判性分析这一个研究问题：**TernRefine 的逐组 side-state 数量守恒是否比真实部署字节约束更严格？若是，是否存在合法的跨组三值资源重分配机制，能在真实部署字节不增加的条件下改善未见下游任务？**

先检查真实序列化表示、packer/loader/sidecar/SSR/kernel 规则，定义可行集合，再比较它与 QGP Addition/Removal、Free Occupancy、E06 和 E14-C 的关系。最后说明额外优化信息从哪里来、能否预测任务相关收益、什么证据会否定方向。区分手册报告、已核验事实、推断和提案；仓库目前不含 handoff 所引用的原始结果报告、原始缓存或生产部署实现。

## 本轮边界

- **本轮只做理论、表示可行性和创新性分析；不运行实验、模型评测、toy probe、测试套件或 GPU。**
- 不设计实验矩阵，不提出预设的 E19。E19 尚未立项。
- 不把每组 top-1 候选预筛选、Top-K 扩大、APG 参数调整或更多梯度当作主研究方向。
- 不声称固定部署字节，除非核对真实 packer/loader/kernel 并计算完整 sidecar/元数据成本。
- 不把历史四项 QA 任务称为未见任务。

## 输出

写一份简洁的研究备忘，包含：问题定义、现有强基线与反对证据、真实编码可行性状态、与旧方法的非重复性、最多一个主机制和明确 no-go 条件。若硬件/编码实现或历史原始结果在仓库不可用，标记 `UNKNOWN` 并指出所需来源；不要填造指标。只有理论门槛通过后，再提出一个条件性 OPT-350M 实验设计，且明确那仍需用户另行授权。
