# inference-cloud-drills

Sixteen one-hour drills that each rebuild one core mechanism of a production LLM inference cloud:
filter → score → pick routing, Dynamo's KV-aware cost and softmax picker, session soft affinity,
an atomic admission ledger, one vLLM v1 scheduler step with preemption, output-length quantile
reservation, engine config and memory feasibility, request timelines and goodput denominators,
capacity and cost arithmetic, evidence-based diagnosis, noise-aware config selection, worker drain
with an admission fence, Argo-style canary analysis, an experience dataset gate and off-policy
evaluation. Every drill mirrors vLLM, NVIDIA Dynamo or Argo Rollouts at pinned commits and quotes
numbers measured on a single-GPU Kubernetes inference lab. CPU only. Quick start: `./check.sh a1`.
The rest of this README is in Chinese.

---

16 道一小时的实现题，每题复刻 LLM 推理云的一个核心机制，对照 vLLM、NVIDIA Dynamo、Argo Rollouts 的固定版本源码。只需要 CPU。

- 本地浏览：打开 `index.html` · PDF：`inference-cloud-drills.pdf`
- `mine/` 接口骨架 · `tests/` 验收测试 · `solutions/` 带注释的参考解
- 每题的讲解与提示：`hints/<stem>.html`；领域知识：`knowledge/`

## 快速开始

    python3 -m venv .venv && .venv/bin/pip install pytest
    ./check.sh a1                # 测你写的 mine/a1_*.py
    ./check.sh a1 --solutions    # 测参考解
    ./check.sh all

## 目录

    drills.json        题目、track、固定版本、知识页（唯一的配置来源）
    mine/              你写代码的地方（骨架，所有函数 raise NotImplementedError）
    tests/             验收测试
    solutions/         参考解，注释讲“为什么”
    src/               讲解页和知识页的 Markdown 源
    index.html  hints/  knowledge/  inference-cloud-drills.pdf   构建产物

## 怎么做一道题

1. 读讲解页（5–10 分钟）。
2. 在 `mine/` 里实现，限时为卡片上的分钟数。
3. 跑测试；卡住 10–15 分钟再按 L1 → L2 → L3 看提示。
4. 对照参考解和“面试官追问 & 对照源码”。

## 进度表

| ✓ | 编号 | 题目 | 分钟 | 难度 |
|---|----|------|-----|-----|
| ☐ | A1 | Filter → Score → Pick：可行集、拒绝原因、过期遥测 | 40 | 中 |
| ☐ | A2 | KV-aware 成本：链式前缀哈希、衰减的 overlap credit、softmax 选择 | 60 | 难 |
| ☐ | A3 | 会话软亲和：TTL 绑定、流式 lease、spill 与 failover | 45 | 中 |
| ☐ | B1 | 原子准入账本：预留、lease 过期回收、epoch fencing | 45 | 中 |
| ☐ | B2 | vLLM v1 调度一步：running 优先、长 prefill 上限、chunked prefill、抢占 | 70 | 难 |
| ☐ | B3 | 输出长度分位数预留：收缩分位数、覆盖率检验、预留门 | 50 | 中 |
| ☐ | B4 | 引擎配置校验与显存可行性 | 45 | 中 |
| ☐ | C1 | 请求时间线：延迟分解、goodput 口径、截断检测 | 45 | 中 |
| ☐ | C2 | 容量规划：Little's Law、KV、N+1 与 surge、P/D 盈亏平衡 | 40 | 易 |
| ☐ | C3 | 成本杠杆：cost per good、前缀复用、量化余量、投机解码 | 50 | 中 |
| ☐ | D1 | 证据驱动的瓶颈诊断 | 45 | 中 |
| ☐ | D2 | 噪声下的约束 + Pareto 配置选择 | 50 | 中 |
| ☐ | D3 | Worker drain 状态机与 admission fence | 50 | 中 |
| ☐ | D4 | Canary 判定：Argo 的 metric 评估 + 推理 SLO 测量 | 55 | 难 |
| ☐ | E1 | Experience 数据闸门：join、泄漏、合法动作、截尾 | 50 | 中 |
| ☐ | E2 | 离线策略评估：IPS、SNIPS、DR、ESS 与拒绝 | 50 | 难 |

## 重新生成页面

    bash <toolkit>/run.sh build_drills.py drills.json --strict --pdf

`<toolkit>` 是 practice-drills-zh skill 的 `toolkit/` 目录。

## License

原创内容（题目、测试、参考解、讲解）使用 MIT 许可证；链接到的上游代码遵循各自的许可证。
