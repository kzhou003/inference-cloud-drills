lede: 一套推理云的全局图：它优化什么、一个请求经过哪些层、每一层由谁做唯一的决定，以及 16 道题分别复刻了哪一块。
# 总览：把推理云看成三条闭环

## 问题在哪

“部署 vLLM、前面放个负载均衡”能跑起来，但下面这些事实会把它变成事故：

| 事实 | 不处理的后果 |
|---|---|
| 请求的代价相差几个数量级（50 token 的问答 vs 30K token 的文档） | 按请求数均衡的负载其实极不均衡 |
| KV cache 是容量资源，满了引擎就抢占、重算 | 过载时 goodput 断崖式下跌（lab：2 个副本 96 req/s 时 59 个达标，160 req/s 时只剩 5 个） |
| 前缀可以复用，但只在持有缓存的那台 worker 上 | 随机路由浪费大量 prefill |
| Pod Ready 不等于能服务，Pod 删除不等于请求结束 | 冷启动期间的超时、滚动升级时 HTTP 200 的截断流（lab：20 个） |
| GPU 利用率高不等于用户满意 | 用利用率做目标，会奖励排队 |

所以目标函数不是吞吐，而是**满足 SLO 的有效产出**（goodput），在质量、成本和风险的约束下最大化：

```
maximize   Goodput − λ1·Cost − λ2·TailLatency − λ3·FailureRisk
subject to TTFT_p95 ≤ SLO, TPOT_p95 ≤ SLO, ErrorRate ≤ SLO, Capacity ≥ Headroom
```

## 三条闭环

::: flow 数据面、控制面、改进面
cfg cw=210 rh=104 nw=172
n fast 0 0 "Fast path" "请求 → 路由 → worker" k=acc
n ctl 1 0 "Control path" "发现 → 策略 → 部署" k=warn
n learn 2 0 "Learning path" "日志 → 重放 → 优化" k=vio
n obs 1 1 "可观测性" "指标 · trace · 审计" k=teal
e fast -> obs
e ctl -> obs
e obs -> learn
e learn:t -> ctl:t dash
cap: 毫秒级的数据面不能等训练；秒到分钟级的控制面在验证过的设置之间切换；分钟到小时级的学习面产出新版本，经过 shadow 和 canary 才回到数据面。优先级：硬约束 → 反应式保护 → 自适应控制 → 学习策略。
:::

::: callout analogy 机场
航站楼入口的安检（网关）只管身份和行李限制，不管你坐哪架飞机；值机柜台（Global Router）决定航空公司和航线（模型和池）；登机口调度（worker 级路由）决定具体哪架飞机；机组（引擎）负责把你送到。每一层只做自己的决定：安检员不会替你改签航班，登机口也不会替你换航空公司。
:::

## 一个请求的生命周期

::: flow 七个阶段
cfg cw=176 rh=96 nw=140
n gw 0 0 "Ingress" "认证 · 限流" k=dark
n an 1 0 "请求分析" "ISL · 任务 · 上限" k=acc
n mp 2 0 "模型与池" "能力 · 成本 · 可用" k=acc
n wr 3 0 "worker 路由" "约束 · KV · 负载" k=teal
n ad 4 0 "准入与调度" "预留 · 批次" k=warn
n ex 4 1 "执行" "prefill → decode" k=vio
n acc 3 1 "计费与 trace" "token · 延迟 · 结果" k=pass
e gw -> an
e an -> mp
e mp -> wr
e wr -> ad
e ad -> ex
e ex -> acc
cap: TTFT 是“第一个 token 之前发生的一切”，包括排队；TPOT 是“之后每个 token 为什么慢”。先按阶段拆开，再谈优化。
:::

## 每一层唯一的决策者

| 层 | 负责 | 不应该负责 |
|---|---|---|
| 网关（Traefik） | TLS、认证、限流、超时 | 理解 prompt、选 GPU worker |
| Global Router | 模型选择、池与 P/D 拓扑、业务策略 | 重复做 worker 级的 KV-aware 选择 |
| Worker 级路由（Dynamo） | 发现、资格、按排队和 KV 局部性选 worker | 替上层决定跨模型策略 |
| 引擎（vLLM） | 调度、批处理、KV、kernel | 决定全局流量分配 |
| 发布（Argo CD / Rollouts） | 期望状态、版本推进、分析 | 不经协调直接改请求级权重 |
| 推理平台控制器 | 推理就绪、benchmark 门禁、drain、优化器 | 和上面任何一方争同一个字段 |

一个请求在每一层只能有一个最终决策者。如果网关层已经选定了具体 worker，worker 级路由就不能再选一次。

## 建设顺序

先能跑，再能解释，再能恢复，最后才自治：可靠基线 → 可观测（统一的 request / worker revision / policy version）→ 多池路由 → 安全运营（drain、canary、回滚）→ worker 优化 → 发现与规划 → 自适应路由 → 离线 RL。不要在观测和回滚还不成熟时先上学习。

## 和练习题的对应关系

| 题目 | 复刻了什么 | 源码 |
|---|---|---|
| A1 Filter → Score → Pick | worker 级路由的三段式 | [[dynamo:lib/router/scheduler/src/filter.rs@WorkerEligibilityError|filter.rs]] |
| A2 KV-aware 成本 | Dynamo 的 logit 与 softmax 选择 | [[dynamo:lib/router/scheduler/src/selector/reference.rs@DefaultWorkerScorer.worker_logit|reference.rs]] |
| A3 会话软亲和 | TTL 绑定、lease、版本 | [[dynamo:lib/router/session-affinity/src/lib.rs|session-affinity]] |
| B1 准入账本 | 预约、租约、epoch | [[dynamo:lib/router/slot-tracker/src/booking.rs|booking.rs]] |
| B2 一步调度 | vLLM v1 的 token 预算调度 | [[vllm:vllm/v1/core/sched/scheduler.py@Scheduler.schedule|scheduler.py]] |
| B3 分位数预留 | 按输出长度分位数做 KV 准入 | lab 实测 |
| B4 配置可行性 | 启动校验与 KV 容量 | [[vllm:vllm/v1/core/kv_cache_utils.py@check_enough_kv_cache_memory|kv_cache_utils.py]] |
| C1 时间线与 goodput | 请求级指标与口径 | [[vllm:vllm/v1/metrics/stats.py@RequestStateStats|stats.py]] |
| C2 容量规划 | Little's Law、N+1、P/D | — |
| C3 成本杠杆 | cost per good、投机解码 | [[vllm:vllm/v1/spec_decode/metrics.py@SpecDecodingLogging|metrics.py]] |
| D1 诊断 | 症状 → 假设矩阵 | — |
| D2 配置选择 | 约束 + Pareto | — |
| D3 drain | 状态机 + 栅栏 | — |
| D4 canary | Argo 的 metric 评估 | [[argo:analysis/analysis.go@assessMetricStatus|analysis.go]] |
| E1 数据闸门 | experience → 可信数据集 | lab `evolve/data` |
| E2 离线评估 | IPS / SNIPS / DR / ESS | lab `evolve/learn/ope.py` |
