lede: 路由层和引擎层各自在管理同一种稀缺资源——KV cache。这一页讲清楚路由的演进、Dynamo 的成本函数，以及 vLLM 引擎内部每一步怎么分配 token 和块。
# 路由与引擎：围绕 KV 的两层调度

## 问题在哪

| 事实 | 后果 |
|---|---|
| round robin 均衡的是请求数，不是 token 数 | 一台 worker 拿到几个 6K 的 prompt 就排满了 |
| 前缀命中只在持有缓存的 worker 上发生 | 随机路由让 70% 共享前缀的 workload 每次都重算 |
| 追逐缓存会制造热点 | 所有请求挤到“缓存最热”的那台 |
| 引擎在 KV 不够时抢占并重算 | 过载时越抢越慢的正反馈 |

## 路由的演进阶梯

先建立可复现的基线，再一层层加信息：

| 阶段 | 加入的信息 | 常见陷阱 |
|---|---|---|
| Round robin / least loaded | 无 / 在途数 | 请求数 ≠ 工作量 |
| Power of two | 两个随机候选里取较空的 | 状态读取少，但不懂缓存 |
| Workload-aware | ISL、任务、profile | 输出长度到达时未知 |
| KV-aware | 前缀 overlap、局部性 | 只追命中会造成热点 |
| Cost-aware | 统一单位的成本 | 各项量级不一致时某项完全失效 |
| Contextual bandit | 在验证过的 profile 之间选 | 需要带 propensity 的探索日志 |
| Offline RL | 跨请求的长期影响 | 数据、OPE、安全边界都成熟之后 |

lab 的教训：手写的 cost model 在共享 GPU 上输给了 round robin（TTFT p99 1.55 s 对 0.86 s），因为它的干扰项把 prefill 和 decode 自动分到了两台其实共享同一张卡的 worker 上；模拟器里扫权重还发现，cache 收益按“省下的 prefill 毫秒”计价，被以秒计的 decode 项淹没，权重怎么调都不起作用。Dynamo 把所有项统一换算成 **KV 块**，避免了这个问题。

### Dynamo 的 worker 成本

::: flow 一个 worker 的 logit（单位：块）
cfg cw=200 rh=100 nw=166
n raw 0 0 "原始 prefill 块" "(积压 + isl) / bs" k=acc
n cr 1 0 "overlap credit" "命中块 × 衰减" k=teal
n pf 2 0 "prefill 成本" "scale × max(0, 差)" k=vio
n dec 2 1 "decode 块" "命中不减少它" k=warn
n lg 3 0.5 "logit" "最小者胜或 softmax" k=pass
e raw -> cr dash
e cr -> pf
e pf -> lg
e dec -> lg
cap: 衰减系数 = 1 / (1 + decay × 超出最闲 worker 的 prefill 积压 / 本请求块数)。缓存热但排长队的 worker，它的命中越来越不值钱。见 [[dynamo:lib/router/scheduler/src/selector/reference.rs@DefaultWorkerScorer.worker_logit|worker_logit]]。
:::

::: callout analogy 打车软件派单
派单不只看“哪辆车离你最近”（缓存命中），还看那辆车后面已经排了几单（prefill 积压）。最近的车排了十单，派给稍远但空着的车更快。司机多的时候，系统还会在差不多好的几辆车之间随机派（softmax 温度），免得同一时刻所有乘客都被派给同一辆“最好”的车。
:::

## 引擎内部：一步调度

vLLM v1 没有 prefill / decode 阶段，只有“每个请求还差多少 token”和一个每步的 token 预算：

::: flow 一步里发生的事
cfg cw=200 rh=100 nw=166
n b 0 0.5 "token 预算" "max_num_batched_tokens" k=dark
n r 1 0 "RUNNING" "先服务已在跑的" k=acc
n p 2 0 "KV 不够？" "抢占最后加入的" k=todo
n w 1 1 "WAITING" "本步无抢占才接纳" k=vio
n c 2 1 "上限" "序列数 · 长 prefill" k=warn
e b -> r
e r -> p
e b -> w dash
e w -> c
cap: 对照 [[vllm:vllm/v1/core/sched/scheduler.py@Scheduler.schedule|Scheduler.schedule]]。被抢占的请求清零进度、回到 waiting 队首，之后重新 prefill（prompt + 已生成的部分）。
:::

### 参数按作用层理解

| 层 | 参数 | 影响 | 代价 |
|---|---|---|---|
| 每步调度 | `max_num_batched_tokens`、`max_num_seqs` | 每步工作量、decode batch | TTFT / TPOT / KV 压力 |
| prefill 公平 | chunked prefill、`long_prefill_token_threshold` | 长 prompt 对 decode 的干扰 | 长 prompt 自己的 TTFT |
| KV | `kv-cache-memory-bytes` / `gpu-memory-utilization`、`max_model_len`、KV dtype | 并发容量、抢占 | 显存、质量 |
| 执行 | TP、量化、CUDA graph / compile | 单卡效率 | 启动时间、兼容性 |

参数名和默认值随版本变化，以你 pin 的版本的 `vllm serve --help` 为准。lab 的 vLLM 0.34 上，冷启动 155 秒，其中 CUDA graph 捕获 61 秒、权重加载 3.7 秒。

## 和练习题的对应关系

| 题目 | 复刻了什么 | 源码 |
|---|---|---|
| A1 | 过滤、打分、选择 | [[dynamo:lib/router/scheduler/src/filter.rs@WorkerEligibilityError|WorkerEligibilityError]] |
| A2 | 链式哈希、logit、softmax | [[vllm:vllm/v1/core/kv_cache_utils.py@hash_block_tokens|hash_block_tokens]] · [[dynamo:lib/router/worker-selection/src/reference_picker.rs@softmax_sample_index|softmax_sample_index]] |
| A3 | 会话绑定 | [[dynamo:lib/router/session-affinity/src/lib.rs|session-affinity]] |
| B1 | 预约账本 | [[dynamo:lib/router/slot-tracker/src/booking.rs|booking.rs]] |
| B2 | 一步调度与抢占 | [[vllm:vllm/v1/core/sched/scheduler.py@Scheduler.schedule|Scheduler.schedule]] |
| B3 | 分位数预留 | lab E7 |
| B4 | 配置校验、KV 容量 | [[vllm:vllm/config/scheduler.py@SchedulerConfig._verify_args|_verify_args]] |
