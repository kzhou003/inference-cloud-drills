lede: 在任何自动化去改 vLLM 参数之前，先用一组信号的组合说出瓶颈是什么、证据是哪几个数字；证据不够时，明确回答“不知道”。
# D1 · 证据驱动的瓶颈诊断

## 题面速览

- **在系统中的位置**：Worker Optimizer 的第一步（Telemetry → Anomaly → Root Cause → Candidate Config），也是 on-call 看仪表盘时脑子里那张“症状 → 假设”表。单个指标不够：TTFT 高，GPU 忙是容量问题，GPU 闲是主机侧问题。
- **你要实现**：`diagnose(signals)`。阈值 `TH`、动作表 `ACTIONS`、信号清单 `EXPECTED`、`Finding` 已经给出。
- **难点在这几条规则**：
  1. 8 条规则按固定优先级输出，可以同时命中多条。
  2. KV 压力任一信号即可触发；其他规则要求它读的信号**全部存在**才可能触发。
  3. 每个结论附上它用到的信号和值（证据）以及建议动作的副本。
  4. 什么都没命中时，返回 `insufficient_evidence`，并列出缺失的信号。

**验收要点**：排队 + GPU 忙 = 容量 · 排队 + GPU 闲 + CPU 忙 = 主机侧 · 缺 CPU 信号时不猜 · KV 压力优先且任一信号即可 · decode 侧区分 batch 与 launch · 高吞吐低 goodput = 过度并发 · 前缀局部性与负载不足 · 证据不足时列出缺失信号 · 动作是副本

## 直觉与类比

::: callout analogy 医生看化验单
发烧（TTFT 高）本身不是诊断。血常规显示白细胞高（GPU 忙）是一种病，白细胞正常但肝功能异常（CPU 忙、GPU 闲）是另一种病；没做肝功能检查时，好医生说“先去做检查”，而不是凭发烧就开抗生素。处方（动作）要写在诊断下面，诊断下面要写着是哪几项化验（证据）。
:::

## 图解：症状 → 联合信号 → 结论

::: flow TTFT 高时的两条分支
cfg cw=200 rh=96 nw=164
n sym 0 0.5 "TTFT 高" "queue_ms > 100" k=dark
n gpuh 1 0 "GPU ≥ 85%" "" k=warn
n gpul 1 1 "GPU < 85%" "" k=acc
n cap 2 0 "capacity" "扩容 / 准入 / 换池" k=todo
n host 2 1 "CPU ≥ 80%？" "有：host_or_api" k=vio
n ie 3 1 "insufficient" "没有 CPU 信号" k=ghost
e sym -> gpuh
e sym -> gpul
e gpuh -> cap
e gpul -> host
e host -> ie dash
cap: KV 压力（kv_usage ≥ 0.9 或抢占率 ≥ 5%）排在最前：KV 满时引擎在抢占和重算，同时表现为排队高、GPU 忙，但扩容救不了已经在抢占的 worker，提高并发更是火上浇油。
:::

## 逐步演示

::: steps 五组信号
::: flow
cfg cw=170 rh=84 nw=140
n s1 0 0 "q250 g0.93" "" k=acc
n s2 1 0 "q250 g0.40 c0.95" "" k=acc
n s3 2 0 "q250 g0.40" "" k=acc
n s4 3 0 "+kv 0.95" "" k=acc
n s5 4 0 "吞吐高 goodput低" "" k=acc
:::
--- step 排队 + GPU 忙 {hl=s1}
`[('capacity', ['queue_ms=250', 'gpu_util=0.93'])]`。
--- step 排队 + GPU 闲 + CPU 忙 {hl=s2}
`host_or_api`：请求卡在 GPU 之前，加 GPU 没用。
--- step 没有 CPU 信号 {hl=s3}
`insufficient_evidence`，证据是缺失的信号列表：`missing:cpu_util`、`missing:goodput_ratio`、`missing:kv_usage`……
--- step KV 压力 + 容量 {hl=s4}
`kv_pressure`（kv_usage=0.95、preemption_rate=0.12）排在 `capacity` 前面。
--- step 吞吐比基线高，goodput 只有 60%，超时 5% {hl=s5}
`over_concurrency`：系统在用尾延迟换吞吐，该做的是降低并发。
:::

## 易错点

- **单指标触发。** 只看 TTFT 就扩容，主机侧瓶颈时白加 GPU。`test_queue_with_idle_gpu_and_busy_cpu_is_host_side`。
- **信号缺失时默认为 0 或 False。** “没有 CPU 数据”被当成“CPU 不忙”，会得出错误的确定结论。`test_queue_with_idle_gpu_but_no_cpu_signal_is_not_guessed`。
- **KV 压力被容量规则盖住。** 它们经常一起出现，处理方式相反。`test_kv_pressure_takes_priority_and_either_signal_suffices`。
- **把高吞吐当健康。** 吞吐高、goodput 低是过度并发的典型信号。
- **证据里写不存在的信号。** KV 规则只引用实际存在的那个。
- **直接返回 `ACTIONS[cause]` 本身。** 调用方改了列表就改了全局表。`test_actions_are_copies`。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
diagnose({"queue_ms": 250, "gpu_util": 0.93})
# [Finding('capacity', ['queue_ms=250', 'gpu_util=0.93'], [...])]
diagnose({"kv_usage": 0.95, "preemption_rate": 0.12, "queue_ms": 250, "gpu_util": 0.93})
# kv_pressure, then capacity
diagnose({"queue_ms": 250, "gpu_util": 0.40})
# [Finding('insufficient_evidence', ['missing:cpu_util', 'missing:goodput_ratio', ...])]
```

#### 关键问题

1. 为什么 KV 压力要排在容量前面？
2. “GPU 利用率低”有哪几种完全不同的原因？
3. 自动化为什么需要“证据不足”这个输出？
:::

::: hint 2 思路与常见坑
- 写两个小函数：`have(*names)`（全部存在且不为 None）、`ev(*names)`（生成 `name=value` 列表）。
- 按 1 → 8 的顺序逐条判断，命中就 append `Finding(cause, ev(...), list(ACTIONS[cause]))`。
- 规则 1 单独处理：两个信号各自判断，证据只放存在的那几个。
- 最后 `out` 为空就构造 `insufficient_evidence`，缺失信号排序后加 `missing:` 前缀。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. KV 满会触发抢占和重算，重算本身占 GPU、增加排队，所以容量规则也会命中；但根因是并发和上下文超过了 KV 能承载的量，处理方向是收紧准入或降低 max_num_seqs，而“提高并发”这种容量直觉会让情况更糟。
2. 没有请求（供给不足）、请求卡在 GPU 之前（tokenizer、API server、调度空洞）、kernel launch 或同步开销大（SM 空转等 CPU）。三者的处理完全不同，所以必须配合排队、CPU、吞吐一起看。
3. 一个必须给出根因的系统，在证据不够时会给出一个错误的根因，然后照着它执行动作（改配置、重启），把一次可观测性问题变成一次事故。“先补齐信号”本身就是正确的下一步。
:::
:::

## 参考解

::: solution solutions/d1_bottleneck_diagnosis.py
{{code: solutions/d1_bottleneck_diagnosis.py}}
:::

## 面试官追问 & 对照源码

- **“规则阈值从哪来？”** 来自基线：同一个 Worker Revision 在固定 trace 下的正常范围。阈值应该随 revision 版本化，换模型或换 GPU 后重新标定。
- **“相关不等于因果，怎么验证？”** 诊断只产生假设；验证靠受控实验：在隔离的候选 worker 上改一个变量、用同一条 trace 重放（D2），看指标是否按假设变化。lab 的 E3 就是反例：cost model 的“干扰项”假设在共享 GPU 上不成立，A/B 才暴露出来。
- **“vLLM 里这些信号叫什么？”** 排队：`vllm:num_requests_waiting`、`vllm:request_queue_time_seconds`；KV：`vllm:kv_cache_usage_perc`、`vllm:num_preemptions_total`；前缀：`vllm:prefix_cache_hits_total / queries_total`。名称随版本变化，所以平台要维护一层稳定的语义指标契约，再映射到底层名称。
