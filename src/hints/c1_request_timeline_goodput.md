lede: 从一个请求的五个时间戳算出排队、prefill、TTFT、decode、TPOT，再用一个明确选定的分母算 goodput。口径写错，故障期间的仪表盘也会显示一切正常。
# C1 · 请求时间线：延迟分解、goodput 口径、截断检测

## 题面速览

- **在系统中的位置**：vLLM 给每个请求记录 arrival、queued、scheduled、first token、last token 等时间戳，并据此算出 queue / prefill / decode / inference 时间（[[vllm:vllm/v1/metrics/stats.py@RequestStateStats|RequestStateStats]]、[[vllm:vllm/v1/metrics/stats.py@IterationStats.update_from_finished_request|update_from_finished_request]]）。SLO 仪表盘、容量规划和 canary 门禁都建立在这几个数字上。
- **你要实现**：`breakdown`、`is_good`、`goodput_ratio`、`percentile`、`summarize`。`FINISHED_OK` 已经给出。
- **难点在这几条规则**：
  1. TTFT 从**到达**算起（包含排队），prefill 从**被调度**算起。
  2. TPOT = decode 时间 / (输出 token 数 − 1)；只有 1 个 token 时没有 TPOT。
  3. HTTP 成功但 `finish_reason` 不是 stop / length，是被截断的流，不算 good。
  4. goodput 的分母必须明确：offered、admitted、completed 三选一。
  5. 百分位用最近秩法，结果是真实出现过的值。

**验收要点**：分解各项 · 单 token 无 TPOT 且缺失字段为 None · 时间倒退报错 · good 的判定规则 · 三种分母 · 最近秩百分位 · 汇总里的截断计数和 goodput 速率

## 直觉与类比

::: callout analogy 外卖订单的时间线
下单（arrival）→ 商家接单（scheduled）→ 第一道菜出锅（first token）→ 最后一道菜出锅（last token）。顾客感受到的“多久开始有东西吃”是从下单算起的，不是从接单算起；“上菜节奏”看的是相邻两道菜的间隔，所以只有一道菜时谈不上节奏。骑手显示“已送达”，但袋子里少了一半的菜（被截断的流），这一单不能算好评。至于好评率，分母是“所有下单的人”，还是“接了单的”，还是“送到的”，三个数字回答的是三个不同的问题。
:::

## 图解：五个时间戳，六个指标

::: flow 一个请求的时间线
cfg cw=190 rh=100 nw=150
n a 0 0 "arrival" "进入 router" k=dark
n s 1 0 "scheduled" "进入引擎批次" k=acc
n f 2 0 "first_token" "第一个 token" k=teal
n l 3 0 "last_token" "最后一个 token" k=pass
n q 0.5 1 "queue" "s − a" k=warn
n p 1.5 1 "prefill" "f − s" k=vio
n dec 2.5 1 "decode / (n−1)" "= TPOT" k=vio
e a -> s
e s -> f
e f -> l
cap: TTFT = queue + prefill，是用户看到的；只看引擎内的 prefill 时间会漏掉排队。lab 的 S4 实验里，无界队列让 TTFT p99 到了 23 秒，而 prefill 本身只有几十毫秒。
:::

## 逐步演示

::: steps 6 个请求，SLO：TTFT ≤ 1 s，TPOT ≤ 50 ms
::: flow
cfg cw=150 rh=84 nw=120
n r0 0 0 "r0" "ok · stop" k=pass
n r1 1 0 "r1" "ok · stop" k=pass
n r2 2 0 "r2" "排队 1.4 s" k=warn
n r3 3 0 "r3" "abort" k=todo
n r4 4 0 "r4" "rejected" k=ghost
n r5 5 0 "r5" "error" k=todo
:::
--- step 分解 r0 {hl=r0}
arrival 0，scheduled 0.1，first 0.3，last 2.3，101 个 token：queue 0.1，prefill 0.2，TTFT 0.3，decode 2.0，TPOT 0.02。good。
--- step 逐个判定 {hl=r1,r2,r3}
r1 TTFT 0.25，good。r2 排队 1.4 秒，TTFT 1.6，不 good。r3 HTTP 成功但 `finish_reason = "abort"`，截断，不 good。
--- step 三种分母 {hl=r4,r5}
good = 2。offered：2/6 = 0.333；admitted（去掉 rejected）：2/5 = 0.4；completed（只看 status ok）：2/4 = 0.5。同一批请求，三个数字。
--- step 汇总
`ttft_p50 = 0.3`，`ttft_p99 = 1.6`，`goodput_rps = 2 / 5.6 = 0.357`，`truncated = 1`。
:::

## 易错点

- **TTFT 从 scheduled 算起。** 排队完全消失在指标里，过载时仪表盘依然好看。
- **TPOT 除以 n 而不是 n − 1。** 第一个 token 的时间属于 TTFT；除以 n 会系统性低估 TPOT。
- **只看 HTTP 状态码。** lab 的 S7 实验里，默认的 pod 删除产生了 20 个 HTTP 200 但被截断的回答，状态码全部正常。`test_is_good_rules`、`test_summarize_counts_truncations_and_goodput_rate`。
- **默认用 completed 当分母。** 被拒绝的请求从分母里消失，限流“免费”提升了 goodput 比率。`test_denominators_answer_different_questions`。
- **混用时钟。** router 的墙钟和引擎的单调时钟相减会出现负数；要报错，不要默默平均进去。`test_backwards_timestamps_raise`。
- **百分位插值。** 插值出来的 p99 可能是任何请求都没经历过的值；样本少时还要同时报告 n。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
breakdown(dict(arrival=0.0, scheduled=0.1, first_token=0.3, last_token=2.3, num_output_tokens=101))
# queue 0.1, prefill 0.2, ttft 0.3, decode 2.0, tpot 0.02, e2e 2.3
goodput_ratio(rs, SLO, "offered")      # 0.333
goodput_ratio(rs, SLO, "admitted")     # 0.4
goodput_ratio(rs, SLO, "completed")    # 0.5
percentile(list(range(1, 101)), 99)    # 99
```

#### 关键问题

1. 为什么 SLO 用 TTFT 而不是 prefill 时间？
2. 三种分母分别回答什么问题？
3. 为什么截断的流比 5xx 更危险？
4. 100 个样本的 p99 和 50 个样本的 p99 有什么区别？
:::

::: hint 2 思路与常见坑
- `breakdown`：先把非 None 的时间戳按顺序检查单调性；写一个 `d(x, y)` 小函数，任何一端为 None 就返回 None。
- `is_good`：status、finish_reason、TTFT、TPOT 依次检查。
- `goodput_ratio`：按分母筛选人群，空则 0.0。
- `percentile`：排序，取第 `max(1, ceil(p/100·n))` 个（1 起）。
- `summarize`：只在 status ok 的请求里算 TTFT 和 TPOT 分位；时间跨度用 `last_token`，没有就用 `arrival`。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 用户从发出请求开始等；排队是过载最先出现、也最大的那一段延迟。只看 prefill，过载期间指标几乎不变。
2. offered：所有到达的用户里有多少得到了满意的服务（SLO 仪表盘应该用这个）。admitted：被接纳的请求里有多少满意（衡量引擎本身）。completed：完成的请求里有多少满意（会掩盖拒绝和失败，只适合做诊断）。
3. 5xx 会被重试、被告警；截断的流状态码是 200，客户端以为成功了，用户拿到半个答案。必须靠 `finish_reason` 或 token 数去发现。
4. 最近秩法下，100 个样本的 p99 是倒数第二个值，50 个样本的 p99 就是最大值。样本少时 p99 极不稳定，canary 门禁里有最小样本数（D4）就是这个原因。
:::
:::

## 参考解

::: solution solutions/c1_request_timeline_goodput.py
{{code: solutions/c1_request_timeline_goodput.py}}
:::

## 面试官追问 & 对照源码

- **“router 看到的 TTFT 和引擎看到的为什么不一样？”** router 从收到请求开始算，包含 router 排队和网络；引擎从进入自己的队列开始算。分阶段的 span（gateway → router → worker queue → prefill → decode）才能定位延迟落在哪一层。
- **“goodput 应该按请求数还是 token 数？”** 按请求数衡量用户体验；按 token 数衡量吞吐价值。长请求多的 workload 两者差别很大，仪表盘上要标明。
- **“ITL 和 TPOT 是一回事吗？”** TPOT 是平均间隔；ITL 是每个间隔的分布，ITL 的尾部（一次长 prefill 插进批次造成的卡顿）在 TPOT 平均值里看不出来。vLLM 分别导出两者。
- 对照：[[vllm:vllm/v1/metrics/stats.py@FinishedRequestStats|FinishedRequestStats]] 里的 queued / prefill / decode / inference 时间。
