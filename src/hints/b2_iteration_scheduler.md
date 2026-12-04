lede: vLLM v1 的调度器没有“prefill 阶段”和“decode 阶段”，只有一个 token 预算和“每个请求还差多少 token”；这一题按固定版本的源码规则写出完整的一步，包括 KV 不够时的抢占。
# B2 · vLLM v1 调度一步：running 优先、长 prefill 上限、chunked prefill、抢占

## 题面速览

- **在系统中的位置**：引擎每一步调用一次 [[vllm:vllm/v1/core/sched/scheduler.py@Scheduler.schedule|Scheduler.schedule]]，决定这一步给哪些请求算多少 token。decode 就是“差 1 个 token”的请求，prefill 是“差很多”的请求。
- **你要实现**：`schedule(state, token_budget, max_num_seqs, long_prefill_threshold, chunked_prefill)`。`Req`、`KVPool`、`State`、`StepOut`、`advance`（模拟 GPU 执行一步）已经给出。
- **难点在这几条规则**：
  1. 先排 RUNNING：每个请求要 `num_tokens − num_computed` 个，受长 prefill 上限和剩余预算截断。
  2. KV 不够时抢占 `running` 的**最后一个**，清零它的进度，放回 `waiting` **最前面**；抢到自己就停止整个 RUNNING 阶段。
  3. 这一步只要发生过抢占，就**不再接纳** waiting 里的新请求。
  4. WAITING 阶段受 `max_num_seqs` 限制；不开 chunked prefill 时放不下整个 prompt 就跳过它，但它保留原来的位置；KV 不够就停，不为新请求抢占。
  5. 最后把每个被调度请求的 `num_computed` 加上分到的 token 数。

**验收要点**：running decode 先于新 prefill · chunked prefill 跨步继续 · 长 prefill 上限让出预算 · 不分块时跳过放不下的 prompt 且保序 · max_num_seqs 限制接纳 · 预算不超 · KV 不足抢占最新者并阻止接纳 · 抢到自己时停止 · waiting 头部阻塞不抢占 · 3000 步随机模拟里预算、并发、KV 都不超且全部完成

## 直觉与类比

::: callout analogy 只有一个灶台的厨房
每一轮灶台只有固定火力（token 预算）。先照顾锅里已经在煮的菜，每道只要再翻一下（decode 1 token）；剩下的火力再拿来处理新点的菜，大菜可以分几轮慢慢做（chunked prefill），但一轮最多给它固定份额（long prefill 上限），免得把所有火力都占了让锅里的菜糊掉。锅不够了（KV 不够），就把最后放上去的那锅倒掉、回头重做（抢占 = 重算），因为它投入最少。刚倒掉一锅的这一轮，不会再接新单。
:::

## 图解：一步里的两个阶段

::: flow schedule() 的两段
cfg cw=200 rh=104 nw=166
n bud 0 0.5 "token 预算" "max_num_batched_tokens" k=dark
n run 1 0 "RUNNING 阶段" "按顺序，各取所差" k=acc
n kv 2 0 "allocate_slots" "不够就抢占最后一个" k=warn
n wait 1 1 "WAITING 阶段" "仅当本步无抢占" k=vio
n adm 2 1 "接纳新请求" "max_num_seqs，KV 不够即停" k=teal
n out 3 0.5 "StepOut" "scheduled · preempted" k=pass
e bud -> run
e run -> kv
e bud -> wait dash
e wait -> adm
e kv -> out
e adm -> out
cap: 抢占在 RUNNING 阶段发生，被抢占的请求回到 waiting 队首；新请求只在 WAITING 阶段、且本步没有抢占时进入。对照 [[vllm:vllm/v1/core/sched/scheduler.py#L261-L303|抢占循环]] 和 [[vllm:vllm/v1/core/sched/scheduler.py#L447-L467|waiting 里的长 prefill 与非分块判断]]。
:::

## 逐步演示

::: steps 预算 512，长 prefill 上限 256；两个 decode，waiting 里一个 5000 token 和一个 40 token 的 prompt
::: flow
cfg cw=160 rh=84 nw=130
n d1 0 0 "d1" "decode" k=acc
n d2 1 0 "d2" "decode" k=acc
n long 2 0 "long" "5000 token" k=vio
n short 3 0 "short" "40 token" k=teal
:::
--- step 第 1 步：RUNNING {hl=d1,d2}
`d1`、`d2` 各差 1 个 token：各拿 1，预算剩 510。
--- step 第 1 步：WAITING {hl=long,short}
`long` 差 5000，上限截到 256；`short` 拿 40。`scheduled = {d1: 1, d2: 1, long: 256, short: 40}`，waiting 清空。没有上限的话 `long` 会拿走全部 510，`short` 要等下一步。
--- step 第 2 步 {hl=long}
`long` 已经在 running 里，又拿 256（d1、d2 在这一步前产出了 token，所以也各拿 1，示例里省略）。5000 token 的 prompt 大约 20 步才算完，期间其他请求的 decode 照常进行。
:::

::: steps KV 只有 4 个 block（每块 16 token），a、b、c 各持有 1 块，各差 1 个 token 且都要第 2 块
::: flow
cfg cw=160 rh=84 nw=130
n a 0 0 "a" "需第 2 块" k=acc
n b 1 0 "b" "需第 2 块" k=acc
n c 2 0 "c" "最后加入" k=todo
n new 3 0 "new" "waiting" k=ghost
:::
--- step a 拿到最后一个空闲块 {hl=a}
空闲 1 块，`a` 分到。
--- step b 分配失败，抢占 c {hl=b,c}
`running.pop()` 弹出 `c`：释放它的 1 块，`num_computed = 0`，放到 waiting 最前面。`b` 再分配成功。
--- step 本步不接纳新请求 {hl=new}
发生过抢占，跳过 WAITING 阶段。结果：`scheduled = {a: 1, b: 1}`，`preempted = ['c']`，waiting = `['c', 'new']`，空闲块 0。
:::

## 易错点

- **先接纳新请求再处理 running。** 已经在生成的请求会被饿死，TPOT 突然变差。`test_running_decodes_get_budget_before_new_prefills`。
- **抢占最早的请求。** FCFS 抢占最后加入的那个：它投入最少，重算浪费最少。`test_kv_shortage_preempts_newest_running_and_blocks_waiting`。
- **被抢占的请求放到 waiting 末尾。** 它会排到后来者后面，可能被反复饿死；源码用 `prepend_request`。
- **抢占后照常接纳新请求。** 刚因为 KV 不够赶走一个，又把空出来的块给新请求：抖动。
- **不分块时遇到放不下的 prompt 就整体停住。** 源码是跳过它、继续看下一个，最后把跳过的放回原位。`test_non_chunked_skips_prompt_that_does_not_fit_and_keeps_its_place`。
- **为新请求抢占。** 新请求只能用空闲的块；源码里 waiting 阶段分配失败就 break。`test_waiting_head_of_line_stops_without_preemption`。
- **抢到自己时继续循环。** 自己已经被移出 running，继续给它分配会让 KV 账错乱。`test_self_preemption_stops_the_running_pass`。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
st = State([Req("d1", 101, 50, 100), Req("d2", 101, 50, 100)],
           [Req("long", 5000), Req("short", 40)], KVPool(1000, 16))
# (the given test helper also allocates the running requests' existing KV)
schedule(st, 512, 8, long_prefill_threshold=256).scheduled
# {'d1': 1, 'd2': 1, 'long': 256, 'short': 40}

# 4 blocks, a/b/c each hold 1 and need a 2nd:
out = schedule(st2, 100, 8)
out.scheduled, out.preempted        # ({'a': 1, 'b': 1}, ['c'])
[r.req_id for r in st2.waiting]     # ['c', 'new']
```

#### 关键问题

1. 为什么源码里没有“decode 优先”的代码，效果却是 decode 优先？
2. `long_prefill_threshold` 解决的是谁的问题？代价是谁的？
3. 为什么抢占的是 running 的最后一个？
4. 为什么发生抢占的这一步不接纳新请求？
5. `chunked_prefill=False` 时，`max_num_batched_tokens` 和 `max_model_len` 有什么关系？
:::

::: hint 2 思路与常见坑
- RUNNING：`i = 0`，`while i < len(running) and budget > 0`：
  1. 算 `n`，套上长 prefill 上限，再 `min(n, budget)`；`n == 0` 就 `i += 1; continue`。
  2. `while not kv.allocate(r, r.num_computed + n)`：`victim = running.pop()`，释放、清零、`num_preemptions += 1`、`waiting.insert(0, victim)`、记录；`victim is r` 时设标志并 break。
  3. 有标志就退出 RUNNING 阶段；否则记录、扣预算、`i += 1`。
- WAITING（仅当 `not preempted`）：`while waiting and budget > 0 and len(running) < max_num_seqs`：看 `waiting[0]`；不分块且放不下就弹出到 `skipped` 并继续；分配失败就 break；成功就移到 running 末尾并记录。最后 `waiting[0:0] = skipped`。
- 收尾：对 `scheduled` 里每个请求 `num_computed += n`。注意被抢占的请求不在 running 里，也不在 scheduled 里。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. RUNNING 阶段先拿预算，而 running 里的 decode 请求每个只差 1 个 token；先服务 running 就等于先服务 decode。源码注释明确说没有分阶段，只有“让 num_computed 追上 num_tokens”。
2. 解决的是其他请求的问题：一个 30K token 的 prompt 不能一步拿走全部预算、让同批的 decode 卡住一整步（ITL 尖刺）。代价是这个长 prompt 自己的 TTFT 变长，它要更多步才算完。
3. 它最后加入、投入的计算最少；被抢占的请求要从头重算（recompute，不是换出到 CPU），抢最新的浪费最少。PRIORITY 策略下源码改为抢优先级最低的。
4. 抢占说明 KV 已经不够了；同一步再接纳新请求，等于把刚腾出来的块交给新人，下一步大概率又要抢占，形成抖动。
5. 不分块时一个 prompt 必须一步算完，所以有效的最大长度变成 `max_num_batched_tokens`。vLLM 在启动时直接拒绝 `max_num_batched_tokens < max_model_len` 且未开 chunked prefill 的配置（B4 会检查这一点）。
:::
:::

## 参考解

::: solution solutions/b2_iteration_scheduler.py
{{code: solutions/b2_iteration_scheduler.py}}
:::

## 面试官追问 & 对照源码

- **“前缀缓存在哪里起作用？”** 新请求进入 WAITING 阶段时先查已缓存的块（`get_computed_blocks`），`num_computed` 直接从命中的长度开始，本题省略了这一步。见 [[vllm:vllm/v1/core/sched/scheduler.py#L400-L405|waiting 阶段的缓存查询]]。
- **“抢占为什么是重算而不是换出？”** v1 默认把被抢占请求的 KV 丢掉，之后重新 prefill（prompt + 已生成的 token）。换出需要 CPU 内存和 PCIe 带宽；对短上下文，重算往往更便宜。lab 的 S2 实验里，过载时大约 500 次抢占形成了“越抢越慢”的正反馈。
- **“max_num_seqs 和 max_num_batched_tokens 怎么调？”** 前者限制一步里有多少条序列（decode batch 大小，影响 TPOT 和 KV 压力），后者限制一步的计算量（影响 prefill 吞吐和 ITL）。lab 的 E9 把 `max-num-seqs` 从 64 降到 48，在不变差的前提下通过了 canary 门禁。
- **“推测解码怎么融入？”** `num_tokens_with_spec` 把草稿 token 算进“差多少”，同一个预算机制就能给验证步分配 token，源码里 RUNNING 阶段的 `spec_token_ids` 分支就是这个。
- 对照：[[vllm:vllm/v1/core/sched/scheduler.py@Scheduler.schedule|Scheduler.schedule]] · [[vllm:vllm/config/scheduler.py@SchedulerConfig._verify_args|SchedulerConfig._verify_args]]。
