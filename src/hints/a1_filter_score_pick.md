lede: 路由的第一原则写成代码：先用硬约束圈出可行集，再只在可行集里打分，最后确定性地选一个，并为每个被拒的 worker 留下原因。
# A1 · Filter → Score → Pick：可行集、拒绝原因、过期遥测

## 题面速览

- **在系统中的位置**：每个请求进入 worker 级路由时调用一次。Dynamo 把这一步拆成过滤和打分两段，过滤失败的原因是一个枚举（[[dynamo:lib/router/scheduler/src/filter.rs@WorkerEligibilityError|WorkerEligibilityError]]）；llm-d 的 EPP 叫 filter / scorer / picker，结构一样。
- **你要实现**：`select(request, workers, weights, max_age_s, stale_penalty_ms)`。`Worker`、`Request`、`Weights`、`Decision` 已经给出。
- **难点在这几条规则**：
  1. 硬约束按固定顺序检查：`unhealthy` → `model` → `tenant` → `kv`，记录**第一个**失败的原因。被拒的 worker 不打分。
  2. 分数是四项加权和；只有可行的 worker 有分数。
  3. 遥测过期（`now - observed_at > max_age_s`）不剔除，加 `stale_penalty_ms` 并记进 `stale`。
  4. 平局取 `worker_id` 字典序最小的，结果与输入顺序无关。
  5. 负权重、负 `max_age_s`、重复 id 抛 `ValueError`。

**验收要点**：最低分胜出 · KV 不够的便宜 worker 永远不被选 · 拒绝原因的顺序 · 租户白名单 · 平局与顺序无关 · 权重改变选择 · 原文档例题的真实答案 · 过期惩罚但不剔除 · 恰好等于 max_age 不算过期 · 非法输入 · 随机 fleet 上从不选不可行 worker

## 直觉与类比

::: callout analogy 医院分诊台
分诊台先问能不能看：这个科室开着吗（healthy）、看这种病吗（model）、收你这类医保吗（tenant）、还有床位吗（KV）。任何一个“不”都直接排除，哪怕那个科室现在一个人都没排队。剩下能看的科室，再比排队时间、检查时间、路程（四个成本）。如果某个科室的排队屏已经两分钟没刷新（遥测过期），你不会把它划掉，但会默认它“可能更挤”，除非实在没别的选择。
:::

## 图解：三段式决策

::: flow 硬约束 → 成本 → 选择
cfg cw=220 rh=100 nw=160
n req 0 0 "请求" "model · KV · tenant" k=dark
n flt 1 0 "Filter" "健康→模型→租户→KV" k=warn
n sc 2 0 "Score" "q·queue + p·prefill …" k=acc
n pk 3 0 "Pick" "(score, id) 最小" k=pass
n rej 1 1 "rejected" "id → 第一个失败原因" k=todo
n stale 2 1 "stale" "+penalty，不剔除" k=vio
e req -> flt
e flt -> sc "可行集"
e sc -> pk
e flt -> rej
e sc -> stale dash
cap: 不变量：`scores` 和 `rejected` 的 key 互不相交、合起来正好是全部 worker。被拒的 worker 不可能因为“分数低”而被选中，这就是不把约束写成大罚分的原因。对照 lab 路由的 `Decider.filter`。
:::

## 逐步演示

::: steps 5 台 worker，请求 16 个 KV block，now = 10.0，max_age = 2 s
::: flow
cfg cw=150 rh=84 nw=124
n w0 0 0 "w0" "queue 120" k=acc
n w1 1 0 "w1" "KV 8" k=acc
n w2 2 0 "w2" "unhealthy" k=acc
n w3 3 0 "w3" "看到于 6.0" k=acc
n w4 4 0 "w4" "queue 60" k=acc
n d 2 1 "Decision" "" k=pass
e w0:b -> d:l dash
e w4:b -> d:r dash
e w3:b -> d:t dash
:::
--- step 过滤 {hl=w1,w2}
`w1` 只有 8 个空闲 block，记 `kv`；`w2` 不健康，记 `unhealthy`。`w1` 的排队只有 5 ms，是最“便宜”的一台，但它进不了可行集。
--- step 打分 {hl=w0,w4}
权重全为 1，prefill 30、decode 12：`w0 = 120 + 30 + 12 = 162`，`w4 = 60 + 30 + 12 = 102`。
--- step 过期惩罚 {hl=w3}
`w3` 的数字是 4 秒前的（6.0），超过 2 秒：`20 + 30 + 12 + 1000 = 1062`，记进 `stale`。它的排队数字看起来最好，但那是 4 秒前的世界。
--- step 选择 {hl=d,w4}
`Decision(worker_id='w4', scores={'w0': 162, 'w3': 1062, 'w4': 102}, rejected={'w1': 'kv', 'w2': 'unhealthy'}, stale=['w3'])`。
:::

## 易错点

- **把硬约束写成大罚分。** `score += 1e9 if kv不足` 在大多数时候等价，但只要另一项的权重和量级够大，不可行的 worker 就会胜出，而且日志里看不出原因。`test_cheap_worker_without_kv_is_never_chosen` 和随机 fleet 测试会抓到。
- **记录了所有失败原因或最后一个。** 题目要求第一个，按固定顺序。`test_rejection_reason_follows_fixed_order`。
- **过期就剔除。** 指标管道慢一点，整个池子就“没有可用 worker”，变成一次全站故障。`test_stale_worker_is_penalised_not_dropped`。
- **用 `>=` 判断过期。** 恰好等于 `max_age_s` 不算过期。
- **平局依赖输入顺序。** `min(scores)` 在平局时返回第一个出现的，打乱输入顺序结果就变。用 `(score, id)`。
- **相信原文档的算例。** 原练习文档 Drill 02 声称“延迟权重下选 A（12.1 vs 14.2）”，实际算出来 A = 12.4、B = 11.8，两种权重都选 B。`test_source_handbook_example_actually_picks_b_twice` 把它固定下来：数字要跑出来，不要抄。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
ws = [Worker("w0", frozenset({"qwen3"}), True, 40, queue_ms=120, prefill_ms=30, decode_ms=12, observed_at=9.8),
      Worker("w1", frozenset({"qwen3"}), True, 8, queue_ms=5, prefill_ms=30, decode_ms=12, observed_at=9.9),
      Worker("w2", frozenset({"qwen3"}), False, 90, observed_at=9.9),
      Worker("w3", frozenset({"qwen3"}), True, 64, queue_ms=20, prefill_ms=30, decode_ms=12, observed_at=6.0),
      Worker("w4", frozenset({"qwen3"}), True, 64, queue_ms=60, prefill_ms=30, decode_ms=12, observed_at=9.7)]
select(Request("qwen3", 16, now=10.0), ws, Weights())
# Decision(worker_id='w4', scores={'w0': 162.0, 'w3': 1062.0, 'w4': 102.0},
#          rejected={'w1': 'kv', 'w2': 'unhealthy'}, stale=['w3'])
```

#### 关键问题

1. 为什么不可行的 worker 不能参与打分，哪怕加一个很大的罚分？
2. 遥测过期时，为什么“剔除”和“照常使用”都不对？
3. 怎样让平局的结果与输入顺序无关？
4. 什么样的输入应该直接报错，而不是返回 `None`？
:::

::: hint 2 思路与常见坑
- 先校验：权重非负、`max_age_s` 非负、id 不重复。
- 遍历 worker：按顺序检查四个约束，第一个失败就写进 `rejected` 并 `continue`。
- 可行的算加权和；`now - observed_at > max_age_s` 时加罚分并记进 `stale`。
- `scores` 非空时用 `min(scores.items(), key=lambda kv: (kv[1], kv[0]))`。
- `stale` 排序后返回。
- 坑：`Weights` 是位置参数构造的，`Weights(0.4, 0.3, 0.2, 0.1)` 依次是 queue、prefill、decode、transfer。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 罚分和其他项在同一个数轴上，总有一组权重和负载让它被抵消；而且它把“不能”和“贵”混在一起，事后没法回答“为什么没有可用 worker”。Dynamo 的过滤结果是一个错误枚举，不是一个分数。
2. 剔除：指标管道一卡，所有 worker 同时过期，路由层自己制造了全站故障。照常使用：数字可能是满载之前的，所有请求都涌向一台“看起来很闲”的 worker（羊群效应）。折中是保守处理：仍然可选，但输给任何有新鲜数字的 worker。
3. 用 `(score, worker_id)` 作为比较键。Dynamo 在平局时均匀随机，并在需要重放时给 RNG 固定种子，两种做法都能复现，只是取舍不同。
4. 配置错误（负权重、重复 id）是调用方的 bug，静默返回会让错误配置上线；“没有可行 worker”是正常的运行时状态，返回 `None` 交给排队或拒绝逻辑。
:::
:::

## 参考解

::: solution solutions/a1_filter_score_pick.py
{{code: solutions/a1_filter_score_pick.py}}
:::

## 面试官追问 & 对照源码

- **“权重谁来定？”** 不同 workload 的价值函数不同（`test_weights_change_the_choice`）：交互请求重 queue 和 prefill，批处理重 decode 效率。生产上用几套验证过的 profile 切换，或者让 contextual bandit 在 profile 之间选（E2 的离线评估），而不是让学习策略直接输出 worker id，这样硬约束永远在学习之前生效。
- **“过期遥测的阈值多少合适？”** 和刷新周期绑定：lab 的 router 每秒抓一次引擎指标，阈值取 2 个周期。更好的做法是让罚分随年龄增长，或者用 router 自己的在途计数（它永远是新鲜的）修正过期的引擎数字。
- **“多个 router 副本怎么办？”** 每个副本看到的状态不同，同一瞬间可能都选中同一台“最空”的 worker。Dynamo 用带温度的 softmax 采样打散（A2），并在副本之间同步预约（B1 的账本）。
- 对照：[[dynamo:lib/router/scheduler/src/filter.rs@WorkerEligibilityError|Dynamo 的拒绝原因枚举]] · [[dynamo:lib/router/worker-selection/src/reference_picker.rs@DefaultWorkerPicker|DefaultWorkerPicker（平局随机、可设种子）]]。
