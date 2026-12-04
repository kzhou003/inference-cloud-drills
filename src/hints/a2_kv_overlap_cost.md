lede: 复刻 Dynamo KV router 的成本函数：前缀命中折算成少做的 prefill，但折扣会随该 worker 的 prefill 积压衰减；最后用按区间归一化的 softmax 在候选间采样。
# A2 · KV-aware 成本：链式前缀哈希、衰减的 overlap credit、softmax 选择

## 题面速览

- **在系统中的位置**：Dynamo 的 KV router 对每个候选 worker 计算一个 logit（[[dynamo:lib/router/scheduler/src/selector/reference.rs@DefaultWorkerScorer.worker_logit|worker_logit]]），再由 picker 取最小值或做 softmax 采样（[[dynamo:lib/router/worker-selection/src/reference_picker.rs@softmax_sample_index|softmax_sample_index]]）。前缀身份用链式块哈希，和 vLLM 的 [[vllm:vllm/v1/core/kv_cache_utils.py@hash_block_tokens|hash_block_tokens]] 同构。
- **你要实现**：`block_hashes`、`overlap_blocks`、`worker_logit`、`softmax_probs`、`pick`、`select`。`stable_hash` 和三个数据类已经给出。
- **难点在这几条规则**：
  1. 只哈希**完整**的块；哈希 i 覆盖块 0..i；salt（租户）不同就永远不共享。
  2. overlap 是**最长前缀**，遇到第一个未命中就停。
  3. credit 按 `1 / (1 + decay · excess_blocks / request_blocks)` 衰减，`excess` 相对于候选中最小的 prefill 积压。
  4. prefill 成本 = `scale · max(0, (积压 + isl)/bs − credit)`；decode 成本不因命中而减少。
  5. softmax 先按区间归一化：`p ∝ exp(−(c − min) / ((max − min) · T))`；温度为 0 时退化为确定性的最小值。

**验收要点**：只哈希完整块 · 链式前缀身份 · salt 隔离租户 · overlap 遇缺即停 · 无衰减公式 · prefill 不为负 · 命中不减 decode · 衰减压低积压 worker 的 credit · 负载相同选命中、积压太多选冷的 · softmax 均匀与尺度无关 · 超大成本不溢出 · 温度为 0 报错 · 贪心平局与采样边界 · 采样频率等于概率

## 直觉与类比

::: callout analogy 带着半成品去哪家店
你要做一道菜（prefill），A 店已经帮你备好了一半的料（缓存命中），B 店什么都没有。如果两家店都不忙，当然去 A。但如果 A 店门口排了 40 个人在等备料（prefill 积压），那半份料省下的时间远不如排队浪费的多。Dynamo 的做法不是二选一，而是“店越忙，你那半份料越不值钱”：折扣随着 A 店比最闲那家多出来的排队量（按你这道菜的大小计）衰减。至于上菜之后吃多久（decode），备料再全也不会变短。
:::

## 图解：一个 worker 的 logit

::: flow worker_logit 的组成
cfg cw=196 rh=104 nw=170
n tok 0 0 "请求 tokens" "isl = 256，bs = 16" k=dark
n hash 1 0 "block_hashes" "链式，只取满块" k=acc
n ov 2 0 "overlap" "最长前缀命中" k=teal
n dec 3 0 "decay" "1/(1+d·excess/req)" k=warn
n pre 3 1 "prefill 成本" "max(0, raw − credit)" k=vio
n logit 2 1 "logit" "三项之和" k=pass
e tok -> hash
e hash -> ov
e ov -> dec
e dec -> pre
e pre -> logit
cap: overlap 乘以衰减系数就是 credit，它只抵扣 prefill；logit = prefill 成本 + `decode_blocks` + `active_request_weight · active_requests`，后两项不受命中影响。见 Dynamo [[dynamo:lib/router/scheduler/src/selector/reference.rs@DefaultWorkerScorer.worker_logit|worker_logit]] 里 `overlap_credit_decay` 的计算。
:::

## 逐步演示

::: steps 256 token 的请求（16 块），“hot”命中全部 16 块，“cold”无命中，decay = 1
::: flow
cfg cw=200 rh=84 nw=160
n cold 0 0 "cold" "积压 0，无命中" k=acc
n hot 1 0 "hot" "命中 16 块" k=teal
n pick 2 0 "pick" "T = 0" k=pass
e cold -> pick
e hot -> pick
:::
--- step hot 也空闲 {hl=hot,pick}
cold：`(0 + 256)/16 = 16`。hot：`16 − 16·1 = 0`。选 **hot**，logit `{cold: 16, hot: 0}`。
--- step hot 积压 256 token {hl=hot}
excess = 256/16 = 16 块，等于请求大小，decay = 1/(1+1) = 0.5，credit = 8。hot = `(256+256)/16 − 8 = 24`，cold 仍是 16，选 **cold**。不衰减时 hot = 32 − 16 = 16，和 cold 打平。
--- step hot 积压 1024 token {hl=cold,pick}
decay = 1/(1+4) = 0.2，credit = 3.2，hot = `80 − 3.2 = 76.8`（不衰减是 64）。选 **cold**。
--- step hot 积压 4096 token {hl=cold,pick}
decay = 1/17，hot = 271.06（不衰减 256）。缓存几乎不值钱了：去 hot 要排 256 块的 prefill。
:::

## 易错点

- **把部分块也哈希进去。** 最后一个不满的块内容还会变，缓存它会给出错误的命中。`test_only_full_blocks_are_hashed`。
- **每块独立哈希、不带父哈希。** 那样“块 2 相同、块 0 不同”的两个请求也会命中，复用的是错误的 KV。`test_hash_is_chained_prefix_identity`。
- **用 Python 的 `hash()`。** 每个进程加盐不同，router 副本之间、重启前后对不上。用给定的 `stable_hash`。
- **overlap 数集合交集而不是前缀。** 中间有缺口后面的命中都没用。`test_overlap_stops_at_first_miss`。
- **命中把 decode 也减了。** 命中省的是 prefill FLOPs，decode 仍然要那么多 KV 和步数。`test_cache_hit_does_not_reduce_decode_cost`。
- **softmax 不归一化。** 成本是 1e300 量级时 `exp` 直接溢出；成本整体乘 100 倍时概率也会变。`test_softmax_handles_huge_costs`、`test_softmax_uniform_when_costs_equal_and_scale_free`。
- **采样顺序不固定。** 同一个 `u` 在不同的字典顺序下选出不同的 worker，无法重放。按 worker id 排序后累加。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
r = KVRequest(list(range(256)), 16)
hs = set(block_hashes(r.tokens, 16))
wts = ScoreWeights(overlap_credit=1.0, credit_decay=1.0)
select(r, [WorkerKV("cold", set()), WorkerKV("hot", hs, active_prefill_tokens=256)], wts)
# ('cold', {'cold': 16.0, 'hot': 24.0})
softmax_probs({"w0": 10, "w1": 12, "w2": 20}, 0.5)   # {'w0': 0.554, 'w1': 0.371, 'w2': 0.075}
softmax_probs({"w0": 10, "w1": 12, "w2": 20}, 1.0)   # {'w0': 0.457, 'w1': 0.374, 'w2': 0.168}
```

#### 关键问题

1. 为什么第 i 个块的哈希要包含第 i−1 个块的哈希？
2. 衰减为什么要除以“这个请求的块数”，而不是直接用积压的绝对值？
3. 为什么 credit 只能抵扣 prefill？
4. softmax 为什么要先减最小值、再除以区间？
5. 已经能算出最小成本了，为什么还要随机采样？
:::

::: hint 2 思路与常见坑
- `block_hashes`：`parent = None`，对每个满块 `parent = stable_hash(parent, tuple(块), salt)`，收集。
- `overlap_blocks`：顺序遍历，`not in cached` 就 break。
- `worker_logit`：按公式逐行写，变量名对照 docstring；`request_blocks = max(1, ceil(isl/bs))`。
- `softmax_probs`：先处理 `T ≤ 0`、空输入、全部相等；再算 `exp(-(c-lo)/(rng*T))` 并归一化。
- `pick`：`T == 0` 用 `(cost, id)` 取最小；否则按 `sorted(probs)` 累加，`u <= acc` 返回，循环完返回最后一个。
- `select`：`floor = min(active_prefill_tokens)`，对每个 worker 算 logit，再 `pick`。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 这样“哈希 i 相等”就意味着“块 0..i 全部相等”，索引可以按块独立存，却仍然能回答最长公共前缀；KV 的值依赖前面所有 token，前缀不同的块即使内容一样也不能复用。
2. 积压要和“这次能省多少”放在同一个单位里比较。一个 16 块的请求面对 16 块的额外积压，省下的 prefill 刚好被排队吃掉一半（decay = 0.5）；同样 16 块的积压对一个 400 块的长请求几乎可以忽略。
3. 缓存命中省掉的是重新计算前缀 KV 的计算量；生成阶段每一步仍然要读全部 KV，要占同样多的块和步数。lab 的 E10 模拟器里，我自己的 cost model 正是把命中收益写成“节省的 prefill 毫秒”，量级（约 50 ms）被 decode 项（约 1 s）淹没，cache 权重完全不起作用；Dynamo 把所有项都换算成“块”，量级就一致了。
4. 减最小值防止 `exp` 溢出（和普通 softmax 减最大 logit 同理）；除以区间让温度与成本单位无关，T = 1 永远表示“最差的比最好的少 e 倍概率”。
5. 多个 router 副本在同一个过期快照上做贪心，会在同一瞬间把一批请求全送到同一台“最好”的 worker（羊群效应）。适度的温度把突发请求摊开，同时仍然偏向便宜的 worker。
:::
:::

## 参考解

::: solution solutions/a2_kv_overlap_cost.py
{{code: solutions/a2_kv_overlap_cost.py}}
:::

## 面试官追问 & 对照源码

- **“多级缓存怎么算？”** Dynamo 对 device、host、disk 三层命中分别给权重（`host_cache_hit_weight`、`disk_cache_hit_weight`），远端共享缓存再乘一个 multiplier；本题只保留 device 一层。
- **“decode worker 也看命中吗？”** P/D 分离时 decode router 通常把 overlap credit 设为 0，只按 decode 负载选；Dynamo 在条件分离时保留正的 credit，用 `max(0, decode − credit)` 偏向缓存热的 decode worker。见同一函数里 `worker_type == "decode"` 的分支。
- **“router 看到的缓存是真的吗？”** 不一定：KV 事件有延迟，引擎会驱逐。lab 的 router 只记录“自己把哪个前缀发到了哪里”（预测索引），Dynamo 订阅 worker 发出的 KV 事件（[[dynamo:lib/router/kv-indexer/src/]]）。追问时说出“预测索引 vs 事件索引”的取舍。
- **“租户隔离怎么保证？”** 把租户放进哈希的额外键（vLLM 的 extra keys / cache_salt）：不同租户算出的哈希完全不同，物理上不可能共享 KV。
- 对照：[[dynamo:lib/router/scheduler/src/selector/reference.rs@DefaultWorkerScorer.worker_logit|worker_logit]] · [[dynamo:lib/router/worker-selection/src/reference_picker.rs@softmax_sample_index|softmax_sample_index]] · [[vllm:vllm/v1/core/kv_cache_utils.py@hash_block_tokens|hash_block_tokens]]。
