lede: 降成本的目标是“满足质量和 SLO 的前提下，每个达标请求花多少钱”；这一题给每个杠杆一个能先算再测的模型：cost per good、前缀复用、量化余量、投机解码。
# C3 · 成本杠杆：cost per good、前缀复用、量化余量、投机解码

## 题面速览

- **在系统中的位置**：Worker Optimizer 决定“值不值得跑一次 benchmark”的估算。投机解码的两个指标和 vLLM 记录的方式一致（[[vllm:vllm/v1/spec_decode/metrics.py@SpecDecodingLogging.log|SpecDecodingLogging.log]]：平均接受长度 = 1 + 接受数 / 草稿次数）。
- **你要实现**：`economics`、`cheapest`、`prefix_saved_tokens`、`kv_headroom_gib`、`spec_expected_tokens`、`spec_cost_per_token`、`acceptance_from_counters`。
- **难点在这几条规则**：
  1. 质量是约束，不是目标的一项：不达标的配置再便宜也不能选。
  2. 前缀复用只能整块复用，并且至少要重算最后一个 token。
  3. 投机解码每次验证产出的期望 token 数是几何级数 `(1 − α^(k+1)) / (1 − α)`。
  4. 接受率低或草稿太贵时，投机解码比普通解码更贵。

**验收要点**：单位经济 · 质量门槛压过低成本 · 平局按名称 · 前缀节省考虑整块和最后一个 token · KV 余量 · 投机解码期望长度 · 投机解码可能更贵 · 与 vLLM 计数口径一致

## 直觉与类比

::: callout analogy 实习生打草稿
投机解码像让实习生先写 k 句草稿，资深编辑一次通读、从头开始采纳，遇到第一句不对就停下来自己写一句（bonus token）。实习生写得越准（α 越高），编辑一次能推进越多句；但草稿越长，后面的句子被采纳的概率越低（必须前面全对），收益递减。实习生本身也有工资（draft_cost）：如果他写的东西大多被推翻，还不如编辑自己写。
:::

## 图解：四个杠杆各省在哪里

::: flow 成本 = GPU 时间 / 达标请求
cfg cw=196 rh=100 nw=164
n obj 0 0.5 "cost per good" "质量与 SLO 是约束" k=dark
n pre 1 0 "前缀复用" "少做 prefill" k=teal
n q 1 1 "量化" "权重变小 → KV 变多" k=acc
n spec 2 0 "投机解码" "每次验证多出 token" k=vio
n adm 2 1 "准入 / 扩缩" "少闲置、少过载" k=warn
e obj -> pre
e obj -> q
e pre -> spec dash
e q -> adm dash
cap: 每个杠杆都有代价：前缀缓存占用 KV、可能制造路由热点；量化可能掉质量；投机解码在低接受率时变慢。估算只决定“值不值得测”，上线前必须用代表性 trace 做 A/B。
:::

## 逐步演示

::: steps 三个独立的计算
::: flow
cfg cw=220 rh=84 nw=180
n e 0 0 "A vs B" "$/good" k=acc
n p 1 0 "前缀" "8K prompt" k=teal
n s 2 0 "投机" "α, k" k=vio
:::
--- step 单位经济 {hl=e}
A：$4.00/h，92,000 个达标请求 → 每个 $0.0000435，每美元 23,000 个。B：$5.20/h，141,000 个 → 每个 $0.0000369，每美元 27,115 个。只看成本 B 更好；B 的质量通过率 90% 低于 95% 门槛时，`cheapest` 返回 A。
--- step 前缀复用 {hl=p}
8,000 token 的 prompt，70% 的请求共享前 6,000 token。block 16：6,000 正好 375 块，期望节省 `0.7 × 6000 = 4200`。block 64：只有 93 个整块 = 5,952，节省 4166.4。整个 prompt 都命中时（block 16）也只能省 7,984，最后一个 token 必须重算。
--- step 投机解码 {hl=s}
α = 0.6：k = 3 期望 2.176 个 token，k = 8 也只有 2.475。草稿成本 0.05 时 k = 3 每 token 0.528（省 47%）；草稿成本 0.2 时 k = 8 是 1.051，比不用还贵。α = 0.3、k = 4、草稿成本 0.2：1.263。
:::

## 易错点

- **把质量加权进目标。** 便宜 10%、但评测不过的配置不是“差一点”，是不能上线。`test_quality_floor_beats_lower_cost`。
- **前缀节省按 token 算。** 只能复用整块；而且全部命中时最后一个 token 仍要算 logits。`test_prefix_savings_respect_blocks_and_last_token`。
- **原文档的简化公式。** “每轮接受 3 个 token，成本 (1 + 0.2)/3”假设每次都接受固定数量；真实的接受是“前面全对才算”，期望值是几何级数，k 越大收益越递减。
- **忘了 bonus token。** 即使一个草稿都没接受，目标模型也会产出 1 个 token，所以 α = 0 时期望是 1 而不是 0。
- **平均接受长度不加 1。** vLLM 的约定包含 bonus token。`test_acceptance_from_counters_matches_vllm_convention`。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
economics(4.00, 92000)            # cost_per_good 4.35e-05, good_per_dollar 23000.0
prefix_saved_tokens(8000, 6000, 0.7, 64)     # 4166.4
spec_expected_tokens(0.6, 3)      # 2.176
spec_cost_per_token(0.6, 8, 0.2)  # 1.051  (worse than plain decoding)
acceptance_from_counters(100, 400, 250)
# {'acceptance_rate': 0.625, 'mean_acceptance_length': 3.5}
```

#### 关键问题

1. 为什么成本目标要用“每个达标请求”而不是“每个 token”？
2. 第 i 个草稿 token 被接受的概率是多少？
3. 量化释放出来的显存，最直接的收益是什么？
:::

::: hint 2 思路与常见坑
- `economics`：`good_requests ≤ 0` 单独处理。
- `cheapest`：跳过不可行的，用 `(cost_per_good, name)` 取最小。
- `prefix_saved_tokens`：`min(floor(shared/bs)·bs, floor((prompt−1)/bs)·bs)`，乘以比例。
- `spec_expected_tokens`：先校验，α = 1 特判，否则几何级数。
- `spec_cost_per_token`：`(1 + k·draft_cost) / spec_expected_tokens`。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 超时或被截断的请求同样消耗 token，却没有价值；按 token 计价会奖励“算了很多但用户不满意”的配置。按达标请求计价，把 SLO 直接放进了分子。
2. α^i：草稿是按顺序验证的，第 i 个被接受要求前 i 个全部被接受。期望 = Σ_{i=0..k} α^i，其中 i = 0 是 bonus token。
3. 释放的显存变成 KV cache，能同时容纳更多序列（更大的 decode batch、更少抢占），通常比权重变小本身带来的算力节省更显著；前提是质量评测和 kernel 支持都通过。
:::
:::

## 参考解

::: solution solutions/c3_cost_levers.py
{{code: solutions/c3_cost_levers.py}}
:::

## 面试官追问 & 对照源码

- **“前缀缓存会不会反而降低吞吐？”** 缓存的块占用 KV，挤压活跃序列的空间；命中率低时（前缀不一致、频繁驱逐）几乎只剩代价。还要看路由：命中依赖请求被送回持有缓存的 worker（A2、A3）。
- **“小模型算不算成本杠杆？”** 算，而且常常是最大的那个；但它属于模型选择层（Global Router）的决策，要用质量评测而不是延迟来把关。
- **“投机解码的接受率怎么监控？”** 用 vLLM 的计数器在 PromQL 里算 `rate(accepted) / rate(draft_tokens)` 和 `1 + rate(accepted) / rate(drafts)`；按位置的接受率能看出 k 该取多少（[[vllm:vllm/v1/spec_decode/metrics.py@SpecDecodingProm|SpecDecodingProm]] 的注释里给出了这些查询）。
