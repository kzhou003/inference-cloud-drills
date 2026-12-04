lede: 在生成 Worker Revision 之前，用几行算术拒掉不能启动或不能服务的引擎配置：KV 每 token 多少字节、预算能装多少块、能不能放下一条 max_model_len 的请求。
# B4 · 引擎配置校验与显存可行性

## 题面速览

- **在系统中的位置**：Worker Optimizer 生成候选配置后、启动 canary 之前的可行性检查。vLLM 自己在启动时会拒绝一部分配置（[[vllm:vllm/config/scheduler.py@SchedulerConfig._verify_args|SchedulerConfig._verify_args]]、[[vllm:vllm/v1/core/kv_cache_utils.py@check_enough_kv_cache_memory|check_enough_kv_cache_memory]]），在 CI 里提前算出来，比 canary 启动失败、CrashLoop 便宜得多（lab 的 E9 因为一个渲染错误的参数白等了 15 分钟）。
- **你要实现**：`kv_bytes_per_token`、`plan_memory`、`validate`。`ModelSpec`、`EngineConfig`、`GiB`、`MiB` 已经给出。
- **难点在这几条规则**：
  1. KV 每 token = 2 × 层数 × **KV head 数** × head_dim × dtype 字节。
  2. 显式 `kv_cache_memory_bytes` 优先；否则 KV = 预算 − 权重 − 激活，预算 = 显存 × utilization。
  3. 只算整块：`num_blocks = kv_bytes // (每 token 字节 × block_size)`。
  4. 8 条规则按固定顺序报告；utilization 非法时跳过显存相关的规则。
  5. 显式 KV 时和**物理显存**比较，不和 utilization 预算比较。

**验收要点**：KV 字节数用 KV head · 与 lab 实测（365 块、23,360 token）一致 · 从 utilization 推出 KV · 合法配置无错误 · 调度相关规则及顺序 · 开 chunked prefill 后小预算合法 · max_model_len 超模型上限 · utilization 非法时停止 · 显式 KV 与物理显存比较 · 权重挤掉 KV · KV 太小时报告可容纳的最大长度

## 直觉与类比

::: callout analogy 装修前先量房子
买家具（KV 预算）之前先量房子（显存）：主卧已经被一张大床占了（权重），过道要留出来走路（激活和 CUDA graph）。剩下的空间只能整块放柜子（block），零头放不下。还有一条硬性规定：至少要能放下一张最长的沙发（一条 max_model_len 的请求），否则这套房子就不适合这家人。
:::

## 图解：显存怎么分

::: flow 一张卡上的显存预算
cfg cw=200 rh=100 nw=166
n gpu 0 0.5 "GPU 显存" "32 GiB" k=dark
n bud 1 0.5 "预算" "× utilization" k=warn
n w 2 0 "权重" "3.8 GiB（1.7B）" k=acc
n act 2 1 "激活 / graph" "实测或估算" k=vio
n kv 3 0.5 "KV cache" "整块 · ≥ 1 条最长请求" k=teal
e gpu -> bud
e bud -> w
e bud -> act
e w -> kv dash
e act -> kv dash
cap: 显式 `--kv-cache-memory-bytes` 绕过“预算 − 权重 − 激活”这条推导路径。lab 在一张卡上跑多个引擎时必须这样做：每个引擎启动时的显存剖析会把其他引擎占的显存也当成自己的开销。
:::

## 逐步演示

::: steps Qwen3-1.7B（28 层，8 个 KV head，head_dim 128，BF16），lab 的 worker 配置
::: flow
cfg cw=190 rh=84 nw=150
n kvpt 0 0 "kv / token" "114,688 B" k=acc
n blk 1 0 "整块" "365 × 64" k=teal
n conc 2 0 "并发" "23,360 / 8,192" k=pass
n chk 3 0 "校验" "validate()" k=warn
e kvpt -> blk
e blk -> conc
e conc -> chk
:::
--- step 每 token 字节 {hl=kvpt}
`2 × 28 × 8 × 128 × 2 = 114,688` 字节，约 112 KiB。注意用的是 8 个 KV head，不是 16 个 query head（GQA 让 KV 减半）。
--- step 2560 MiB 能放多少块 {hl=blk}
block_size = 64：每块 7,340,032 字节，`2,684,354,560 // 7,340,032 = 365` 块 = **23,360** token。lab 上 vLLM 报告的 `kv_cache_size_tokens` 正好是 23,360。
--- step 能并发多少条满长度请求 {hl=conc}
`23,360 / 8,192 = 2.85`。也就是说，如果所有请求都用满 8K，同时只能跑 2 条多；实际负载的平均长度短得多，这就是 B3 要做分位数预留的原因。
--- step 换成 max_model_len = 32768 {hl=chk}
`kv_too_small: 23360 KV tokens < max_model_len 32768; estimated max len 23360`。vLLM 启动时也会给出同样的建议长度。
--- step lab 的真实配置 {hl=chk,blk}
utilization 0.15（4.8 GiB）加上显式 2560M KV，每个 worker 实际约 7.3 GiB：`validate` → `[]`。如果拿 4.8 GiB 的比例预算去比，就会把一个正在生产中运行的配置判为不可行。
:::

## 易错点

- **用 query head 数算 KV。** GQA 模型的 KV 会被高估一倍，算出来的并发能力只有一半。`test_kv_bytes_per_token_uses_kv_heads`。
- **按 token 而不是按整块算容量。** 部分块不能用；少算的那一点在边界上决定 `kv_too_small` 是否触发。
- **显式 KV 也用 utilization 预算去比。** 会拒掉 lab 实际在跑的配置。`test_explicit_kv_is_checked_against_the_card_not_the_fraction`。
- **utilization 非法后还继续算显存。** 预算本身没有意义，后面的错误全是噪声。`test_bad_utilization_stops_memory_checks`。
- **只报第一个错误。** 一次把所有问题列全，才能一次改完；顺序固定，测试和人都能读。
- **把公式用在 MLA / sliding window / hybrid 模型上。** 那时公式只是上界，要以引擎自己报告的 KV spec 为准（运行时分析器拿实测值比对，偏差超过 5% 就报警）。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
Q = ModelSpec(28, 8, 128, 2, int(3.8 * GiB), 40960)
kv_bytes_per_token(Q)                                     # 114688
c = EngineConfig(max_model_len=8192, kv_cache_memory_bytes=2560 * MiB, block_size=64)
plan_memory(Q, c, 32 * GiB, GiB)
# {'budget': 30923764531.2, 'kv_bytes': 2684354560, 'num_blocks': 365,
#  'kv_tokens': 23360, 'max_concurrency': 2.8515625}
validate(Q, EngineConfig(8192, max_num_seqs=256, max_num_batched_tokens=128, chunked_prefill=False), 32 * GiB, GiB)
# ['batched_lt_seqs: max_num_batched_tokens 128 < max_num_seqs 256',
#  'unchunked_lt_model_len: 128 < max_model_len 8192']
```

#### 关键问题

1. 为什么 `max_num_batched_tokens` 不能小于 `max_num_seqs`？
2. 不开 chunked prefill 时，`max_num_batched_tokens < max_model_len` 会发生什么？
3. KV 至少要放下一条 `max_model_len` 的请求，这条规则保护的是什么？
4. 为什么多个引擎共享一张卡时要显式指定 KV 字节数？
:::

::: hint 2 思路与常见坑
- `kv_bytes_per_token`：一行乘法。
- `plan_memory`：`budget = gpu × util`；显式 KV 直接用，否则 `max(0, int(budget − weights − act))`；`num_blocks = kv // (kvpt × block_size)`；返回五个键。
- `validate`：按 1–6 的顺序 append；第 6 条失败直接 return；然后算 `plan_memory`，检查第 7 条（区分显式和推导两种情况）和第 8 条。
- 错误字符串以 `code:` 开头，测试只比较冒号前的部分；第 8 条的详情里要有 `estimated max len <N>`。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 每一步要给每条正在 decode 的序列至少 1 个 token；预算比序列数还小，就有序列在某一步什么都拿不到。vLLM 在配置校验时直接拒绝。
2. 一个 prompt 必须一步算完，超过预算的 prompt 永远调度不了（B2 的 WAITING 阶段会一直跳过它），等于把最大长度悄悄降到了 `max_num_batched_tokens`。vLLM 同样直接拒绝。
3. 保证允许的最长请求至少能单独跑起来；否则这样的请求会被接纳，然后永远分配不到足够的块。vLLM 启动时做这个检查，并给出“按现有显存能支持的最大长度”。
4. `gpu_memory_utilization` 的路径会在启动时剖析“已用显存”，把其他引擎占用的部分也算成自己的开销，算出来的 KV 甚至可能是负数（lab 第一次部署就遇到了 −0.94 GiB）。显式字节数让每个引擎的预算互不干扰。
:::
:::

## 参考解

::: solution solutions/b4_engine_config_fit.py
{{code: solutions/b4_engine_config_fit.py}}
:::

## 面试官追问 & 对照源码

- **“激活显存怎么估？”** 用固定 shape 跑一次剖析（vLLM 启动时做的就是这个），记录峰值；不同的 `max_num_batched_tokens`、CUDA graph 捕获的 batch 尺寸都会改变它，所以它属于 Worker Revision 的一部分，换配置要重测。
- **“TP 会怎样改变这些数字？”** 权重和 KV 都按 TP 分摊到各卡，每卡的 KV head 数变成 `kv_heads / tp`；KV head 少于 TP 时会复制，公式要改。通信开销则让单卡能装下时 TP=1 往往更快。
- **“量化怎么进入这个模型？”** 权重字节数变小，空出来的显存全部变成 KV（C3 的 `kv_headroom_gib`）；KV 本身也可以用 FP8，`dtype_bytes` 从 2 变成 1，容量翻倍，代价要用质量评测衡量。
- 对照：[[vllm:vllm/config/scheduler.py@SchedulerConfig._verify_args|调度配置校验]] · [[vllm:vllm/v1/core/kv_cache_utils.py@check_enough_kv_cache_memory|KV 是否装得下一条最长请求]] · [[vllm:vllm/v1/core/kv_cache_utils.py@estimate_max_model_len|估算可支持的最大长度]]。
