lede: 容量的四个问题——装得下、扛得住、坏一台还行、升级有余量——都能写成几行算术；这一题把它们和 P/D 分离的盈亏平衡写成可以测试的函数。
# C2 · 容量规划：Little's Law、KV、N+1 与 surge、P/D 盈亏平衡

## 题面速览

- **在系统中的位置**：容量规划器、P/D 拓扑选择和面试里的“估一下要几张卡”。数字都来自实测的 goodput，而不是峰值吞吐。
- **你要实现**：`inflight`、`kv_blocks_needed`、`replicas`、`transfer_ms`、`max_concurrent_transfers`、`pd_decision`。
- **难点在这几条规则**：
  1. Little's Law：在系统中的平均请求数 L = 到达率 λ × 平均停留时间 W。
  2. 副本数按**达标的** req/s 算，并留出 headroom；再加 N+1（坏一台）和 surge（升级用的一台）。
  3. 带宽公平共享：并发 n 个传输，每个的时间乘 n。
  4. P/D 决策里计算时间两边都有、会抵消，决定胜负的只有排队、传输和编排开销。

**验收要点**：Little's Law 与 KV 块数 · Serve / Survive / Upgrade · 传输时间与公平共享 · 最大并发传输数（含边界） · P/D 盈亏平衡

## 直觉与类比

::: callout analogy 银行网点排班
每小时来 24 个客户（λ），每人平均在网点待 1.5 分钟（W），那么网点里平均有 36 个人（L）。每人要占一个座位（KV block），再多备 20% 应付高峰。窗口数要按“能在承诺时间内办完的业务量”而不是“柜员最快能办多少”来算；还要多排一个人以防有人请病假（N+1），装修换新系统时再多开一个临时窗口（surge）。至于要不要把开户和取款分到两个大厅（P/D 分离），只看分开后少排的队能不能抵掉来回走动的时间。
:::

## 图解：容量的四个问题

::: flow Fit → Serve → Survive → Upgrade
cfg cw=200 rh=100 nw=164
n fit 0 0 "Fit" "权重 + KV + 激活" k=acc
n serve 1 0 "Serve" "ceil(λ / (g·(1−h)))" k=teal
n surv 2 0 "Survive" "+ N（容忍坏 N 台）" k=warn
n upg 3 0 "Upgrade" "+ surge（canary / 滚动）" k=vio
n kv 1 1 "KV 块" "ceil(λ·W·b·(1+m))" k=teal
e fit -> serve
e serve -> surv
e surv -> upg
e serve:b -> kv:t dash
cap: Fit 由 B4 回答；这一题算后三个。g 是每个副本在 SLO 下实测的 goodput，h 是 headroom。lab 在 2 个副本上测得 96 req/s 时 goodput 为 59，160 req/s 时只剩 5：按峰值吞吐规划会把系统放在悬崖边上。
:::

## 逐步演示

::: steps λ = 24 req/s，W = 1.5 s，每请求 18 块，margin 20%；以及一个 P/D 例子
::: flow
cfg cw=200 rh=84 nw=160
n l 0 0 "L = λW" "平均在途" k=acc
n b 1 0 "KV 块" "+20%" k=teal
n r 2 0 "副本数" "Serve/Survive/Upgrade" k=warn
n pd 3 0 "P/D" "盈亏平衡" k=vio
e l -> b
e b -> r dash
e r -> pd dash
:::
--- step Little's Law {hl=l}
`L = 24 × 1.5 = 36` 个请求在途。
--- step KV 块 {hl=b}
`36 × 18 = 648` 块，加 20%：`ceil(777.6) = 778` 块。
--- step 副本 {hl=r}
100 req/s，每副本达标 25 req/s，headroom 0.2：`serve = ceil(100 / 20) = 5`，`survive = 6`，`upgrade = 7`。
--- step P/D {hl=pd}
prefill 80、decode 160；统一部署排队 20 ms；分离后两边排队 8 + 12，传输 25，编排 5。统一 260 ms，分离 290 ms：不分离（−30 ms）。统一部署的排队涨到 120 ms（prefill 严重干扰 decode）时：统一 360、分离 290，分离胜出（+70 ms）。把 prefill 和 decode 的计算时间都改成 1 ms，差值依然是 70。
--- step KV 传输 {hl=pd}
3.2 GiB 的 KV，40 GiB/s：单独传 80 ms，4 个同时传各 320 ms；要求每个 ≤ 150 ms，最多只能同时传 1 个。
:::

## 易错点

- **把 Little's Law 当峰值。** 它描述长期平均；突发时的瞬时在途数可以远高于 L，所以要有 margin，并用尾部而不是均值做 SLO。
- **按峰值吞吐算副本。** 峰值吞吐处在 goodput 悬崖之后；用 SLO 下实测的 goodput。
- **忘了 N+1 和 surge。** 坏一台时剩下的副本全部过载；滚动升级时没有空位起新 pod（lab 的 KEDA 最多只能扩到 3，因为 4 个 GPU slot 里要留一个）。
- **headroom = 1。** 除零；规则要求 0 ≤ h < 1。
- **最大并发传输数的浮点边界。** `1.0 × 4 / 40 × 1000` 恰好等于 100 时，浮点误差可能让答案少 1。`test_max_concurrent_transfers`。
- **以为分离一定更快。** 单个请求的延迟上，分离只有在消除的干扰排队大于传输加编排时才划算。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
inflight(24, 1.5)                        # 36.0
kv_blocks_needed(24, 1.5, 18, 0.2)       # 778
replicas(100, 25, 0.2)                   # {'serve': 5, 'survive': 6, 'upgrade': 7}
transfer_ms(3.2, 40, 4)                  # 320.0
max_concurrent_transfers(3.2, 40, 150)   # 1
pd_decision(80, 160, 20, 8, 12, 25, 5)   # {'single': 260, 'disagg': 290, 'prefer_disagg': False, 'margin_ms': -30}
```

#### 关键问题

1. Little's Law 成立需要什么前提？
2. 为什么副本数要按 goodput 而不是吞吐算？
3. P/D 分离在单请求延迟上不划算时，还有什么理由做？
:::

::: hint 2 思路与常见坑
- 前三个函数都是一两行；先做参数校验。
- `replicas`：`serve = max(1, ceil(rate / (g × (1 − h))))`。
- `max_concurrent_transfers`：解 `kv × n / bw × 1000 ≤ t`，`floor(t × bw / (1000 × kv) + 1e-9)`，再和 0 取 max。
- `pd_decision`：返回四个键。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 系统稳定（长期看到达率等于离开率）、统计窗口足够长；对到达分布和服务分布没有要求。过载时队列持续增长，系统不稳定，L 没有有限的平均值。
2. 吞吐在过载后仍然很高（GPU 一直在算），但大部分请求超了 SLO，甚至在重复计算被抢占的请求。容量规划要回答“能在承诺内服务多少”，所以用 goodput。
3. 机群层面的好处：prefill 和 decode 可以分别扩缩、用不同的 GPU 型号（算力强的做 prefill、显存带宽大的做 decode）、互不干扰的批次让 decode 的 ITL 更平稳。代价是 KV 传输的带宽、拓扑和故障模式（传输未完成时不能释放源端）。
:::
:::

## 参考解

::: solution solutions/c2_capacity_plan.py
{{code: solutions/c2_capacity_plan.py}}
:::

## 面试官追问 & 对照源码

- **“autoscaler 应该看什么信号？”** 排队（引擎 waiting + router 队列），而不是 GPU 利用率：KV 满了的引擎 SM 利用率可能并不高。lab 用 KEDA 按这个信号扩容，但新 pod 冷启动约 155 秒，所以扩容只能应对分钟级的变化，秒级突发要靠准入控制。
- **“headroom 取多少？”** 由突发幅度和冷启动时间决定：头寸要能扛住“从检测到突发到新副本 Ready”这段时间里的增量。
- **“KV 传输时间里漏了什么？”** 协议开销、DMA 设置、和其他流量共享链路、拓扑跳数；规划时用实测的有效带宽分布，而不是网卡标称值。
