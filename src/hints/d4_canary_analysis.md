lede: 复刻 Argo Rollouts 把一串测量结果变成一个 metric 状态的规则，再加上推理服务自己的测量：样本够不够、错误率、goodput、TTFT 相对稳定版是否退化。
# D4 · Canary 判定：Argo 的 metric 评估 + 推理 SLO 测量

## 题面速览

- **在系统中的位置**：每个 canary 步骤（5% → 20% → 50% → 100%）都跑一次 AnalysisRun。Argo 用 [[argo:analysis/analysis.go@assessMetricStatus|assessMetricStatus]] 和 [[argo:analysis/analysis.go@assessMetricFailureInconclusiveOrError|assessMetricFailureInconclusiveOrError]] 把测量序列变成 Successful / Failed / Inconclusive / Error；Failed 或 Error 中止发布，Inconclusive 暂停等人。
- **你要实现**：`assess_metric`、`measure`、`decide`。`KEYS` 已经给出。
- **难点在这几条规则**：
  1. 失败、不确定、连续错误三条规则依次判断，**后命中的覆盖先命中的**（和 Argo 的代码一致）。
  2. 只有**连续**的 Error 才计数：一次抓取失败不应中止发布，连续 5 次必须中止。
  3. 到达 count 时，同时设置了失败上限和连续成功上限而都没触发，结果是 Inconclusive。
  4. 测量：样本不足先返回 Inconclusive；错误率用**绝对**差，goodput 和 TTFT 用**相对**比例。
  5. 决策：Failed / Error → ABORT，Inconclusive → PAUSE，全部 Successful → PROMOTE，其他 → WAIT。

**验收要点**：Pending / Running / terminating · 失败上限（含 −1 不适用）· 后命中覆盖 · 只计连续错误 · count 与连续成功 · 测量规则的各个边界 · 决策 · 三个窗口的端到端例子

## 直觉与类比

::: callout analogy 新厨师试菜
新厨师（canary）做的菜先给一小部分客人吃。每个时段（测量窗口）评一次：吃的人太少，不下结论（Inconclusive）；投诉率比老厨师高出一个百分点以上就停（错误率看绝对差）；满意的人比老厨师少 5% 以上、上菜比老厨师慢 20% 以上也停（看相对比例）。评分系统坏了一次（Error）不怪厨师，连续坏好几次就不能继续让他做，因为你已经看不见他做得怎么样了。
:::

## 图解：测量 → metric 状态 → 发布动作

::: flow 一个 canary 步骤
cfg cw=200 rh=100 nw=164
n win 0 0.5 "测量窗口" "canary vs stable" k=dark
n m 1 0.5 "measure" "样本·错误·goodput" k=acc
n a 2 0.5 "assess_metric" "失败/不确定/连续错误" k=warn
n pro 3 0 "PROMOTE" "下一步权重" k=pass
n ab 3 1 "ABORT / PAUSE" "回滚或等人" k=todo
e win -> m
e m -> a
e a -> pro
e a -> ab
cap: 推理服务特有的部分在 `measure`：最小样本数、绝对与相对阈值；通用的部分在 `assess_metric`：如何把一串测量变成结论，这一段和 Argo 源码一一对应。
:::

## 逐步演示

::: steps 稳定版：5000 样本，错误率 0.2%，goodput 50，TTFT p95 0.40 s
::: flow
cfg cw=180 rh=84 nw=144
n w1 0 0 "窗口 1" "400 样本" k=acc
n w2 1 0 "窗口 2" "1500 样本" k=acc
n w3 2 0 "窗口 3" "goodput 49" k=acc
n w4 3 0 "窗口 4" "TTFT 0.52" k=acc
:::
--- step 测量 {hl=w1,w2,w3,w4}
`['Inconclusive', 'Successful', 'Successful', 'Failed']`：窗口 1 样本不足；窗口 3 的 goodput 只降 2%；窗口 4 的 TTFT 涨了 30%。
--- step 前三个窗口，允许 1 次不确定，count = 3 {hl=w1,w2,w3}
`assess_metric(..., inconclusive_limit=1, count=3)` → Successful；`decide` → PROMOTE。
--- step 同样三个窗口，不允许不确定 {hl=w1}
`inconclusive_limit=0` → Inconclusive → PAUSE：样本太少的那个窗口让发布停下来等人看。
--- step 四个窗口 {hl=w4}
→ Failed → ABORT。
:::

## 易错点

- **只按前面的规则返回。** Argo 是依次赋值、后面的覆盖前面的，所以同时满足时 Error 优先于 Inconclusive，Inconclusive 优先于 Failed。`test_inconclusive_and_error_override_order`。
- **错误总数而不是连续错误。** 偶发的抓取失败累积起来会中止健康的发布。`test_only_consecutive_errors_count`。
- **错误率用相对比例。** 0.1% 涨到 1.2% 是灾难，但“只涨了 1.1 个百分点”；反过来基线为 0 时相对比例没有定义。`test_measure_rules`。
- **样本不足时照常判断。** 80 个请求上的 3% goodput 差异是噪声；在噪声上 promote 是坏版本上线的常见原因。
- **基线 goodput 为 0 时除零或必然失败。** 规则只在基线为正时检查相对下降。
- **把“全部 Running”当成 PROMOTE。** 还没有结论时只能等待。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
phases = [measure(BASE, w) for w in windows]   # ['Inconclusive', 'Successful', 'Successful', 'Failed']
assess_metric(phases[:3], inconclusive_limit=1, count=3)   # 'Successful'
assess_metric(phases[:3], count=3)                        # 'Inconclusive'
assess_metric(phases, inconclusive_limit=1, count=4)      # 'Failed'
decide({"slo": "Successful", "errors": "Successful"})     # 'PROMOTE'
```

#### 关键问题

1. Error 和 Failed 有什么本质区别？
2. 为什么错误率用绝对差、goodput 和 TTFT 用相对比例？
3. 同时设置失败上限和连续成功上限、到达 count 时都没触发，为什么是 Inconclusive？
:::

::: hint 2 思路与常见坑
- 写一个 `_trailing(phases, value)` 计算末尾连续相同值的长度。
- `assess_metric`：空 → Pending / Successful；最后一个 Running → Running；三条规则依次赋值给 `phase`，有值就返回；再看连续成功；再看 count；最后 Running 或（terminating 时）Successful。
- `measure`：缺键 → Error；样本不足 → Inconclusive；三条阈值依次判断。
- `decide`：用集合判断。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. Failed 是关于 canary 的结论（它更差）；Error 是关于测量本身的（Prometheus 挂了、查询写错了）。连续多次 Error 也要中止，因为“看不见 canary”不能当作“canary 健康”的证据。
2. 错误率的绝对量直接对应受影响的用户比例，而且基线常常接近 0，相对比例会被放大或无定义；goodput 和延迟的尺度随模型、负载变化，用相对比例才能用一套阈值覆盖不同服务。
3. 设计意图是“要么连续成功若干次证明它好，要么失败超过上限证明它坏”；在允许的测量次数内两者都没有发生，说明证据不足以下结论，交给人判断。
:::
:::

## 参考解

::: solution solutions/d4_canary_analysis.py
{{code: solutions/d4_canary_analysis.py}}
:::

## 面试官追问 & 对照源码

- **“canary 的 5% 流量真的是 5% 吗？”** 没有配置 traffic routing provider 时，Argo 的 `setWeight` 只是按副本数近似分配。推理场景里应该由平台把步骤映射成 router 的请求级权重，并且只有一个控制器拥有这个权重。
- **“顺序 A/B 和随机 canary 哪个更可信？”** lab 的 E8：两轮顺序 A/B 的绝对值差了 15–30 个百分点，接近饱和时前一个策略留下的队列和缓存会影响后一个；同一时间窗口内按请求随机分流的 canary，两组面对同样的系统状态，置信区间才有意义（实测差值 90% CI 为 [+0.06, +0.13]）。
- **“分析窗口多长？”** 要覆盖流量高峰和长请求的完整生命周期；只在低峰期分析会放过只在高负载下出现的退化（例如 KV 压力）。
- 对照：[[argo:analysis/analysis.go@assessMetricStatus|assessMetricStatus]] · [[argo:analysis/analysis.go@assessMetricFailureInconclusiveOrError|assessMetricFailureInconclusiveOrError]] · [[argo:analysis/analysis.go@Controller.assessRunStatus|assessRunStatus]]。
