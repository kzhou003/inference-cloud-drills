lede: 运营推理云的四件事：用正确的口径衡量服务，用证据而不是直觉诊断，用隔离的实验比较配置，用 drain 和 canary 换版本。
# 运营与发布：衡量、诊断、比较、换版本

## 衡量：goodput 与口径

| 指标 | 定义 | 常见错误 |
|---|---|---|
| TTFT | 第一个 token − 到达 | 从被调度算起，漏掉排队 |
| TPOT | decode 时间 / (n − 1) | 除以 n；只看平均不看 ITL 尾部 |
| Goodput | 达标请求 / 时间 | 分母不固定，限流“免费”提升比率 |
| 截断 | 状态成功但 finish_reason 不是 stop / length | 只看 HTTP 状态码 |
| KV 压力 | 已用块 / 可用块 | 用 GPU 利用率代替 |

统一身份是一切的前提：每条记录都要能关联到 request id、模型 revision、worker revision、策略版本和决策时刻。

## 诊断：症状 → 联合信号 → 假设

::: flow 先分类瓶颈，再改参数
cfg cw=200 rh=100 nw=164
n tel 0 0 "遥测" "+ worker revision" k=dark
n an 1 0 "异常" "相对基线" k=warn
n rc 2 0 "瓶颈分类" "多信号、带证据" k=acc
n cand 3 0 "候选配置" "可行性先过" k=vio
n bench 3 1 "隔离 benchmark" "同一 trace，重复" k=teal
n can 2 1 "canary" "promote / rollback" k=pass
e tel -> an
e an -> rc
e rc -> cand
e cand -> bench
e bench -> can
cap: 每一步都可以停下：证据不足就去补信号（D1），候选不可行就不启动（B4），benchmark 不稳定就不上 canary（D2），canary 不确定就暂停（D4）。
:::

| 症状 | 联合信号 | 可能瓶颈 |
|---|---|---|
| TTFT 高 | 排队高 + GPU 高 | 容量 / 准入 |
| TTFT 高 | 排队高 + GPU 低 + CPU 高 | tokenizer / API / 调度 |
| TPOT 高 | batch 大 + GPU 高 | decode 受显存带宽限制 |
| TPOT 高 | GPU 低 + CPU 高 | kernel launch / 同步 |
| 抢占多 | KV 接近上限 | 并发或上下文超过 KV 容量 |
| 吞吐高但 goodput 低 | 超时上升 | 过度并发 |

自动化动作分级：只读诊断可以自动；标记异常、暂停 canary 这类安全动作要有审计和回滚；改配置、扩缩容、切流量要有策略约束或审批。任何学习策略都不能越过硬约束、租户隔离和人工开关。

## 换版本：drain 与 canary

::: flow 一次发布的状态机
cfg cw=176 rh=96 nw=140
n git 0 0 "Git 里的期望版本" "镜像 digest" k=dark
n warm 1 0 "WARMING" "加载 · 预热" k=acc
n val 2 0 "VALIDATING" "benchmark 门禁" k=warn
n can 3 0 "CANARY" "5→20→50→100%" k=vio
n dr 3 1 "DRAIN 旧版本" "fence · 在途 · KV" k=teal
n pro 2 1 "PROMOTED" "保留回滚窗口" k=pass
e git -> warm
e warm -> val
e val -> can
e can -> dr
e dr -> pro
cap: Pod Ready 早于模型加载完、kernel 预热完、benchmark 通过；推理就绪必须由推理层判定。旧 worker 在在途请求和 KV 引用归零之前不能终止。
:::

::: callout analogy 换飞机引擎
不能在飞行中直接拆引擎（删 Pod）。先让新引擎在地面试车（WARMING、VALIDATING），再让它跑一小段航线（canary）；旧飞机不再接新乘客（drain），等机上乘客全部下机（在途归零）、行李全部取走（KV 引用归零），才拖进机库（终止）。
:::

lab 里的三个实测教训：
- 默认的 pod 删除截断了 20 个流，加上 preStop 和引擎的 `--shutdown-timeout` 后为 0。
- reconciler 曾在滚动更新刚开始就宣布成功：patch 之后 Deployment 的 status 仍描述旧的 ReplicaSet，要等 `observedGeneration` 追上。
- benchmark 门禁曾因为按流式 chunk 数 token 而误拒了一个无害的变更；门禁本身也要先用 A/A 测试验证。

回滚原则：如果 Argo CD 还在自动同步一个坏的 revision，只做 Rollout undo 会被 Git 的期望状态覆盖回来；先 revert Git 里的提交或镜像 digest。

## 和练习题的对应关系

| 题目 | 复刻了什么 | 源码 |
|---|---|---|
| C1 时间线与 goodput | 指标定义与口径 | [[vllm:vllm/v1/metrics/stats.py@FinishedRequestStats|FinishedRequestStats]] |
| C2 容量规划 | Fit / Serve / Survive / Upgrade | — |
| C3 成本杠杆 | cost per good、前缀、量化、投机解码 | [[vllm:vllm/v1/spec_decode/metrics.py@SpecDecodingLogging|SpecDecodingLogging]] |
| D1 诊断 | 上面的症状矩阵 | — |
| D2 配置选择 | 噪声下的约束与 Pareto | — |
| D3 drain | 状态机与栅栏 | — |
| D4 canary | metric 评估与推理测量 | [[argo:analysis/analysis.go@assessMetricStatus|assessMetricStatus]] |
