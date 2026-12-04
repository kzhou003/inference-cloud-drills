lede: Pod 被删除时并不知道还有流在生成、还有 KV 被别人引用、还有一个请求已经被 router 选中但还在路上；安全的 drain 是一个状态机，加上一道 worker 侧的 epoch 栅栏。
# D3 · Worker drain 状态机与 admission fence

## 题面速览

- **在系统中的位置**：滚动升级、缩容、维护之前，Inference Platform 先把 worker 置为 DRAINING，等它 QUIESCENT 再交给 Kubernetes 释放 GPU。`preStop: sleep` 只给端点传播留时间，不能证明请求已完成。lab 的实测：默认删除产生 20 个被截断的流，换成真正的 drain（preStop + 引擎 `--shutdown-timeout`）后为 0。
- **你要实现**：`ticket`、`admit`、`finish`、`acquire_kv`、`release_kv`、`begin_drain`、`tick`、`terminate`。构造函数、`_go`（记录状态变化）、`_maybe_quiescent` 已经给出。
- **难点在这几条规则**：
  1. `begin_drain` 把 epoch 加一；带旧 epoch 票据的请求被拒（栅栏）。
  2. 只有 in-flight = 0 **且** KV 引用 = 0 才进入 QUIESCENT。
  3. `begin_drain` 幂等，重复调用不重置截止时间。
  4. 超时后强制结束，记录被中止的请求数。
  5. QUIESCENT 之后不允许再获取 KV 引用；只有 QUIESCENT 才能 terminate。

**验收要点**：等待 in-flight 和 KV 引用 · 栅栏拒绝 drain 前选中的请求 · 空闲 worker 立即 QUIESCENT · drain 幂等且保留截止时间 · 超时中止并记录 · 非法转移 · 随机交错下从不在有工作时终止

## 直觉与类比

::: callout analogy 商店打烊
店员把门口的牌子翻成“打烊”（DRAINING），不再放新客人进来；店里还在结账的客人（in-flight）让他们结完，寄存在柜台的包（KV 引用）要等主人取走。有人在牌子翻过去之前就在门口排着（router 已经选中的请求），店员要看他手里的号码牌是不是今天打烊前发的（epoch）。到了关门时间还有人不走，只能请他们离开，并记下有几位（aborted）。确认店里没人、柜台没包，才能锁门（TERMINATED）。
:::

## 图解：生命周期

::: flow SERVING → DRAINING → QUIESCENT → TERMINATED
cfg cw=200 rh=100 nw=160
n s 0 0 "SERVING" "票据 == epoch 才接纳" k=pass
n d 1 0 "DRAINING" "epoch+1，拒绝新请求" k=warn
n q 2 0 "QUIESCENT" "inflight=0, kv_refs=0" k=teal
n t 3 0 "TERMINATED" "释放 GPU" k=dark
n to 1.5 1 "超时" "中止剩余，记 aborted" k=todo
e s -> d
e d -> q
e q -> t
e d:b -> to:l dash
e to:r -> q:b dash
cap: `begin_drain` 触发第一条边。栅栏在 worker 侧：从 router 的候选集里移除只能阻止**之后**的选择，阻止不了已经在网络上的请求。超时分支是有代价的：被中止的请求就是客户端看到的截断流。
:::

## 逐步演示

::: steps 一个 worker：2 个 in-flight，1 个 KV 引用，还有一个已被 router 选中的请求在路上
::: flow
cfg cw=200 rh=84 nw=160
n s 0 0 "SERVING" "inflight 2, kv 1" k=pass
n d 1 0 "DRAINING" "epoch 1" k=warn
n q 2 0 "QUIESCENT" "" k=teal
n t 3 0 "TERMINATED" "" k=dark
e s -> d
e d -> q
e q -> t
:::
--- step begin_drain(0, 60) {hl=d}
状态 DRAINING，epoch 0 → 1。
--- step 在路上的请求到达 {hl=d}
它的票据是 0：`admit(0)` → False。
--- step 两个请求结束 {hl=d}
`finish()` × 2，inflight 0，但还有 1 个 KV 引用：仍是 DRAINING。
--- step KV 引用释放 {hl=q}
`release_kv()` → QUIESCENT。
--- step terminate {hl=t}
→ True。`history = ['SERVING', 'DRAINING', 'QUIESCENT', 'TERMINATED']`。
--- step 另一个 worker：超时 {hl=q}
3 个 in-flight，`begin_drain(100, 30)`；`tick(129.9)` → `[]`；`tick(130)` → `['timeout', 'quiescent']`，`aborted = 3`。
:::

## 易错点

- **只从注册表里移除 worker。** router 已经选中、还在路上的请求照样会被接纳。`test_fence_rejects_request_routed_before_drain`。
- **只等 in-flight 归零。** 异步 KV 传输（P/D）或共享前缀的引用还在，提前释放 GPU 会让对端读到被回收的显存。`test_drain_waits_for_inflight_and_kv_refs`。
- **重复调用重置截止时间。** 控制器会重试；每次重试都把截止时间往后推，drain 就永远结束不了。`test_begin_drain_is_idempotent_and_keeps_deadline`。
- **没有超时。** 一个卡住的长请求让升级无限期挂起。
- **超时后假装是优雅退出。** 不记录中止数，就看不到 drain 策略的真实代价。
- **QUIESCENT 后还接受 KV 引用。** 等于在锁门后又往柜台寄存东西。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
w = Worker(); t = w.ticket()
w.admit(t); w.admit(t); w.acquire_kv(); late = w.ticket()
w.begin_drain(0, 60)       # True, state DRAINING, epoch 1
w.admit(late)              # False (fence)
w.finish(); w.finish()     # state still DRAINING (a KV reference is out)
w.release_kv()             # state QUIESCENT
w.terminate()              # True
```

#### 关键问题

1. 为什么栅栏要放在 worker 侧？
2. KV 引用会来自哪些地方？
3. 超时之后为什么要进入 QUIESCENT 而不是直接 TERMINATED？
:::

::: hint 2 思路与常见坑
- `admit`：状态必须是 SERVING，票据必须等于 epoch。
- `finish` / `release_kv`：计数为 0 时返回 False；减一后调 `_maybe_quiescent()`。
- `acquire_kv`：只在 SERVING / DRAINING 时加一。
- `begin_drain`：TERMINATED 返回 False；非 SERVING 直接返回 True；否则 epoch + 1、设截止时间、`_go("DRAINING")`、`_maybe_quiescent()`。
- `tick`：先看能否 QUIESCENT；否则到期就记录 aborted、清零、`_go("QUIESCENT")`；返回事件列表。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 路由状态是分布式、最终一致的：多个 router 副本、网络上的请求、缓存的端点列表，都可能在 drain 开始之后把请求送过来。只有 worker 自己能对“我还接不接”给出权威答案，epoch 让它能区分“drain 之前的承诺”和“之后的新请求”。
2. P/D 分离时 prefill worker 的 KV 正在被传给 decode worker；请求迁移时目标端在读源端的 KV；前缀共享时别的请求还引用着这些块。在传输确认完成、对端拿到所有权之前释放，对端读到的是被回收的显存。
3. 超时只是强制结束了请求，还要让清理（释放块、上报）跑完，状态机才能统一地从 QUIESCENT 走到 TERMINATED；这样 terminate 只有一个合法前驱，审计和测试都简单。
:::
:::

## 参考解

::: solution solutions/d3_drain_lifecycle.py
{{code: solutions/d3_drain_lifecycle.py}}
:::

## 面试官追问 & 对照源码

- **“drain 超时设多少？”** 至少覆盖 p99 的生成时长；长上下文池要更长。lab 用 `terminationGracePeriodSeconds: 45` 加 vLLM `--shutdown-timeout=30`：引擎停止接新请求，最多等 30 秒让在途请求完成。
- **“能不能把在途请求迁移走而不是等？”** 可以，但要恢复请求 ID、已生成的 token、采样状态、流的序号，以及 KV（不兼容时重新 prefill）；精确一次的流式输出需要序号和栅栏防止重复。默认还是原地 drain 最可靠。
- **“和 Argo Rollouts 怎么配合？”** Rollouts 管版本推进和缩容；推理平台负责“这个 worker 现在能不能被缩掉”。两者之间要有一个明确的接口：Rollouts 等平台报告 QUIESCENT 再删 pod，而不是各自操作同一批 pod。
