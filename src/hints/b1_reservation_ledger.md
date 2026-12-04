lede: 准入预约看起来只是 reserved += n，真正的难点是三种故障：并发超卖、请求方崩溃后的泄漏、worker 重启后迟到的释放消息。
# B1 · 原子准入账本：预留、lease 过期回收、epoch fencing

## 题面速览

- **在系统中的位置**：请求被路由到 worker 之前，先在该 worker 的账本上订好它要用的 KV block。Dynamo 的 slot tracker 按 worker 记这笔账（[[dynamo:lib/router/slot-tracker/src/booking.rs|booking.rs]]），lab 的 router 用每个 worker 的 `reserved_kv` 计数。
- **你要实现**：`try_reserve`、`renew`、`release`、`reap`、`bump_epoch`。构造函数和三个只读属性已经给出。
- **难点在这几条规则**：
  1. 先检查、后写入：任何一条不满足，状态完全不变。
  2. 预约带租约：`expires_at = now + lease_s`，`reap(now)` 回收 `expires_at < now` 的预约。
  3. 预约记录它的 epoch；`release` 的 epoch 不匹配就拒绝。
  4. `bump_epoch()` 表示 worker 重启：清空所有预约，旧 epoch 的预约和释放都被拒绝。

**验收要点**：满了就失败且无副作用 · 重复与负数请求不改状态 · 0 块预约在满载时也允许 · release 幂等 · 租约过期回收与续约 · epoch 清空并隔离迟到消息 · 5000 次随机操作下 0 ≤ reserved ≤ capacity 且等于活跃预约之和

## 直觉与类比

::: callout analogy 餐厅订位本
订位本（账本）上写着每桌订了几个座。领位员先看剩余座位够不够，够了才落笔，不会先写一半再发现不够（原子性）。订位只保留 15 分钟，客人没来就划掉（租约）。如果餐厅装修后重新开业（epoch +1），旧订位本作废；有人拿着装修前的订位条来说“我取消”，领位员看日期不对，不能拿它去划掉新本子上同名客人的订位（fencing）。
:::

## 图解：一笔预约的生命周期

::: flow 预约的三种结束方式
cfg cw=200 rh=100 nw=164
n try 0 0 "try_reserve" "检查全部通过才写" k=acc
n live 1 0 "活跃预约" "blocks, expires, epoch" k=teal
n rel 2 0 "release" "epoch 必须匹配" k=pass
n reap 2 1 "reap" "租约过期回收" k=warn
n bump 1 1 "bump_epoch" "worker 重启，全部清空" k=todo
e try -> live
e live -> rel
e live:b -> reap:l
e bump -> live dash
cap: 不变量：`reserved` 永远等于活跃预约的块数之和，且 0 ≤ reserved ≤ capacity。三种结束方式分别对应正常完成、请求方失联、worker 失忆。
:::

## 逐步演示

::: steps capacity = 100
::: flow
cfg cw=190 rh=84 nw=150
n led 0 0 "账本" "capacity 100" k=teal
n a 1 0 "a" "60 块" k=acc
n b 2 0 "b" "40 块，租约 10 s" k=warn
e led -> a
e a -> b dash
:::
--- step 预约 a=60、b=50 {hl=led,a}
`try_reserve("a", 60, 0, 30, 0)` → True；`try_reserve("b", 50, 0, 30, 0)` → False（60+50 > 100），账本不变。
--- step 改订 b=40，租约 10 s {hl=b}
→ True，free = 0。
--- step t=10.5 reap {hl=b,led}
b 的租约 10 秒前就该续了：`reap(10.5)` → `['b']`，free = 40。
--- step worker 重启 {hl=led}
`bump_epoch()` → 1，所有预约清空。迟到的 `release("a", 0)` → False。
--- step 客户端用同一个 id 重试 {hl=a}
`try_reserve("a", 70, 11, 30, 0)` → False（router 还停在旧 epoch）；`try_reserve("a", 70, 11, 30, 1)` → True，reserved = 70。
:::

## 易错点

- **检查和写入分两步。** 真实系统里两个请求会同时看到“还剩 10 块”，各订 8 块。单线程练习里它表现为“先改状态再发现不够”。`test_reserve_until_full_then_fail_without_side_effects`。
- **没有租约。** 一条丢失的 release 消息会让这块容量永远泄漏，worker 慢慢被“幽灵预约”占满，最后什么都不收。`test_lease_expiry_reclaims_leaks_and_renew_extends`。
- **用 `<=` 判断过期。** 恰好等于 `expires_at` 还没过期。
- **release 不检查 epoch。** 客户端重试常常复用 request id。重启前的那次 release 晚到，会把重启后新订的预约划掉，账本少记，接着超卖。`test_epoch_bump_drops_bookings_and_fences_stale_messages`。
- **把 0 块预约当错误。** 0 块是合法的（例如完全命中缓存的请求），满载时也应当允许。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
L = Ledger(100)
L.try_reserve("a", 60, 0, 30, 0)      # True
L.try_reserve("b", 50, 0, 30, 0)      # False, nothing changed
L.try_reserve("b", 40, 0, 10, 0)      # True, free 0
L.reap(10.5)                          # ['b'], free 40
L.bump_epoch()                        # 1
L.release("a", 0)                     # False  (late message from before the restart)
L.try_reserve("a", 70, 11, 30, 1)     # True,  reserved 70
```

#### 关键问题

1. 在多线程或多副本的真实系统里，“先检查、后写入”靠什么保证？
2. 租约太短和太长各有什么代价？
3. 为什么重启要升 epoch，而不是简单地清空账本？
:::

::: hint 2 思路与常见坑
- 状态：`_book: {req: (blocks, expires_at, epoch)}` 加一个 `_reserved` 计数（或每次求和）。
- `try_reserve`：依次检查 `blocks < 0`、重复 id、`epoch != self._epoch`、容量；全部通过才写入。
- `renew`：存在才更新 `expires_at`，块数和 epoch 不变。
- `release`：存在且 epoch 相等才删除并减计数。
- `reap`：先收集 `exp < now` 的 id（排序），再逐个删除。
- `bump_epoch`：`epoch += 1`，清空，计数归零，返回新 epoch。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 同一把锁里完成检查和写入，或者对计数器做 compare-and-swap；跨副本时预约由 worker（或其唯一的 owner）裁决，router 只是提议。Dynamo 的 slot tracker 在副本之间同步预约，正是为了让多个 router 看到同一本账。
2. 太短：慢的长流式请求还在跑就被回收，账本少记，开始超卖；所以长请求必须定期 `renew`。太长：请求方崩溃后容量要很久才回来。常见做法是租约 = 几个心跳周期，流式响应每发一段续一次。
3. 清空只能处理“重启那一刻”的状态，处理不了重启之后才到的旧消息。epoch 让每条消息自带“它属于哪个世界”，worker 可以安全地丢弃旧世界的消息。这和分布式锁里的 fencing token 是同一个思想。
:::
:::

## 参考解

::: solution solutions/b1_reservation_ledger.py
{{code: solutions/b1_reservation_ledger.py}}
:::

## 面试官追问 & 对照源码

- **“预约的块数从哪来？”** 到达时只知道 prompt 长度和上限，真实输出长度未知。B3 讲怎么用分位数预测来定这个数字。
- **“账本和引擎自己的 KV 管理重复吗？”** 引擎（vLLM 的 block pool）管理的是已经在跑的请求；账本管理的是“已经决定送过来、还没开始跑”的请求，防止 router 一次性塞进去超出引擎能承受的量。两者不一致时以引擎为准，账本只是保守估计。
- **“router 有多个副本怎么办？”** 要么由 worker 自己做准入（单一裁决者），要么副本之间同步预约（Dynamo 的 [[dynamo:lib/router/slot-tracker/src/replica_sync.rs|replica_sync.rs]]）。追问时说出“谁是这笔账的唯一 owner”。
