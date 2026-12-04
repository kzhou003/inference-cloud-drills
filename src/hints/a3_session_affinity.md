lede: 多轮会话应该回到持有它 KV 的那台 worker，但亲和只是偏好：不健康就换绑，过载就临时分流，空闲太久就忘掉，流式响应没结束就不能忘。
# A3 · 会话软亲和：TTL 绑定、流式 lease、spill 与 failover

## 题面速览

- **在系统中的位置**：Agent 和多轮聊天每一轮都把更长的历史重新发一遍；送回同一台 worker，前缀几乎全部命中。Dynamo 在选 worker 之前先查会话绑定表（[[dynamo:lib/router/session-affinity/src/lib.rs|session-affinity]]）：新会话绑定到第一次服务它的 worker，TTL 内持续有效，流式响应期间由 lease 保活，绑定带版本号以便 router 副本合并。
- **你要实现**：`rendezvous`、`AffinityTable.route / open_lease / close_lease / expire`。`stable_hash`、构造函数和 `binding()` 已经给出。
- **难点在这几条规则**：
  1. 新会话或换绑：在**负载未满**的健康 worker 里用 rendezvous 选；都满了才在全部健康 worker 里选。
  2. 绑定的 worker 不健康 → **换绑**（version + 1，原因 `failover`）。
  3. 绑定的 worker 过载 → 这一次去别处，**绑定不变**（原因 `spill`）。
  4. 有 lease 或 `now − last_seen ≤ ttl` 才算活；`hit` 和 `spill` 刷新 `last_seen`。
  5. 版本号跨过期继续递增。

**验收要点**：rendezvous 稳定且最小扰动 · new → hit 与版本 · 新会话避开满载 worker · spill 不改绑定、负载回落后回家 · 全满时留在原处 · failover 换绑并升版本 · TTL 与 lease · 过期后按新会话处理且版本更高 · lease 边界 · 无健康 worker 报错

## 直觉与类比

::: callout analogy 常去的理发店
你有一位固定的理发师（绑定），他记得你的发型（KV 缓存）。他今天排满了，你就临时找隔壁的师傅剪一次（spill），但下次还是先找他；他离职了，你才正式换一位固定理发师（failover，版本 +1）。半年没去，店里就不再记得你（TTL 过期）。不过只要你还坐在椅子上（lease：流式响应没结束），无论多久都不会被“忘掉”。
:::

## 图解：route() 的四个分支

::: flow 一次 route 的决策
cfg cw=180 rh=100 nw=150
n in 0 0.5 "route(session)" "loads, max_load" k=dark
n live 1 0.5 "绑定还活着？" "lease 或 TTL 内" k=warn
n new 2 0 "new / failover" "rendezvous 选" k=acc
n hit 3 0.5 "hit" "回到原 worker" k=pass
n spill 3 1.3 "spill" "这次去别处" k=vio
e in -> live
e live -> new "否"
e live -> hit "健康未满"
e live:b -> spill:l "过载"
cap: “否”分支包括两种情况：绑定已失效（新会话），或原 worker 不在 `loads` 里（不健康，failover，版本 +1）。spill 不改绑定，这是“软”亲和的核心：过载通常很短，换绑会让会话在两台 worker 之间来回跳，两边的缓存都浪费。
:::

## 逐步演示

::: steps 会话 chat-42，3 台 worker，max_load = 8，TTL = 30 s
::: flow
cfg cw=180 rh=84 nw=140
n w0 0 0 "w0" "" k=acc
n w1 1 0 "w1" "" k=acc
n w2 2 0 "w2" "" k=acc
n tb 1 1 "绑定表" "chat-42 →" k=teal
e w1:b -> tb:t
:::
--- step t=0 新会话 {hl=w1,tb}
rendezvous 选中 `w1`：返回 `('w1', 'new')`，绑定 `{worker: w1, version: 1}`。
--- step t=5 w1 满载 {hl=w0}
`w1` 的负载到 8，在其余未满的 worker 里用 rendezvous 选：`('w0', 'spill')`。绑定仍是 `w1`，版本仍是 1，`last_seen = 5`。
--- step t=6 w1 恢复 {hl=w1}
负载降到 1：`('w1', 'hit')`。缓存还在 w1 上，回家。
--- step t=7 w1 下线 {hl=w0,tb}
`w1` 不在 `loads` 里：`('w0', 'failover')`，绑定变成 `{worker: w0, version: 2}`。
--- step t=38 expire {hl=tb}
没有 lease，`38 − 7 > 30`：`expire(38)` 返回 `['chat-42']`，绑定被删除。
:::

## 易错点

- **用 `hash(key) % N` 选 worker。** 扩缩一台 worker，几乎所有会话都换了地方，缓存同时失效。rendezvous 只移动原本落在那台 worker 上的会话。`test_rendezvous_is_stable_and_minimal_disruption`。
- **过载时换绑。** 会话在 worker 之间来回跳，每次跳都丢一次缓存。`test_spill_keeps_binding_and_returns_when_load_drops`。
- **把亲和当硬约束。** 绑定的 worker 挂了还坚持送过去 = 这个会话的所有请求失败。`test_failover_rebinds_and_bumps_version`。
- **只看 TTL、不看 lease。** 一个 5 分钟的长生成在第 30 秒被“过期”，下一轮被送去别处，缓存白白丢失。`test_ttl_expiry_and_lease_extension`。
- **过期后版本号从 1 重新开始。** 副本之间按版本合并，一个陈旧副本的“v1 → w0”可能覆盖你更新的绑定。`test_expired_binding_routes_as_new_with_higher_version`。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
t = AffinityTable(30); L = {"w0": 0, "w1": 0, "w2": 0}
t.route("chat-42", 0, L, 8)      # ('w1', 'new')
L["w1"] = 8
t.route("chat-42", 5, L, 8)      # ('w0', 'spill')   binding still w1, version 1
L["w1"] = 1
t.route("chat-42", 6, L, 8)      # ('w1', 'hit')
del L["w1"]
t.route("chat-42", 7, L, 8)      # ('w0', 'failover') binding w0, version 2
t.expire(38)                      # ['chat-42']
```

#### 关键问题

1. rendezvous 为什么比 `hash % N` 更适合做会话路由？
2. 过载时为什么不换绑？
3. lease 解决了 TTL 的什么问题？
4. 版本号用来干什么？
:::

::: hint 2 思路与常见坑
- `rendezvous`：`max(workers, key=lambda w: (stable_hash(key, w), w))`。
- `route`：
  1. `loads` 为空报错；`under = [w for w, n in loads.items() if n < max_load]`。
  2. 取绑定 `b`；不活（无 lease 且超过 TTL）就当作 `None`。
  3. `b is None` 或 `b["worker"] not in loads`：在 `under or list(loads)` 里 rendezvous，写入新绑定（version = 旧版本 + 1，leases 沿用旧值），原因 `new` 或 `failover`。
  4. 否则刷新 `last_seen`；未满返回 `hit`；满了在 `under` 中除自己以外的 worker 里 rendezvous，没有就留在原处，原因都是 `spill`。
- `expire`：先收集要删的 key（排序），再删，别在遍历字典时修改它。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 每个 key 对每台 worker 有一个独立的随机权重，选最大的那台。删掉一台，只有以它为最大的那些 key 需要重新选；加一台，只有新 worker 权重最大的那些 key 会迁移（大约 1/N）。`hash % N` 在 N 变化时几乎全部重新映射。
2. 过载通常是秒级的，缓存是分钟级的。换绑会让下一轮回不去，而原 worker 上的前缀 KV 还在；等它负载降下来，你又会因为“新绑定在别处”去别处。spill 只牺牲这一次的命中。
3. TTL 从上一次请求开始算，但一次很长的流式生成可能远远超过 TTL；如果在生成过程中过期，用户下一轮会被送到冷的 worker。lease 让“正在服务中”的会话永不过期。
4. 多个 router 副本各自维护绑定并互相广播；合并时版本高的胜出。版本单调递增（包括过期之后），才能保证陈旧消息不会覆盖新绑定。
:::
:::

## 参考解

::: solution solutions/a3_session_affinity.py
{{code: solutions/a3_session_affinity.py}}
:::

## 面试官追问 & 对照源码

- **“亲和和 KV-aware 路由冲突吗？”** 会话亲和是一个强先验：同一会话几乎必然命中原 worker。KV-aware 打分（A2）能得出同样结论，但需要准确的缓存索引；亲和表便宜得多。常见做法是亲和优先、但让 A2 的负载项在过载时否决它，也就是本题的 spill。
- **“热点会话怎么办？”** 一个超大客户的所有会话 rendezvous 到同一台 worker 时会打满它。spill 处理短时过载；长期热点要靠“有界负载的一致性哈希”（bounded-load consistent hashing）或把该租户拆到独立池。
- **“副本之间怎么同步？”** Dynamo 用 `AffinityBindingEvent` 广播绑定变化，按版本合并（[[dynamo:lib/router/session-affinity/src/lib.rs|lib.rs]] 模块注释）。追问时说清楚“最终一致 + 版本单调”比强一致便宜，而偶尔选错 worker 只损失一次缓存命中。
