lede: 离线评估和路由学习只和日志一样可信。这一题把决策行和结果行 join 成训练样本，并在训练之前用一组闸门拦下未来信息泄漏、不合法的动作、重复和缺失。
# E1 · Experience 数据闸门：join、泄漏、合法动作、截尾

## 题面速览

- **在系统中的位置**：router 在选定 worker 时写一条**决策行**（当时已知的特征、候选集、动作和它的概率），在响应结束时写一条**结果行**（TTFT、token 数、状态）。lab 的学习流水线先 join 两者，再过闸门，过了才训练（`evolve/data/episodes.py`、`validate.py`）。
- **你要实现**：`build`、`gate`、`chrono_split`。`FAIL`（算失败的状态）和 `FORBIDDEN`（只在结束后才知道的字段名）已经给出。
- **难点在这几条规则**：
  1. 按 `(request_id, attempt)` join：重试的每一次是一条独立的样本。
  2. 没有动作的决策（准入拒绝）进 `safety`，不进训练行，但不能丢。
  3. 客户端取消和缺少结果都算**截尾**：保留这一行，奖励为 None。
  4. 五个硬闸门（join 覆盖率、时间泄漏、禁止特征、动作合法、重复结果）和一个软闸门（propensity）。
  5. 按时间切分，切分点之间留空隙。

**验收要点**：奖励与排序 · 失败、截尾、拒绝 · 重试分开 join、重复被计数 · 干净的随机日志通过 · 确定性日志通过硬闸门但 propensity 不过 · 每个硬闸门各自抓住对应的问题 · 空数据集不通过 · 时间切分带空隙

## 直觉与类比

::: callout analogy 考试作弊检查
训练数据就像一份试卷和答案。决策行是“考生当时看到的题目”，结果行是“标准答案”。如果题目里混进了答案（真实输出长度、实际 TTFT 出现在特征里），模型的高分毫无意义。如果考生写的答案根本不在选项里（动作不在候选集），说明记录坏了。缺考的（客户端取消）不能记零分，交白卷的（失败）才记负分。还要用“下一次考试”（时间上靠后的数据）来检验，而不是从同一次考试里随机抽题。
:::

## 图解：两行 join 成一条样本

::: flow 决策 + 结果 → 样本 → 闸门
cfg cw=200 rh=100 nw=164
n dec 0 0 "决策行" "特征 · 候选 · 动作 · p" k=acc
n out 0 1 "结果行" "状态 · TTFT · token" k=teal
n row 1 0.5 "样本" "reward / censored" k=vio
n safe 1 1.5 "safety" "被拒绝的请求" k=warn
n gate 2 0.5 "gate" "5 硬 + 1 软" k=todo
n split 3 0.5 "时间切分" "train / val / test" k=pass
e dec -> row
e out -> row
e dec:b -> safe:l dash
e row -> gate
e gate -> split
cap: 决策行在结果出现之前就已经写出去了，所以从结构上不可能包含结果；闸门再检查一遍时间戳和字段名，防止有人在特征工程时把结果“补”进去。
:::

## 逐步演示

::: steps 5 条决策、5 条结果，SLO：TTFT ≤ 1 s
::: flow
cfg cw=150 rh=84 nw=120
n a 0 0 "a" "ok 0.3 s" k=pass
n b 1 0 "b" "ok 1.4 s" k=warn
n c 2 0 "c" "upstream_cut" k=todo
n d 3 0 "d" "被拒绝" k=ghost
n e 4 0 "e" "client_cancel" k=vio
:::
--- step join {hl=a,b,c}
a：达标，奖励 1.0。b：成功但 TTFT 1.4 s，奖励 0.0。c：流中途断开，失败，奖励 −1.0。
--- step 拒绝和截尾 {hl=d,e}
d 没有动作，进 `safety = [{'request_id': 'd', 'reason': 'queue_full'}]`。e 是客户端取消，`censored = True`，奖励 None。另有一条结果没有对应的决策：`orphans = 1`。
--- step 闸门 {hl=a,b,c,e}
所有硬闸门通过；propensity 全是 0.5，确定性占比 0，软闸门也通过。
--- step 在特征里加一个 osl {hl=a}
`forbidden_features = ['osl']`，`ok = False`。真实输出长度只有生成结束才知道，不能作为路由时刻的特征。
:::

## 易错点

- **只按 request_id join。** 重试的两次尝试混在一起，第一次的连接错误被算到第二次成功的动作上。`test_attempts_join_separately_and_duplicates_are_counted`。
- **丢掉被拒绝和失败的请求。** 模型会以为系统从不过载、从不失败。`test_failures_censoring_and_rejections`。
- **把取消当失败。** 客户端为什么走掉和你的动作无关；记成 −1 会让模型躲避恰好被取消的那类动作。
- **只检查字段名、不检查时间戳。** 一个“看起来合法”的特征（比如队列长度）如果是在决策之后采的，同样是泄漏。
- **随机切分。** 相隔几秒的请求面对的是同一个队列状态，测试集里的样本在训练集里几乎都有“双胞胎”，评估会严重高估。`test_chrono_split_has_gaps_and_order`。
- **确定性日志直接拒绝。** 它们仍然可以用来训练预测器和做校准，只是不能用来评估另一个策略（E2），所以只标记、不拒绝。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
ds = build(decisions, outcomes, slo_ttft=1.0)
[(r["request_id"], r["status"], r["censored"], r["reward"]) for r in ds["rows"]]
# [('a', 'ok', False, 1.0), ('b', 'ok', False, 0.0),
#  ('c', 'upstream_cut', False, -1.0), ('e', 'client_cancel', True, None)]
ds["safety"], ds["orphans"]          # ([{'request_id': 'd', 'reason': 'queue_full'}], 1)
gate(ds)["ok"]                       # True
```

#### 关键问题

1. 为什么决策行和结果行要分开写，而不是请求结束后写一整行？
2. 为什么要记录 propensity？
3. 截尾的样本为什么保留但不给奖励？
4. 时间切分为什么要留空隙？
:::

::: hint 2 思路与常见坑
- `build`：先把结果按键分组（一个键可能有多条，用来数重复）；遍历决策：无动作进 safety；有动作取第一条结果，算 status / censored / failed / reward；最后按时间排序，数 orphans 和 duplicates。
- `gate`：每个检查放成 `{"ok", "value", "hard"}`；总的 `ok` 只看 hard 的。
- `chrono_split`：先排序，算两个切分点 a、b，再按带半个空隙的区间筛选。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 写一整行时，所有字段都在“结束之后”才确定，很容易把结束后才知道的东西当成特征。分开写，决策行写出时结果还不存在，泄漏在结构上就不可能。
2. 离线评估另一个策略时，每条样本要按“新策略选这个动作的概率 / 旧策略选它的概率”加权；没有旧策略的概率，就无法纠正日志里的选择偏差（E2）。
3. 它们说明这个请求被路由过、占用过资源，对覆盖率和安全统计有用；但结果不是由服务质量决定的，给任何奖励都会引入偏差。
4. 切分点附近的请求在时间上重叠：训练集最后几秒的请求和测试集最前几秒的请求共享同一个队列、同一批在途请求。空隙把这种关联切断，测试结果才接近“部署到未来”的表现。
:::
:::

## 参考解

::: solution solutions/e1_experience_gate.py
{{code: solutions/e1_experience_gate.py}}
:::

## 面试官追问 & 对照源码

- **“特征快照记什么？”** 每个候选 worker 当时的在途数、排队、KV 使用率、预测的前缀命中，以及每个值的时间戳（`feature_ts`）。只记被选中的那台，就无法评估“如果选另一台会怎样”。
- **“奖励为什么是 −1 / 0 / 1 这么粗？”** 先用简单、有界、版本化的奖励，避免一个 60 秒的异常值主导线性模型；改奖励定义时要升版本，旧数据要么重算要么不混用。
- **“request-level 的样本有什么根本局限？”** 一个动作会影响之后到达的请求（把请求都堆到一台上会让后面的请求变慢），request-level 的奖励看不到这一点。lab 的模拟器量化了它：离线评估把一个让系统变差的策略排在了第一（E2 的追问）。
