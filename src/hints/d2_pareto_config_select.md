lede: 几个候选引擎配置，每个在隔离 worker 上重复测了几次。先按最坏的一次判断约束，再在可行的里面按 goodput 选，同时给出 Pareto 前沿供人取舍。
# D2 · 噪声下的约束 + Pareto 配置选择

## 题面速览

- **在系统中的位置**：Worker Optimizer 的最后一步：从网格搜索（例如 `max_num_seqs ∈ {8,16,32,64}` × `max_num_batched_tokens ∈ {2048,…,16384}`）的 benchmark 结果里选出要上 canary 的配置。lab 的 E9 就是这条路径：`max-num-seqs` 从 64 改成 48，并排 benchmark 通过后滚动上线。
- **你要实现**：`aggregate`、`feasible`、`pareto_front`、`select`。
- **难点在这几条规则**：
  1. goodput 取非 OOM 运行的平均；延迟取所有运行里**最差**的一次。
  2. 约束按顺序检查：重复次数 → TTFT → TPOT → OOM 率，记录第一个失败原因。
  3. Pareto 前沿在三个方向上比较：goodput 越高越好、TTFT 越低越好、显存越少越好。
  4. 选择：goodput 最高；平局看 TTFT，再看名字。

**验收要点**：聚合用最坏延迟且 OOM 不计入 goodput · 吞吐最高的输给约束 · 一次坏的重复让配置不可行 · 重复次数不足 · 平局规则 · Pareto 前沿

## 直觉与类比

::: callout analogy 招聘时看候选人的最差表现
三轮面试里有一轮发挥失常（TTFT 超了），对于一个“必须稳定”的岗位，这就足以不录用，平均分再高也不行。能力最强但有违规记录的（OOM）直接排除。剩下的人按能力（goodput）排；但给老板汇报时要把“能力更强但要价更高”（显存更多）和“能力稍弱但便宜”的都列出来（Pareto 前沿），让人做取舍。
:::

## 图解：从运行记录到选择

::: flow 聚合 → 约束 → 前沿 → 选择
cfg cw=200 rh=100 nw=164
n runs 0 0 "benchmark 运行" "每配置重复 N 次" k=dark
n agg 1 0 "aggregate" "均值 goodput · 最坏延迟" k=acc
n feas 2 0 "约束" "runs→ttft→tpot→oom" k=warn
n front 3 0 "Pareto 前沿" "给人看" k=vio
n pick 3 1 "choice" "goodput 最高" k=pass
n rej 2 1 "rejected" "第一个失败原因" k=todo
e runs -> agg
e agg -> feas
e feas -> front
e feas:b -> rej:t
e front -> pick dash
cap: 自动选择只是前沿上的一个点；前沿本身说明了代价：“多 8% goodput 要多 3 GiB 显存”这种信息只有人能拍板。
:::

## 逐步演示

::: steps 5 个配置，约束：TTFT p95 ≤ 500 ms、TPOT p95 ≤ 50 ms、不允许 OOM、至少 3 次
::: flow
cfg cw=150 rh=84 nw=120
n A 0 0 "A" "~800" k=acc
n B 1 0 "B" "~950" k=acc
n C 2 0 "C" "~1000" k=acc
n D 3 0 "D" "~760" k=acc
n E 4 0 "E" "~880" k=acc
:::
--- step B：TPOT 超标 {hl=B}
三次 TPOT 是 55、52、54，最坏 55 > 50，`rejected['B'] = 'tpot'`。
--- step C：有一次 OOM {hl=C}
吞吐最高（约 1000），但第二次 OOM，OOM 率 1/3 > 0，`'oom'`。
--- step E：一次坏的重复 {hl=E}
TTFT 是 350、370、520，平均 413 看起来没问题，最坏 520 超标，`'ttft'`。
--- step 选择 {hl=A,D}
可行的只有 A（goodput 800，显存 9）和 D（760，显存 8），两者互不支配，前沿是 `['A', 'D']`；按 goodput 选 **A**。
:::

## 易错点

- **按平均延迟判断约束。** 偶尔超标的配置上线后会偶尔违反 SLO。`test_one_bad_repeat_makes_a_config_infeasible`。
- **把 OOM 的运行算成 0 goodput 再平均。** “三次里崩一次”被稀释成“慢一点”。OOM 单独作为约束。`test_aggregate_uses_worst_case_latency_and_excludes_oom_from_goodput`。
- **吞吐最高者胜出。** 违反约束的配置不能因为指标好而被选中。`test_highest_throughput_loses_to_constraints`。
- **一次运行就下结论。** 至少要有指定次数的重复，否则方差未知。
- **把所有指标加权求和。** 收益会抵消安全约束，也丢掉了前沿上的取舍信息。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
select(runs, {"min_runs": 3, "ttft_p95": 500, "tpot_p95": 50, "max_oom_rate": 0.0})
# {'choice': 'A', 'feasible': ['A', 'D'], 'front': ['A', 'D'],
#  'rejected': {'B': 'tpot', 'C': 'oom', 'E': 'ttft'}}
```

#### 关键问题

1. 为什么约束用最坏值，目标用平均值？
2. benchmark 在什么条件下才可比？
3. Pareto 前沿和单一选择分别给谁用？
:::

::: hint 2 思路与常见坑
- `aggregate`：按 config 分组；`ok = [非 OOM 的运行]`；goodput 取 ok 的平均（没有则 0），延迟取 ok 的最大（没有则 inf），OOM 率 = 1 − len(ok)/n，显存取最大。
- 写一个 `_reason(agg, c)` 返回第一个失败原因或 None，`feasible` 和 `select` 都用它。
- `pareto_front`：两两比较，`dominates(a, b)` = 三个方向都不差且至少一个更好。
- `select`：可行集排序；`choice` 用 `(−goodput, ttft, name)` 取最小。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 约束是“每次都要满足”的承诺，最坏值（重复多时用上分位数或 bootstrap 上界）才是对噪声保守的读法；目标是“长期平均能拿到多少”，平均值是无偏估计。
2. 同一个 Worker Revision 的其他部分（模型 revision、引擎版本、硬件）固定，同一条 trace、同样的预热，候选在隔离的 worker 上跑，不与生产流量抢 GPU。lab 只有一张卡，并排 benchmark 时 canary 和 stable 同时承受同样的干扰，这是单卡上能做到的最接近“隔离”的方式，文档里要写明。
3. 前沿给人：它展示了必须由业务判断的取舍。单一选择给自动化：它在约束内按预先约定的目标挑一个，进入 canary 再由线上数据确认。
:::
:::

## 参考解

::: solution solutions/d2_pareto_config_select.py
{{code: solutions/d2_pareto_config_select.py}}
:::

## 面试官追问 & 对照源码

- **“网格太大怎么办？”** 先用可行性检查（B4）裁掉不能启动的组合，再做小网格；结果稳定后用 Bayesian optimization 减少昂贵的 benchmark 次数。一开始就上 RL 搜索全部 vLLM 参数是反模式。
- **“benchmark 赢了，线上会不会输？”** 会：benchmark 的 trace 可能不代表线上流量，或者候选与其他 worker 共享资源。所以选择之后还有 canary（D4），而且 canary 的分析窗口要覆盖流量高峰。
- **“3 次重复够吗？”** 不够得出精确的置信区间，只够排除明显不稳定的配置。重要决策用更多重复，并报告置信区间和样本数。
