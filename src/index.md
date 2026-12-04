## 怎么用

每道题复刻生产级 LLM 推理云里的一个核心机制，纯 Python，只需要 CPU，每道题的测试在一秒内跑完。

```bash
python3 -m venv .venv && .venv/bin/pip install pytest
./check.sh a1                 # 测你写的 mine/a1_filter_score_pick.py
./check.sh a1 --solutions     # 测参考解
./check.sh all                # 全部
```

1. **先读知识页**（10–15 分钟）：[总览](knowledge/overview.html) 讲全局和每层的职责，[路由与引擎](knowledge/routing-and-engine.html)、[运营与发布](knowledge/operations.html)、[学习闭环](knowledge/learning-loop.html) 分别对应各个 track。
2. **读题目的讲解页**：题面速览、类比、图解、逐步演示和易错点。
3. **在 `mine/` 里实现**，限时为卡片上的分钟数。卡住 10–15 分钟再看提示：L1 给方向，L2 拆步骤，L3 接近答案。
4. **跑测试**，然后对照带注释的参考解，最后过一遍“面试官追问 & 对照源码”。

## 建议顺序

- **Track A → B** 是主线：先会选 worker，再理解 worker 里面发生什么。B2（一步调度）最难，建议放在 B1 之后。
- **Track C** 可以随时插入，都是算术，适合面试前快速过一遍。
- **Track D** 依赖 C1 的指标定义；D2 会用到 B4 的可行性思路。
- **Track E** 依赖 C1（奖励的定义）和 A1（为什么学习策略只能在过滤后的候选里选）。

## 环境与版本

源码链接固定在 vLLM `5e65d6b`、NVIDIA Dynamo `681b456`、Argo Rollouts `fe3a84d`。题目和讲解里引用的实测数字来自作者在单张 RTX 5090 上用 k3d 搭的推理云（vLLM 0.34、Qwen3-1.7B、2 个副本），这些数字说明现象和量级，不代表任何特定硬件或引擎的默认值。
