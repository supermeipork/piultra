# PiUltra

**What should a coding agent do when its second patch makes things worse?** PiUltra tests changes to Ascend kernels, keeps the better patch and records why the next one failed.

<p align="center">
  <a href="engine/tests/test_apex.py#L214-L250" title="Replay the two-patch test"><picture><source media="(prefers-reduced-motion: reduce)" srcset="https://cdn.jsdelivr.net/gh/supermeipork/piultra@4fa28f7d708fbe0c74f685c51a3d1bc89ffe64ab/docs/still/rollback.svg"><img width="100%" src="https://cdn.jsdelivr.net/gh/supermeipork/piultra@4fa28f7d708fbe0c74f685c51a3d1bc89ffe64ab/docs/rollback.svg" alt="A simulated run starts at 75.0. The agent keeps a patch scoring 78.5, rejects a second scoring 74.0 and restores 78.5. 这是模拟评分。"></picture></a>
</p>

在这次模拟中，第一版补丁把评分从 75 提到 78.5，第二版又降到 74。控制器回滚第二版，保留第一版。**两轮用完了，任务就算完成了吗？** 测试里的答案是 `INCOMPLETE`。

PiUltra 用 Python 控制昇腾算子的迭代过程。模型提出修改，控制器检查可编辑范围、执行评测并决定保留或回滚。点击上图可查看测试里的模拟返回值和最终断言。

[运行样例](#在本地重放两轮) · [控制器](engine/ascend_apex/loop.py) · [停止条件](engine/ascend_apex/ledger.py) · [参考算子](reference_champion/confusion_transpose_d_7files)

## 在本地重放两轮

Run this offline test from the project root on Linux or WSL with Python 3.12 and Git. It uses a temporary repository and mock scores.

从项目根目录运行下面的测试。无需登录模型服务、连接 NPU 或提交比赛代码。

```bash
cd engine
python3 -m unittest discover -s tests -k test_autonomous_loop -v
```

| 阶段 | 模拟评分 | 控制器的决定 |
| --- | ---: | --- |
| 基线 | 75.0 | 记录初始版本，测试文件中为 `value = 1` |
| 第一轮 | 78.5 | 完整性检查通过，提交 `value = 2` |
| 第二轮 | 74.0 | 回滚 `value = 99`，保留上一轮提交 |
| 达到两轮上限 | 78.5 | 返回 `INCOMPLETE`，记录未生效的假设 |

[测试末尾的断言](engine/tests/test_apex.py#L214-L250)同时检查工作区内容、最佳模拟分、停止状态、一条保留记录和一条失败记录。这些数字只用于验证控制流。

## 一次修改如何落到代码上

1. **限制模型能改什么。** [动作分发](engine/ascend_apex/loop.py#L482-L539)区分补丁、微基准、参数扫描和请求提交。补丁要命中[指定的 7 个文件](engine/ascend_apex/__init__.py)，替换片段需要唯一匹配。
2. **决定是否保留。** [补丁处理](engine/ascend_apex/core.py)先检查文件和匹配条件，再写入。控制器结合评测结果与完整性检查作决定。失败的尝试进入 `negative_evidence`，供后续回合参考。
3. **分清结果来自哪里。** [实验记录](engine/ascend_apex/ledger.py)将本地评分、完整性检查与正式回执分开存储。即使本地给出满分，或者旧版本拿到满分，当前版本也不能据此宣布成功。

### 什么时候可以停

| [判定状态](engine/ascend_apex/ledger.py#L114-L186) | 需要的证据 |
| --- | --- |
| `OFFICIAL_100_VERIFIED` | 当前源码指纹匹配正式回执，状态为 Pass 且分数至少为 100 |
| `OPTIMAL_IN_SEARCH_SPACE` | 调用方明确告知已穷举指定的有限候选集 |
| `NEAR_MEASURED_BOUND` | 提供的实测差距落在噪声阈值内 |
| `INCOMPLETE` | 达到轮次或时间上限，仍缺少上述证据 |

## 测试与真机运行

在 `engine/` 下执行完整测试需要 Linux、Git 和能创建用户命名空间的 Bubblewrap。可以先单独运行上面的两轮测试。

```bash
python3 -m unittest discover -s tests -v
python3 apex_cli.py --help
```

[9 个测试](engine/tests/test_apex.py)还覆盖路径检查、歧义替换、回滚、来源区分和隔离环境。真机评测另需配置 Ascend 910B4、CANN 9.1.0、SSH 和本地依赖。先检查 [core.py 中的路径](engine/ascend_apex/core.py#L18-L26)、模型配置和账户权限。建议在独立工作副本中运行，自动循环可能创建提交或回滚文件。

<details>
<summary>安装脚本、测量记录和相关工具</summary>

[install.sh](install.sh) 会创建 `~/.local/bin/apex` 链接、运行测试，并复制规则到 Pi 和 Claude 的用户配置目录，可能覆盖同名文件。阅读脚本后再决定是否安装。只运行测试可跳过安装。

- [硬件测量笔记](knowledge/PHYSICS_AND_LAWS.md)与[新算子实验流程](knowledge/PLAYBOOK_NEW_OPERATOR.md)
- [Ascend Operator RAG](https://github.com/supermeipork/ascend-operator-rag) 提供 API 声明、代码检索和静态检查
- [CANNSubmit MCP](https://github.com/supermeipork/cannsubmit-mcp) 提供提交和按回执查询的独立接口

</details>
