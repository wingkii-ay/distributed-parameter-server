# 系统架构与核心机制

本文档是 [PROJECT_SPEC.md](../PROJECT_SPEC.md) 的架构摘要，供课程设计报告直接引用。
需求细节以规格书为准；测试覆盖见 [test-plan.md](test-plan.md)，实验数据见
[experiment.md](experiment.md)。

## 1. 项目需求与功能模块

| 模块 | 功能 |
|---|---|
| 数据集 | 程序生成 `y = 2x + 3 + ε`，固定种子；按 Worker 数均衡划分 |
| 本地模型 | 一元线性回归预测、平方损失、平均梯度计算 |
| 参数服务器 | 全局参数、梯度暂存、同步 Barrier、加权聚合、参数更新 |
| Worker | 获取参数、本地计算、提交梯度、使用返回参数继续下一轮 |
| 持久化 | 每轮原子保存 `latest.json`；启动恢复参数与轮次 |
| 观测 | 运行日志、逐轮 JSONL 指标、损失/耗时图表 |
| 测试与实验 | pytest 自动化测试、多进程训练/恢复验收、单/双 Worker 基准 |

## 2. 系统整体架构

```mermaid
flowchart TB
    subgraph PS["Parameter Server 进程"]
        RPC["gRPC Service"]
        TR["SynchronousTrainer<br/>参数 / Barrier / 聚合"]
        CK["CheckpointManager<br/>latest.json"]
        MT["MetricsWriter<br/>JSONL"]
        RPC --> TR
        TR --> CK
        TR --> MT
    end

    subgraph W1["Worker 1 进程"]
        D1["本地数据分片"]
        G1["损失 + 梯度计算"]
        D1 --> G1
    end

    subgraph W2["Worker 2 进程"]
        D2["本地数据分片"]
        G2["损失 + 梯度计算"]
        D2 --> G2
    end

    G1 <-->|"gRPC"| RPC
    G2 <-->|"gRPC"| RPC
```

三个进程具有独立生命周期，通过 `127.0.0.1` 上的 gRPC 通信；这是单机模拟，
不是真实多机部署。

## 3. Parameter Server 与 Worker 职责

**Parameter Server**

- 维护唯一的全局参数 `(w, b)`、当前 `round_id` 和学习率。
- 接收每个 Worker 每轮的梯度、样本数和本地损失；未收齐全部预期 Worker 前不更新参数。
- 按样本数加权聚合，执行一次梯度下降更新。
- 每轮成功更新后保存 Checkpoint 并写入逐轮指标，再唤醒等待中的 Worker。
- 提供 `GetTrainingStatus` 供测试、监控和实验查询。
- 不实现 Worker 动态加入/退出；预期 Worker 集合来自配置。

**Worker**

- 根据固定种子重建共享数据集，并取自己的分片（单 Worker 为全量）。
- 首轮通过 `GetParameters` 获取参数；后续轮次使用 `SubmitGradient` 返回的参数。
- 使用本轮更新前的参数计算本地损失与平均梯度，二者必须来自同一版本参数。
- 通过阻塞式 `SubmitGradient` 等待本轮结束；成功后用返回的新参数进入下一轮。
- 训练失败或超时时记录明确错误并退出，不自动重试。

## 4. RPC 接口

接口定义见 [proto/parameter_server.proto](../proto/parameter_server.proto)。

| RPC | 请求字段 | 返回字段 |
|---|---|---|
| `GetParameters` | `worker_id` | `weights`、`bias`、`round_id`、`learning_rate` |
| `SubmitGradient` | `worker_id`、`round_id`、`grad_w`、`grad_b`、`sample_count`、`local_loss` | `success`、`completed_round`、`updated_weights`、`updated_bias`、`error` |
| `GetTrainingStatus` | 无 | `round_id`、`submitted_worker_count`、`expected_worker_count`、`weights`、`bias`、`training_complete`、`training_failed`、`error` |

约定：

- `round_id` 是已完成的更新轮数，从 0 开始。
- `SubmitGradient` 阻塞到本轮完成或 Barrier 超时；客户端 deadline 为
  `barrier.timeout_seconds + rpc.submit_timeout_grace_seconds`，确保服务端先返回明确失败。
- 空/未知 `worker_id`、样本数 ≤ 0、NaN/Inf 等非法请求返回 gRPC `INVALID_ARGUMENT`。
- 非法轮次、超时、训练已失败等业务拒绝返回 `success=false` 与 `error`。

## 5. 一次同步训练轮次

```mermaid
sequenceDiagram
    participant W1 as Worker 1
    participant W2 as Worker 2
    participant PS as Parameter Server

    Note over W1,W2: 首轮：GetParameters；后续轮次使用上一轮返回值
    W1->>PS: SubmitGradient(round r, grad, samples, loss)
    Note over PS: 记录 W1 梯度，开始 Barrier 计时，等待
    W2->>PS: SubmitGradient(round r, grad, samples, loss)
    Note over PS: 收齐预期 Worker
    PS->>PS: 加权聚合 g、L<br/>θ ← θ − ηg<br/>保存 Checkpoint / 指标
    PS-->>W1: success, completed_round = r+1, 新参数
    PS-->>W2: success, completed_round = r+1, 新参数
```

只有 1 个 Worker 时，首次提交即完成一轮。所有等待者收到完全相同的新参数和新轮次。
Barrier 超时则不更新参数，训练标记失败，所有等待者收到错误。

## 6. Barrier 不变量

- 每个 Worker 每轮最多一次有效提交；重复提交不重复累计。
- 不同轮次的梯度不混合；提交的 `round_id` 必须等于当前轮次。
- 当前轮次所有梯度必须基于同一版本参数（由上一轮返回值保证）。
- 参数只在全部预期 Worker 提交后更新一次。
- 所有 Worker 进入下一轮时获得相同的新参数和 `completed_round`。
- 重复提交幂等：本轮进行中的重复提交等待本轮结果；已结束轮次的重复提交返回该轮记录的结果。
- 使用单个 `threading.Condition`（含锁）保护状态；最后一个提交者完成聚合并唤醒全部等待者。
- Barrier 从本轮第一个梯度到达时开始计时，默认 60 秒；超时是终态失败。

## 7. 梯度加权聚合

设 Worker `i` 的样本数为 `m_i`，本地平均梯度为 `g_i`，本地损失为 `L_i`：

$$
g = \frac{\sum_i m_i g_i}{\sum_i m_i}, \qquad
L = \frac{\sum_i m_i L_i}{\sum_i m_i}, \qquad
\theta \leftarrow \theta - \eta g
$$

本地损失和梯度使用本轮更新前的同一版本参数计算。加权平均使不同样本数的分片
合并后与全量数据梯度一致；测试中分片聚合与全量梯度的误差 < 1e-12。

## 8. Checkpoint 持久化与恢复

每轮更新成功后写入：

```json
{
  "round_id": 100,
  "weights": 1.9989848595215303,
  "bias": 2.9688993939937878,
  "learning_rate": 0.05,
  "timestamp": "2026-12-08T07:51:41+00:00"
}
```

- 写入流程：同目录临时文件 → 写入 → `flush` + `os.fsync` → `os.replace`
  原子覆盖 `latest.json`；Windows 瞬时文件锁做有限重试。
- 先确认 Checkpoint 写入成功，再提交内存中的新参数和轮次；写入失败则本轮不生效，
  训练明确失败。
- PS 启动时加载有效快照，**同时恢复参数、`round_id` 和学习率**；不存在快照时使用配置初值。
- 不存在 `latest.json` 时从初始配置开始；存在但损坏/格式非法时 PS 拒绝启动（退出码 2），
  不自动回退、覆盖或备份。
- 未完成轮次的梯度提交状态不保存；不实现 Worker 自动重新加入。
- 单/双 Worker 实验使用独立 Checkpoint 目录，避免相互恢复。

## 9. 异常处理与测试

| 场景 | 处理 |
|---|---|
| 未知/空 Worker、样本数 ≤ 0、NaN/Inf | `INVALID_ARGUMENT`，状态不变 |
| 错误轮次（超前、过旧、负数） | `success=false` + 明确错误，状态不变 |
| 重复提交 | 幂等，不重复累计 |
| Barrier 超时 | 本轮不更新，训练终态失败，等待者收到错误 |
| 指标写入失败 | 记录错误但训练继续（指标为辅助数据） |
| Checkpoint 写入失败 | 本轮不提交，训练失败 |
| 损坏快照 | PS 拒绝启动并记录明确错误 |

当前共 **92 项** pytest 测试，覆盖 RPC、数据、梯度、聚合、Barrier、幂等、非法输入、
Checkpoint 原子性与恢复、指标、真实多进程训练与重启恢复。逐项映射见
[test-plan.md](test-plan.md)。

## 10. 性能实验

单/双 Worker 各 5 次正式运行（另加 1 次预热，不计入），使用相同数据、参数和轮数。
正式实验目录为 `results/benchmark_20261208T075110Z/`。完整数据、图表和开销分析见
[experiment.md](experiment.md)。结论摘要：两种配置最终参数和损失完全一致；在本机小模型
条件下双 Worker 没有更快（训练耗时 +2.94%，端到端 +5.38%，稳态 +2.86%）。

## 11. 项目局限性

- 单机多进程模拟，共享 CPU/内存/磁盘，通过回环通信；不能直接推广到真实多机集群。
- 仅同步 SGD；不包含异步 SGD、多 PS、参数分片、有界陈旧性、梯度压缩或 Worker 动态加入。
- 一维线性回归规模很小，计算量不是瓶颈；计时受进程启动和每轮 Checkpoint `fsync` 影响。
- Checkpoint 只保留最新一份，损坏时需人工处理。
- 每组实验 5 次，Windows 调度与环境噪声会带来方差；未做 CPU 绑定。
- 无 Web 管理界面，结果通过日志、JSONL 和图表展示。
