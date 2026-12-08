# Distributed Parameter Server
## 项目开发规格说明书

**项目名称：** 基于参数服务器的分布式模型训练系统  
**英文名称：** Distributed Parameter Server  
**项目类型：** 分布式系统课程设计  
**开发语言：** Python 3.12+  
**文档版本：** V1.3

---

## 1. 项目概述

### 1.1 项目背景

本项目设计并实现一个基于参数服务器（Parameter Server）的简化分布式模型训练系统。

系统采用 Parameter Server（PS）与 Worker 分离的架构。Parameter Server 负责维护全局模型参数、接收和聚合梯度，并更新模型；Worker 负责读取本地训练数据、获取全局模型参数、计算梯度并将结果发送给 Parameter Server。

系统采用同步随机梯度下降（Synchronous Stochastic Gradient Descent，Synchronous SGD）进行模型训练。每一轮训练中，Parameter Server 必须等待所有 Worker 提交梯度后才能执行参数更新，从而保证同一轮训练使用一致的模型参数。

本项目使用简单线性回归作为训练模型，重点考察分布式节点通信、同步屏障、梯度聚合、模型持久化和故障恢复等分布式系统机制。

### 1.2 项目目标

实现以下目标：

1. 构建由一个 Parameter Server 和两个 Worker 组成的多进程分布式系统。
2. 使用 RPC 实现 Worker 与 Parameter Server 之间的通信。
3. 实现 Worker 拉取全局参数、计算梯度和提交梯度的完整流程。
4. 实现同步 SGD，保证 Parameter Server 等待所有 Worker 完成当前轮次后才更新参数。
5. 实现梯度聚合和全局模型参数更新。
6. 保存训练日志，记录损失函数随训练轮次的变化。
7. 实现 Parameter Server 的周期性模型快照保存与恢复。
8. 比较单 Worker 和双 Worker 环境下的训练时间。

### 1.3 项目范围

本项目采用单机多进程方式模拟分布式环境。

基础版本只包含一个 Parameter Server 和两个 Worker，不涉及真实多机部署。

不实现大型神经网络，不使用 PyTorch、TensorFlow 等完整训练框架，不引入数据库、Redis、消息队列或容器编排系统。

---

## 2. 技术选型

| 技术 | 版本/要求 | 用途 |
|---|---|---|
| Python | 3.12+ | 核心开发语言 |
| gRPC | Python gRPC | 节点间 RPC 通信 |
| Protocol Buffers | proto3 | RPC 接口与数据结构定义 |
| NumPy | 兼容版本 | 线性回归和梯度计算 |
| pytest | 兼容版本 | 自动化测试 |
| Matplotlib | 兼容版本 | 绘制训练损失曲线 |
| JSON | 标准格式 | 模型快照和配置持久化 |
| logging | Python 标准库 | 系统运行日志 |

### 2.1 技术使用原则

1. 优先使用成熟的基础开发工具，避免重复实现底层基础设施。
2. gRPC 仅负责 RPC 通信，不能代替 Parameter Server 的业务逻辑。
3. NumPy 仅用于矩阵运算，梯度计算公式必须由项目自行实现。
4. 同步屏障、梯度聚合、模型更新和检查点恢复必须自行实现。
5. 不直接调用第三方分布式训练框架完成核心功能。

---

## 3. 系统总体架构

### 3.1 进程组成

系统包含以下三个独立进程：

| 进程 | 数量 | 主要职责 |
|---|---:|---|
| Parameter Server | 1 | 参数管理、梯度聚合、同步更新、模型持久化 |
| Worker 1 | 1 | 读取本地数据、计算梯度、提交梯度 |
| Worker 2 | 1 | 读取本地数据、计算梯度、提交梯度 |

三个进程可以运行在同一台计算机上，但必须具有独立的进程生命周期。

Parameter Server 提供 RPC 服务，两个 Worker 通过 gRPC 与其通信。

### 3.2 系统架构

```mermaid
flowchart TB
    PS["Parameter Server"]

    subgraph W1["Worker 1 Process"]
        D1["Local Dataset 1"]
        G1["Gradient Computation"]
    end

    subgraph W2["Worker 2 Process"]
        D2["Local Dataset 2"]
        G2["Gradient Computation"]
    end

    D1 --> G1
    D2 --> G2

    G1 <-->|"gRPC"| PS
    G2 <-->|"gRPC"| PS

    PS --> A["Gradient Aggregation"]
    A --> B["Synchronous Barrier"]
    B --> C["Global Parameter Update"]
    C --> E["Checkpoint & Training Logs"]
```

### 3.3 通信流程

每一轮训练遵循以下流程：

1. Worker 在训练开始时向 Parameter Server 请求当前全局模型参数；后续轮次直接使用 SubmitGradient 返回的更新后参数（见 16.2）。
2. Parameter Server 返回当前参数和训练轮次。
3. Worker 使用本地数据计算梯度。
4. Worker 将梯度、样本数量和轮次信息发送给 Parameter Server。
5. Parameter Server 接收并暂存各 Worker 的梯度。
6. Parameter Server 检查是否所有 Worker 都已提交当前轮次的梯度。
7. 如果尚未全部提交，则等待。
8. 如果全部提交，则进行梯度聚合。
9. Parameter Server 更新全局模型参数，并增加训练轮次。
10. Parameter Server 保存模型快照，允许 Worker 进入下一轮训练。

**重要约束：** 当前轮次的所有 Worker 必须使用相同版本的全局模型参数。Parameter Server 不能在所有 Worker 提交梯度之前提前更新参数。

---

## 4. 核心算法设计

### 4.1 线性回归模型

本项目使用简单的一元线性回归模型：

$$
\hat y = wx+b
$$

其中：

- $x$：输入特征。
- $y$：真实值。
- $w$：模型权重。
- $b$：偏置。
- $\hat y$：模型预测值。

全局模型参数表示为：

$$
\theta=(w,b)
$$

初始参数由 Parameter Server 统一初始化，两个 Worker 不允许各自独立初始化全局模型。

### 4.2 损失函数

采用均方误差对应的平方损失：

$$
L(w,b)=\frac{1}{2m}
\sum_{i=1}^{m}(wx_i+b-y_i)^2
$$

其中 $m$ 为参与计算的样本数量。

Worker 根据自己的本地数据计算梯度：

$$
\frac{\partial L}{\partial w}
=
\frac{1}{m}
\sum_{i=1}^{m}
(wx_i+b-y_i)x_i
$$

$$
\frac{\partial L}{\partial b}
=
\frac{1}{m}
\sum_{i=1}^{m}
(wx_i+b-y_i)
$$

每个 Worker 将梯度、本地损失和本地样本数量发送给 Parameter Server。

本地损失必须与本轮梯度使用同一版本参数计算；Parameter Server 按样本数量加权汇总为全局损失（见 16.1）。

### 4.3 梯度聚合

设共有 $N$ 个 Worker，第 $i$ 个 Worker 的样本数量为 $m_i$，其计算得到的平均梯度为 $g_i$。

Parameter Server 根据各 Worker 的样本数量计算加权平均梯度：

$$
g=
\frac{\sum_{i=1}^{N}m_i g_i}
{\sum_{i=1}^{N}m_i}
$$

这样即使不同 Worker 分配到的样本数量不完全相同，也能得到与全局训练数据整体平均梯度一致的结果。

### 4.4 参数更新

Parameter Server 使用梯度下降算法更新全局参数：

$$
\theta_{t+1}=\theta_t-\eta g_t
$$

其中：

- $\theta_t$：当前全局参数。
- $\eta$：学习率。
- $g_t$：当前轮次聚合后的平均梯度。

更新完成后，训练轮次加一。

### 4.5 同步屏障 Barrier

同步屏障是本项目最重要的分布式机制。

Parameter Server 为每一轮训练维护一个梯度提交集合：

```python
gradients = {
    "worker_1": gradient_1,
    "worker_2": gradient_2
}
```

每轮开始时清空上一轮的提交记录。

处理规则：

1. Worker 提交梯度后，Parameter Server 记录该 Worker 的梯度。
2. 检查当前轮次已经提交梯度的 Worker 数量。
3. 如果提交数量小于预期数量，则不更新参数。
4. 当全部 Worker 提交完成后，执行梯度聚合。
5. 更新模型参数和轮次。
6. 通知等待中的 Worker，本轮更新已经完成。

使用线程锁和条件变量保证并发请求下的状态安全。

必须满足以下不变量：

- 每个 Worker 每轮最多提交一次有效梯度。
- 不允许不同轮次的梯度混合聚合。
- 当前轮次的所有梯度必须基于同一版本参数。
- 参数只能在全部 Worker 提交后更新一次。
- 所有 Worker 进入下一轮时必须获得相同的新参数。

重复提交应进行幂等处理，不能造成梯度重复累计。

---

## 5. RPC 接口设计

### 5.1 接口总体设计

使用 Protocol Buffers 定义通信消息，并通过 gRPC 提供服务。

建议提供以下三个核心接口：

| RPC 接口 | 调用方 | 功能 |
|---|---|---|
| GetParameters | Worker | 获取当前全局模型参数 |
| SubmitGradient | Worker | 提交当前轮次梯度 |
| GetTrainingStatus | Worker / 测试程序 | 查询训练状态 |

### 5.2 GetParameters

请求参数：

- worker_id：Worker 唯一标识。

返回参数：

- weights：当前模型权重。
- bias：当前模型偏置。
- round_id：当前训练轮次。
- learning_rate：学习率。

### 5.3 SubmitGradient

请求参数：

- worker_id：Worker 标识。
- round_id：梯度所属训练轮次。
- grad_w：权重梯度。
- grad_b：偏置梯度。
- sample_count：参与计算的样本数量。
- local_loss：使用本轮更新前参数计算的本地损失。

返回参数：

- success：提交是否成功。
- completed_round：已完成的训练轮次。
- updated_weights：更新后的模型权重。
- updated_bias：更新后的模型偏置。
- error：失败原因说明，成功时为空字符串。

提交接口需要实现同步等待：当 Worker 提交后，如果其他 Worker 尚未提交，当前请求可以等待；当本轮更新完成后再返回。

接口需要设置合理的 RPC 超时时间，并区分请求超时和服务器训练状态。

Barrier 等待时间由配置项 barrier.timeout_seconds 控制，默认 60 秒。若超时仍未收齐全部 Worker 的梯度，本轮不更新参数，训练标记为失败，并向 Worker 返回明确的错误信息；不实现自动重试和 Worker 自动重加入（见 16.3）。

### 5.4 GetTrainingStatus

返回参数：

- 当前训练轮次。
- 已提交梯度的 Worker 数量。
- 预期 Worker 数量。
- 当前全局参数。
- 训练是否完成。
- training_failed：训练是否已进入失败状态。
- error：失败原因说明，训练正常时为空字符串。

该接口主要用于测试、监控和实验展示。

---

## 6. 模型持久化与恢复

### 6.1 持久化策略

采用 Parameter Server 周期性保存模型快照的方式实现基础容错。

本项目选择此方案，不额外实现 Worker 故障后的自动重新加入和训练进度恢复。

### 6.2 快照内容

模型快照使用 JSON 文件保存，至少包含：

```json
{
  "round_id": 100,
  "weights": 1.25,
  "bias": 0.85,
  "learning_rate": 0.01,
  "timestamp": "2026-12-08T12:00:00"
}
```

实际字段可以根据实现调整。

必须保证模型参数与训练轮次对应，不能只保存参数而遗漏轮次。

### 6.3 保存机制

每轮训练完成后保存一次模型快照。

快照固定保存为 latest.json，通过临时文件加原子替换覆盖写入，只保留最新完整快照（见 16.5）。

写入时采用临时文件加原子替换的方式，避免程序中断造成快照文件损坏。

### 6.4 恢复机制

Parameter Server 启动时：

1. 检查是否存在有效模型快照。
2. 如果存在，加载参数、训练轮次和相关配置。
3. 如果不存在，初始化模型参数。
4. 输出当前恢复状态和训练轮次。

如果 latest.json 存在但内容损坏或格式不符合要求，Parameter Server 必须拒绝启动：不自动回退到初始参数，不自动覆盖损坏快照，也不引入自动备份机制，并在日志中输出明确错误信息。

需要提供手动重启 Parameter Server 的测试流程，验证模型状态能够恢复。

本项目不承诺恢复未完成轮次的梯度提交状态；发生服务器崩溃时，从最近一次完整保存的模型快照恢复。

---

## 7. 数据集与训练设计

### 7.1 数据集

采用程序生成的简单线性回归数据集，不需要从互联网下载数据。

数据满足近似关系：

$$
y=2x+3+\epsilon
$$

其中 $\epsilon$ 为随机噪声。

数据生成时固定随机种子，保证实验可复现。

### 7.2 数据划分

- 单 Worker 实验：一个 Worker 使用全部训练数据。
- 双 Worker 实验：将相同训练数据划分为两部分，分别交给两个 Worker。
- 两种实验使用相同的数据集、学习率、初始参数和训练配置。

划分应保证两个 Worker 的数据不重复、不遗漏。

单 Worker 与双 Worker 基准实验使用各自独立的 checkpoint 目录，保证每次实验都从相同初始参数开始（见 16.4）。

### 7.3 训练配置

训练参数统一放在配置文件中，不允许在多个模块中重复硬编码。

建议初始配置：

| 参数 | 建议值 |
|---|---:|
| Worker 数量 | 2 |
| 训练样本数 | 10000 |
| 训练轮次 | 100 |
| 学习率 | 0.01 |
| 初始权重 | 0 |
| 初始偏置 | 0 |
| 随机种子 | 42 |

具体数值允许根据实验收敛情况调整，但必须保持实验可复现。

---

## 8. 日志与实验结果

### 8.1 训练日志

系统至少记录：

- 训练轮次。
- Worker 标识。
- 梯度提交情况。
- 梯度聚合结果。
- 参数更新前后的模型参数。
- 当前损失函数值。
- 模型快照保存情况。
- 模型恢复情况。

建议采用 JSONL 或 CSV 保存训练数据。

### 8.2 损失函数曲线

使用 Matplotlib 绘制损失函数随训练轮次的变化曲线。

至少输出：

1. 单 Worker 训练损失曲线。
2. 双 Worker 训练损失曲线。

可以将两条曲线绘制在同一张图中，比较收敛过程。

### 8.3 性能测试

比较单 Worker 和双 Worker 的训练耗时。

记录：

- Worker 数量。
- 总训练样本数。
- 训练轮次。
- 总训练时间。
- 最终模型参数。
- 最终损失函数值。

测试时保持数据集、训练轮次和模型参数一致。

两种实验必须使用独立的 checkpoint 目录，避免恢复机制加载其他实验的快照（见 16.4）。

双 Worker 不一定比单 Worker 更快，实验需要如实记录 RPC 通信和同步等待带来的开销。

---

## 9. 自动化测试与故障注入

本项目必须具有可以重复运行的自动化测试。

### 9.1 基础功能测试

| 编号 | 测试内容 | 预期结果 |
|---|---|---|
| T01 | 启动 Parameter Server | 服务正常启动 |
| T02 | 启动两个 Worker | 两个 Worker 均能连接 PS |
| T03 | Worker 获取模型参数 | 返回相同轮次的全局参数 |
| T04 | Worker 提交梯度 | PS 能正确接收 |
| T05 | 两个 Worker 完成一轮训练 | PS 聚合梯度并更新参数 |

### 9.2 核心机制测试

| 编号 | 测试内容 | 预期结果 |
|---|---|---|
| T06 | 只有 Worker 1 提交梯度 | PS 不更新参数 |
| T07 | Worker 2 随后提交梯度 | PS 执行一次参数更新 |
| T08 | 重复提交同一 Worker 的梯度 | 不重复累计 |
| T09 | 提交错误轮次的梯度 | PS 拒绝非法提交 |
| T10 | 不同 Worker 提交不同样本数量的梯度 | PS 正确加权聚合 |

### 9.3 故障恢复测试

| 编号 | 测试内容 | 预期结果 |
|---|---|---|
| T11 | 正常训练后关闭 PS | 快照文件已保存 |
| T12 | 重新启动 PS | 恢复之前的模型参数和轮次 |
| T13 | 恢复后继续训练 | Worker 能从恢复后的轮次继续训练 |

故障测试应记录实际恢复前后的模型参数和轮次。

### 9.4 测试要求

1. 使用 pytest 编写自动化测试。
2. 测试必须可以通过命令行重复执行。
3. 对核心同步机制设计独立测试，不能只依赖完整训练流程验证。
4. 测试失败时输出明确的错误信息。
5. 保留关键测试日志，供实验报告使用。

---

## 10. 项目目录结构

建议采用以下目录结构：

```text
distributed-parameter-server/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── config/
│   └── config.json
│
├── proto/
│   └── parameter_server.proto
│
├── src/
│   ├── __init__.py
│   │
│   ├── common/
│   │   ├── config.py
│   │   └── logger.py
│   │
│   ├── server/
│   │   ├── parameter_server.py
│   │   ├── trainer.py
│   │   ├── aggregator.py
│   │   └── checkpoint.py
│   │
│   ├── worker/
│   │   ├── worker.py
│   │   ├── local_dataset.py
│   │   └── model.py
│   │
│   ├── generated/
│   │   ├── parameter_server_pb2.py
│   │   └── parameter_server_pb2_grpc.py
│   │
│   └── main.py
│
├── data/
│   └── generated/
│
├── checkpoints/
│
├── logs/
│
├── results/
│   ├── figures/
│   └── metrics/
│
├── scripts/
│   ├── start_server.py
│   ├── start_workers.py
│   ├── run_training.py
│   ├── run_benchmark.py
│   └── run_recovery_test.py
│
├── tests/
│   ├── test_rpc.py
│   ├── test_barrier.py
│   ├── test_aggregation.py
│   ├── test_checkpoint.py
│   └── test_training.py
│
└── docs/
    ├── architecture.md
    └── experiment.md
```

Agent 可以根据实际代码组织适当调整目录，但不得随意合并核心模块或删除测试模块。

---

## 11. 开发阶段与验收标准

开发采用分阶段方式进行，每个阶段完成后必须运行测试并向用户汇报结果。

### 阶段 1：项目初始化与通信框架

任务：

- 创建 Python 项目。
- 配置依赖。
- 定义 Protocol Buffers 消息。
- 生成 gRPC 代码。
- 创建 Parameter Server RPC 服务。
- 创建 Worker RPC 客户端。

验收标准：

- Parameter Server 能独立启动。
- 两个 Worker 能分别连接服务器。
- Worker 能调用 GetParameters。
- RPC 请求和响应符合接口定义。

### 阶段 2：线性回归与本地梯度计算

任务：

- 实现数据生成。
- 实现数据划分。
- 实现线性回归预测。
- 实现损失函数。
- 实现梯度计算。

验收标准：

- 梯度计算结果正确。
- 数值结果与独立计算的参考结果一致。
- 单 Worker 本地训练能够收敛。

### 阶段 3：同步训练机制

任务：

- 实现全局参数管理。
- 实现梯度提交。
- 实现同步 Barrier。
- 实现梯度聚合。
- 实现全局参数更新。
- 处理重复提交和非法轮次。

验收标准：

- 两个 Worker 可以完成多轮训练。
- 未收到全部梯度时 PS 不更新参数。
- 所有 Worker 使用相同版本的全局参数。
- 每轮只执行一次全局参数更新。
- 训练过程能够正常收敛。

### 阶段 4：持久化与恢复

任务：

- 实现模型快照保存。
- 实现原子文件替换。
- 实现启动时模型恢复。
- 保存训练轮次和模型参数。

验收标准：

- 能生成有效快照。
- PS 重启后能恢复模型参数。
- PS 重启后训练轮次不回退到初始值。
- 恢复后能够继续训练。

### 阶段 5：自动化测试

任务：

- 编写 RPC 测试。
- 编写同步屏障测试。
- 编写梯度聚合测试。
- 编写模型恢复测试。
- 编写完整训练测试。

验收标准：

- pytest 测试全部通过。
- 测试可以重复运行。
- 测试结果与预期一致。
- 核心机制存在独立测试用例。

### 阶段 6：性能实验与结果展示

任务：

- 实现单 Worker 训练模式。
- 实现双 Worker 训练模式。
- 比较训练耗时。
- 保存训练日志。
- 绘制损失曲线。
- 整理实验结果。

验收标准：

- 两种模式均能完成训练。
- 实验数据具有可重复性。
- 生成损失曲线。
- 输出性能对比数据。
- 对结果差异进行分析。

### 阶段 7：项目整理与交付

任务：

- 整理目录结构。
- 编写 README。
- 提供启动命令。
- 提供测试命令。
- 提供实验运行命令。
- 检查代码注释。
- 整理实验截图和日志。

验收标准：

- 按 README 可以重新运行项目。
- 能够独立启动各个进程。
- 能够执行自动化测试。
- 能够复现训练和恢复实验。
- 不包含无关文件或临时调试代码。

---

## 12. 明确不做的内容

为了控制开发工作量，以下内容不属于基础版本的开发范围：

1. 不实现异步 SGD。
2. 不实现多个 Parameter Server。
3. 不实现参数分片。
4. 不实现有界陈旧性更新。
5. 不实现梯度压缩。
6. 不实现 Worker 动态加入和退出。
7. 不实现复杂神经网络。
8. 不使用 TensorFlow 或 PyTorch 替代核心训练过程。
9. 不实现 Web 前端或可视化管理后台。
10. 不实现真实多机部署。
11. 不实现复杂的网络分区和分布式容错协议。

以上均属于后续可选扩展，不得影响基础功能完成。

---

## 13. README 与最终交付要求

最终项目必须提供 README.md，至少包含：

1. 项目简介。
2. 技术栈。
3. 环境配置。
4. 依赖安装方式。
5. 项目目录结构。
6. Parameter Server 启动方式。
7. Worker 启动方式。
8. 完整训练命令。
9. 自动化测试命令。
10. 故障恢复测试命令。
11. 性能测试命令。
12. 实验结果文件位置。

最终项目应当支持从干净环境重新安装依赖并运行。

---

## 14. Coding Agent 开发约束

以下约束对整个开发过程有效：

1. 严格按照本规格说明书执行，不擅自扩大项目范围。
2. 每次只完成当前指定阶段，不提前实现后续阶段。
3. 开发前检查已有项目文件，避免覆盖用户已有内容。
4. 不得未经允许删除、重命名或大规模修改现有文件。
5. 修改完成后必须运行对应测试。
6. 测试失败时先定位原因，再修改代码，不得跳过失败测试。
7. 不得通过修改测试预期值来掩盖实现错误。
8. 不得伪造训练数据、测试日志和实验结果。
9. 不得只实现表面上的 Barrier，必须确保其同步语义正确。
10. 关键分布式机制必须提供注释和独立测试。
11. 每个阶段结束时提供：
    - 本阶段完成的功能；
    - 修改和新增的文件；
    - 运行过的命令；
    - 测试结果；
    - 尚未解决的问题；
    - 下一阶段建议。
12. 遇到规格不明确或设计存在冲突时，先向用户说明并确认，不得自行引入复杂方案。

---

## 15. 最终验收目标

项目最终应达到以下状态：

- 一个 Parameter Server 和两个 Worker 可以独立运行。
- Worker 能通过 RPC 获取参数并提交梯度。
- Parameter Server 能正确实现同步屏障。
- 梯度聚合和全局参数更新正确。
- 模型训练能够收敛。
- 训练日志和损失曲线能够生成。
- Parameter Server 能保存和恢复模型快照。
- 单 Worker 与双 Worker 的训练性能能够比较。
- 自动化测试能够验证核心分布式机制。
- 项目能够按照 README 独立启动和复现。

**项目完成标准：不是代码量足够多，而是所有基础功能可运行、核心分布式机制正确、测试结果可复现，并且开发者能够解释关键实现。**

---

## 16. 补充设计决策

本章记录规格确认过程中补充的设计决策。若本章内容与前文冲突，以本章为准。

### 16.1 损失值计算与上报

每个 Worker 在本轮使用更新前的全局模型参数计算本地损失，并将本地损失随梯度一起提交，对应 SubmitGradient 请求中的 local_loss 字段。

Parameter Server 按各 Worker 的样本数量加权汇总全局损失：

$$
L = \frac{\sum_{i=1}^{N} m_i L_i}{\sum_{i=1}^{N} m_i}
$$

损失与梯度必须基于同一轮、同一版本参数计算，禁止使用更新后的参数计算本轮损失。

### 16.2 参数获取流程

1. 保留 GetParameters、SubmitGradient、GetTrainingStatus 三个 RPC 接口。
2. 训练开始时，Worker 通过 GetParameters 获取初始全局参数。
3. 后续轮次直接使用 SubmitGradient 返回的 updated_weights、updated_bias 和 completed_round，不再重复调用 GetParameters。
4. GetParameters 仍然保留，用于初始化、独立测试和状态查看。
5. round_id 表示已完成的更新轮数，从 0 开始；Worker 以该轮次标识提交梯度，Parameter Server 完成更新后轮次加一。

### 16.3 Barrier 超时与失败处理

1. Barrier 等待时间通过配置项 barrier.timeout_seconds 设置，默认 60 秒。
2. 若在超时前未收齐全部 Worker 的梯度，本轮不更新参数，本次训练标记为失败，并向调用方返回明确的错误信息。
3. 不实现 Worker 自动重新加入，不实现自动重试。
4. 重复提交仍须满足 4.5 节的幂等要求。

### 16.4 基准实验隔离

1. 单 Worker 与双 Worker 基准实验使用各自独立的 checkpoint 目录。
2. 每次实验开始前使用新的或已清空的 checkpoint 目录，保证两次实验从相同的初始参数开始，不受历史实验影响。

### 16.5 快照文件命名

1. 模型快照固定保存为 latest.json，每个实验的 checkpoint 目录下各有一份。
2. 每轮训练完成后通过临时文件加原子替换的方式更新该文件。
3. 只保留最新完整快照，不保留历史快照。
