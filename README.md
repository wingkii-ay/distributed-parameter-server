# Distributed Parameter Server

基于参数服务器（Parameter Server，PS）的分布式模型训练系统，使用**单机多进程**模拟
一个 PS 与多个 Worker 之间的分布式同步训练。

系统以一元线性回归 `y = wx + b` 为训练模型，自行实现同步 SGD、梯度加权聚合、
Barrier 同步、模型快照与恢复；不依赖 PyTorch、TensorFlow 等训练框架。

## 设计目标

1. 由 1 个 Parameter Server 和 1–2 个独立 Worker 进程组成分布式训练系统。
2. 通过 gRPC 完成参数获取、梯度提交和状态查询。
3. 使用同步 SGD：每轮必须收齐所有 Worker 的梯度后才更新参数。
4. 按样本数量加权聚合梯度与损失，保证与全量数据梯度一致。
5. 每轮原子保存模型快照，支持 PS 重启后恢复参数和轮次。
6. 提供可重复运行的自动化测试、真实多进程验收和性能对比实验。

完整需求见 [PROJECT_SPEC.md](PROJECT_SPEC.md)（V1.3）。

## 系统架构

```mermaid
flowchart LR
    subgraph PS[Parameter Server 进程]
        T["SynchronousTrainer<br/>参数 / Barrier / 聚合"]
        C["Checkpoint<br/>latest.json"]
        M["Metrics<br/>JSONL"]
        T --- C
        T --- M
    end

    W1["Worker 1 进程<br/>本地数据分片"] <-->|"gRPC<br/>GetParameters / SubmitGradient"| T
    W2["Worker 2 进程<br/>本地数据分片"] <-->|"gRPC<br/>GetParameters / SubmitGradient"| T
```

一次同步训练轮次：

1. Worker 首轮通过 `GetParameters` 获取参数；后续轮次直接使用 `SubmitGradient` 返回的新参数。
2. Worker 使用本轮更新前的参数计算本地损失和平均梯度。
3. Worker 提交 `worker_id`、`round_id`、梯度、样本数和本地损失；`SubmitGradient` 会阻塞等待本轮完成。
4. PS 收齐全部预期 Worker 后，按样本数加权聚合梯度/损失、更新参数，保存 Checkpoint 和逐轮指标，再唤醒所有 Worker。
5. 若 Barrier 超时（默认 60 秒），本轮不更新参数，训练明确失败；不实现自动重试或 Worker 自动重加入。

更完整的职责划分、RPC 定义和流程图见 [docs/architecture.md](docs/architecture.md)。

## 技术栈

| 技术 | 用途 |
|---|---|
| Python 3.12+ | 核心语言（本机以 3.13.9 验证） |
| gRPC + Protocol Buffers (proto3) | PS 与 Worker 间 RPC |
| NumPy | 数组运算（损失/梯度公式自行实现） |
| pytest | 自动化测试 |
| Matplotlib | 实验图表 |
| JSON / JSONL | Checkpoint、配置和逐轮指标 |
| logging | 运行日志 |

## 项目目录

```text
distributed-parameter-server/
├── README.md
├── PROJECT_SPEC.md
├── requirements.txt
├── .gitignore
├── config/
│   └── config.json
├── proto/
│   └── parameter_server.proto
├── src/
│   ├── common/          # 配置加载、日志
│   ├── generated/       # protoc 生成的 gRPC 代码
│   ├── server/          # PS 服务、Barrier、聚合、Checkpoint、指标
│   ├── worker/          # Worker 客户端、模型、数据生成与划分
│   └── experiments/     # 实验绘图
├── scripts/             # 启动、训练、恢复、基准实验、绘图、代码生成
├── tests/               # pytest 自动化测试
├── data/generated/      # 生成数据输出目录（当前按种子在内存中重建）
├── checkpoints/         # 模型快照（运行时生成）
├── logs/                # 运行日志（运行时生成）
├── results/             # 实验原始数据、汇总和图表
└── docs/                # 架构、测试计划、实验报告、报告材料索引
```

## 环境安装

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

依赖版本见 [requirements.txt](requirements.txt)。系统在 Windows 11、Python 3.13.9、
16 逻辑核环境下完成验证。

## 重新生成 gRPC 代码

`src/generated/` 下的文件已生成；修改 `proto/parameter_server.proto` 后执行：

```bash
python scripts/generate_proto.py
```

该脚本会调用 `grpc_tools.protoc`，并把 `parameter_server_pb2_grpc.py` 的导入改为包内相对导入。

## 运行训练

### 双 Worker（使用独立的新 Checkpoint 目录）

```bash
python scripts/run_training.py --worker-count 2 --checkpoint-dir checkpoints/demo_two
```

### 单 Worker（使用全部训练数据）

```bash
python scripts/run_training.py --worker-count 1 --checkpoint-dir checkpoints/demo_single
```

命令会启动**真实的 PS 进程和 Worker 进程**，训练完成后输出一行：

```text
TRAINING_SUMMARY {"round_id": 100, ..., "training_complete": true, "training_failed": false}
```

- `--worker-count` 取配置中前 N 个 Worker（N 为 1 或 2）。
- `--checkpoint-dir` 为本次运行指定独立快照目录。
- 运行日志：`logs/server.log`、`logs/<worker_id>.log`、`logs/run_training.log`
- Checkpoint：`<checkpoint-dir>/latest.json`
- 逐轮指标：`results/metrics/rounds.jsonl`（由 `metrics.dir` 控制）
- 首次运行使用全新目录；重复使用同一目录会从已有快照继续，达到 100 轮后立即结束。
  新实验请使用新的/空的 Checkpoint 目录，单 Worker 与双 Worker 实验不要共用目录。

> **默认配置训练**：`python scripts/run_training.py` 使用 `config/config.json` 和
> `checkpoints/latest.json`。如果该快照已存在，训练会从快照继续，而不是从零开始。
> 演示新训练时请像上面一样显式传入全新的 `--checkpoint-dir`。

### 手动启动（可选，两个终端）

```bash
# 终端 1
python scripts/start_server.py --config config/config.json

# 终端 2
python scripts/start_workers.py --config config/config.json
```

Worker 数量由配置文件的 `workers.ids` 决定。该默认配置使用
`checkpoints/latest.json`；若其中已有完整快照，Worker 会直接结束。需要从零演示时，
请先用一个空 Checkpoint 目录的配置（或使用上面的 `run_training.py` 参数）。

## 自动化测试

```bash
python -m pytest tests -v
```

当前共 **92 项**测试，覆盖 RPC、数据划分、损失/梯度、加权聚合、Barrier、幂等、
非法输入、Checkpoint 原子性/损坏恢复、指标、真实多进程训练和重启恢复。
测试使用临时目录和随机端口，不会读写项目的 `checkpoints/`、`logs/` 或正式实验数据。

测试与 T01–T13 的逐项映射见 [docs/test-plan.md](docs/test-plan.md)。

## Checkpoint 与恢复

- 每轮参数更新成功后原子写入 `latest.json`，包含 `round_id`、weights、bias、
  learning_rate、timestamp。
- PS 启动时自动加载有效快照，同时恢复参数和轮次；无快照时使用配置初值。
- 若快照损坏或格式非法，PS **拒绝启动**（退出码 2），不会静默回退、覆盖或自动备份。
- 不保存未完成轮次的梯度；不实现 Worker 自动重新加入。

真实关闭/重启/恢复/继续训练测试：

```bash
python scripts/run_recovery_test.py
```

该命令使用独立的 `checkpoints/recovery_test/` 工作目录（会先清空该专用目录），
训练到第 20 轮后关闭 PS，再启动新 PS 恢复并继续到第 40 轮，最后输出
`RECOVERY_SUMMARY {json}` 并与不中断训练的参考结果比较。

## 逐轮指标

`metrics.enabled=true` 时，每轮完成后向 JSONL 追加：

```json
{"round_id": 1, "global_loss": 0.5, "weights": ..., "bias": ...,
 "elapsed_seconds": 0.01, "total_samples": 10000, "worker_count": 2}
```

`global_loss` 是本轮更新前各 Worker 本地损失按样本数加权的结果；最终损失在实验脚本中
用最终参数对全量数据离线计算。字段和计时定义见 [docs/experiment.md](docs/experiment.md)。

## 性能实验与绘图

```bash
python scripts/run_benchmark.py   # 单/双 Worker 各 5 次正式实验 + 1 次预热（约 40 秒）
python scripts/plot_results.py    # 从 results/benchmark_summary.json 重新生成图表
```

`run_benchmark.py` 为每次运行创建独立配置、全新 Checkpoint 目录和独立指标文件，
正式运行交替执行；预热结果不计入统计。输出：

- 正式实验原始目录：`results/benchmark_<UTC 时间戳>/`
  （含 `metrics_<config>_run_<n>.jsonl`、每次运行的配置/日志/Checkpoint、`summary.json`、`summary.csv`、图表副本）
- 稳定汇总：`results/benchmark_summary.json`、`results/benchmark_summary.csv`
- 图表：`results/figures/loss_curves.png`、`training_time_comparison.png`、`final_loss_comparison.png`
- 本次正式实验目录：`results/benchmark_20261208T075110Z/`

实验方法、完整数据、正确性检查、开销分析和局限性见 [docs/experiment.md](docs/experiment.md)。
本次结论：两种配置最终参数/损失完全一致；单机小模型下双 Worker 没有更快
（训练耗时 +2.94%，端到端 +5.38%，稳态 +2.86%）。

> 重新运行 `run_benchmark.py` 会新增一个带时间戳的实验目录，并刷新
> `results/benchmark_summary.json`、`results/benchmark_summary.csv` 和
> `results/figures/`；已有的正式实验目录不会被修改。`results/` 中的正式目录、
> 失败记录和早期调试目录的用途见实验报告第 9 节。

## 已知限制

1. **单机模拟**：所有进程共享同一台机器的 CPU、内存和磁盘，通过回环地址通信；
   结果不能直接推广为真实多机集群的性能结论。
2. **同步语义**：只实现同步 SGD，不实现异步 SGD、多 PS、参数分片、有界陈旧性或
   Worker 动态加入/退出。
3. **模型规模小**：一维线性回归仅两个参数，计算量很小；实验计时主要受进程启动、
   RPC 和每轮 Checkpoint `fsync` 影响。
4. **Checkpoint 只保留最新一份**：没有历史快照；损坏快照需要人工处理（PS 拒绝启动）。
5. **实验样本有限**：每组 5 次正式运行；Windows 调度、后台负载和瞬时文件锁会带来
   方差。原子替换已对瞬时文件锁做有限重试。
6. **无 Web 界面**：系统通过命令行和日志/JSONL 展示结果。

## 文档

- [PROJECT_SPEC.md](PROJECT_SPEC.md)：完整规格说明（V1.3）
- [docs/architecture.md](docs/architecture.md)：架构、RPC、同步 Barrier、聚合、Checkpoint
- [docs/test-plan.md](docs/test-plan.md)：T01–T13 测试映射与覆盖说明
- [docs/experiment.md](docs/experiment.md)：单/双 Worker 性能实验报告
- [docs/report-material.md](docs/report-material.md)：课程设计报告材料索引
