# 课程设计报告材料索引

本文档只做**索引**，不重复正文，避免出现多份内容不一致的文档。报告各章节可直接引用
下列材料。

| 报告章节 | 主要内容 | 推荐来源 |
|---|---|---|
| 1. 项目需求与功能模块 | 项目目标、范围、功能模块 | [PROJECT_SPEC.md](../PROJECT_SPEC.md) 第 1、2、15 章；[architecture.md](architecture.md) 第 1 节 |
| 2. 系统整体架构 | PS + Worker 多进程、gRPC 通信 | [architecture.md](architecture.md) 第 2 节（架构图）；[README](../README.md) 系统架构 |
| 3. PS 与 Worker 职责 | 参数管理、Barrier、本地计算、恢复 | [architecture.md](architecture.md) 第 3 节；[PROJECT_SPEC.md](../PROJECT_SPEC.md) 第 3 章 |
| 4. RPC 接口设计 | 三个 RPC 的请求/响应字段与错误语义 | [architecture.md](architecture.md) 第 4 节；[proto/parameter_server.proto](../proto/parameter_server.proto) |
| 5. 同步训练与 Barrier | 一次轮次流程、不变量、超时 | [architecture.md](architecture.md) 第 5、6 节（时序图）；[PROJECT_SPEC.md](../PROJECT_SPEC.md) 4.5、16.3 |
| 6. 梯度加权聚合 | 样本加权公式、参数更新 | [architecture.md](architecture.md) 第 7 节；[PROJECT_SPEC.md](../PROJECT_SPEC.md) 4.3、16.1 |
| 7. Checkpoint 持久化与恢复 | 原子写入、恢复、损坏策略 | [architecture.md](architecture.md) 第 8 节；[PROJECT_SPEC.md](../PROJECT_SPEC.md) 第 6 章、16.4、16.5 |
| 8. 异常处理与测试结果 | 非法输入、超时、幂等、测试映射 | [architecture.md](architecture.md) 第 9 节；[test-plan.md](test-plan.md) |
| 9. 单/双 Worker 性能实验及分析 | 实验方法、原始数据、图表、开销分析 | [experiment.md](experiment.md)；`results/benchmark_summary.json` |
| 10. 项目局限性 | 单机模拟、同步 SGD、规模限制 | [architecture.md](architecture.md) 第 11 节；[experiment.md](experiment.md) 第 8 节 |

## 可直接引用的图表

| 图表 | 文件 |
|---|---|
| 训练损失曲线（5 次均值 ± 标准差） | [results/figures/loss_curves.png](../results/figures/loss_curves.png) |
| 训练耗时与端到端耗时对比 | [results/figures/training_time_comparison.png](../results/figures/training_time_comparison.png) |
| 最终损失对比 | [results/figures/final_loss_comparison.png](../results/figures/final_loss_comparison.png) |
| 系统架构图 / 一轮训练时序图 | [architecture.md](architecture.md) 中的 Mermaid 图 |

## 可直接引用的数据文件

| 内容 | 文件 |
|---|---|
| 正式实验原始指标（10 个 JSONL，各 100 行） | `results/benchmark_20261208T075110Z/metrics_<config>_run_<n>.jsonl` |
| 正式实验汇总（JSON / CSV） | `results/benchmark_summary.json`、`results/benchmark_summary.csv` |
| 正式实验目录（含逐次配置、日志、Checkpoint 和图表副本） | `results/benchmark_20261208T075110Z/` |
| 失败记录（WinError 5，未计入统计） | `results/benchmark_20261208T075016Z/` |

## 测试与复现材料

- 测试映射与覆盖说明：[test-plan.md](test-plan.md)
- 测试命令：`python -m pytest tests -v`（当前 92 项）
- 训练命令、恢复命令和基准命令：[README](../README.md)

## 说明

- 个人心得、课程设计体会和 AI 使用反思等主观内容需由作者本人撰写，本文档不代写、
  不虚构。
- 实验结论仅适用于当前单机、小模型、5 次重复的条件；引用时请同时引用实验局限性。
