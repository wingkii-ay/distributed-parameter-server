# 测试计划与覆盖映射

本文档把 [PROJECT_SPEC.md](../PROJECT_SPEC.md) 第 9.1–9.3 节的 T01–T13 与现有 pytest
用例逐项对应，并记录阶段 5 对覆盖缺口的补充情况。截至阶段 7 完成，共 92 项自动化测试。

运行全部测试：

```bash
python -m pytest tests -v
```

测试默认使用临时目录和随机本地端口；不会读写项目的 `checkpoints/` 或 `logs/`
（检查点默认在测试配置中关闭，需要检查点的用例显式使用 `tmp_path`）。

## 1. T01–T13 映射

| 测试编号 | 测试目标 | 对应测试文件/函数 | 当前状态 | 备注 |
|---|---|---|---|---|
| T01 | 启动 Parameter Server | [tests/test_training.py](../tests/test_training.py)::`test_two_worker_processes_complete_training`；[tests/test_rpc.py](../tests/test_rpc.py) 的 `running_server` / `fresh_training_server` fixture | 已覆盖 | 端到端用例通过 `run_training.py` 启动真实 PS 进程并完成 100 轮训练；RPC 用例使用进程内真实 gRPC 服务 |
| T02 | 启动两个 Worker | [tests/test_rpc.py](../tests/test_rpc.py)::`test_both_workers_receive_identical_parameters`、`test_workers_can_call_concurrently`；[tests/test_training.py](../tests/test_training.py)::`test_two_worker_processes_complete_training` | 已覆盖 | 端到端用例启动 `worker_1`、`worker_2` 两个独立 OS 进程并校验收敛结果 |
| T03 | Worker 获取模型参数 | [tests/test_rpc.py](../tests/test_rpc.py)::`test_get_parameters_returns_configured_initial_state`、`test_both_workers_receive_identical_parameters` | 已覆盖 | 校验 round_id、weights、bias、learning_rate 与配置一致；两个 Worker 得到相同值 |
| T04 | Worker 提交梯度，PS 正确接收 | [tests/test_rpc.py](../tests/test_rpc.py)::`test_one_round_through_rpc_updates_exactly_once`；[tests/test_barrier.py](../tests/test_barrier.py)::`test_single_submission_does_not_update_parameters` | 已覆盖 | RPC 用例在 W1 提交后轮询 `GetTrainingStatus`，确认 `submitted_worker_count == 1` 且参数未变 |
| T05 | 两 Worker 完成一轮，PS 聚合并更新 | [tests/test_rpc.py](../tests/test_rpc.py)::`test_one_round_through_rpc_updates_exactly_once`；[tests/test_barrier.py](../tests/test_barrier.py)::`test_concurrent_submissions_update_exactly_once`；[tests/test_training.py](../tests/test_training.py)::`test_two_worker_processes_complete_training` | 已覆盖 | 校验只更新一次、两个 Worker 收到相同新参数；端到端最终参数与全量梯度下降参考值一致 |
| T06 | 只有 W1 提交时 PS 不更新参数 | [tests/test_barrier.py](../tests/test_barrier.py)::`test_single_submission_does_not_update_parameters`；[tests/test_rpc.py](../tests/test_rpc.py)::`test_one_round_through_rpc_updates_exactly_once` | 已覆盖 | 同时校验 round_id 与 weights/bias 均不变 |
| T07 | W2 随后提交，PS 只更新一次 | [tests/test_barrier.py](../tests/test_barrier.py)::`test_single_submission_does_not_update_parameters`；[tests/test_rpc.py](../tests/test_rpc.py)::`test_one_round_through_rpc_updates_exactly_once` | 已覆盖 | 两个等待方返回相同的 `completed_round` 和新参数 |
| T08 | 重复提交同一 Worker，不重复累计 | [tests/test_barrier.py](../tests/test_barrier.py)::`test_duplicate_submission_is_idempotent` | 已覆盖 | 覆盖“本轮进行中重复提交”和“轮次已结束后重复提交”；重复值 100/200 未进入聚合 |
| T09 | 提交错误轮次，PS 拒绝 | [tests/test_barrier.py](../tests/test_barrier.py)::`test_wrong_round_is_rejected_without_state_change`；[tests/test_checkpoint.py](../tests/test_checkpoint.py)::`test_invalid_rounds_rejected_after_restore` | 已覆盖 | 覆盖超前、过旧、负数轮次；并验证快照恢复到第 5 轮后，0/4/6/99/-1 均被拒绝，第 5 轮仍可正常训练 |
| T10 | 不同样本数加权聚合 | [tests/test_aggregation.py](../tests/test_aggregation.py)::`test_uneven_sample_counts_are_weighted_by_sample_count`、`test_aggregation_matches_full_dataset_gradient`；[tests/test_barrier.py](../tests/test_barrier.py)::`test_uneven_sample_counts_are_weighted_in_the_update` | 已覆盖 | 10/30 样本的梯度与损失加权；分片聚合结果与全量数据梯度误差 < 1e-12 |
| T11 | 正常训练后关闭 PS，快照已保存 | [tests/test_training.py](../tests/test_training.py)::`test_two_worker_processes_complete_training`；[tests/test_checkpoint.py](../tests/test_checkpoint.py)::`test_save_writes_all_required_fields`；[tests/test_recovery.py](../tests/test_recovery.py)::`test_restart_restores_round_and_continues_training` | 已覆盖 | 校验 `latest.json` 的 round_id/weights/bias/learning_rate/timestamp；快照在 PS 进程结束后仍存在 |
| T12 | 重新启动 PS，恢复参数和轮次 | [tests/test_checkpoint.py](../tests/test_checkpoint.py)::`test_trainer_restores_round_id_and_parameters`、`test_corrupt_checkpoint_prevents_server_start`；[tests/test_recovery.py](../tests/test_recovery.py)::`test_restart_restores_round_and_continues_training` | 已覆盖 | 真实新 PS 进程日志出现 `restored checkpoint ... round_id=20`；损坏快照则拒绝启动（退出码 2） |
| T13 | 恢复后继续训练 | [tests/test_checkpoint.py](../tests/test_checkpoint.py)::`test_training_continues_from_restored_round`、`test_invalid_rounds_rejected_after_restore`；[tests/test_recovery.py](../tests/test_recovery.py)::`test_restart_restores_round_and_continues_training` | 已覆盖 | Worker 日志出现 `starting at round 20 with ...`；最终参数与不中断训练 40 轮的参考结果一致 |

## 2. 阶段 5 重点检查项

| 检查项 | 覆盖证据 | 状态 |
|---|---|---|
| 数据生成与 Worker 划分正确性 | `test_model::test_dataset_generation_is_deterministic`、`test_dataset_follows_linear_relation_with_noise`、`test_split_is_disjoint_and_complete`、`test_split_is_balanced`、`test_single_worker_gets_entire_dataset`、`test_build_worker_datasets_uses_configured_worker_ids` | 已覆盖 |
| 梯度计算与加权聚合正确性 | `test_model::test_loss_matches_independent_reference`、`test_gradients_match_independent_reference`；`test_aggregation::*`（含全量梯度对照） | 已覆盖 |
| Barrier 未收齐不更新、收齐后只更新一次 | `test_barrier::test_single_submission_does_not_update_parameters`、`test_concurrent_submissions_update_exactly_once`；`test_rpc::test_one_round_through_rpc_updates_exactly_once` | 已覆盖 |
| 重复提交幂等 | `test_barrier::test_duplicate_submission_is_idempotent` | 已覆盖 |
| 非法 Worker / 轮次 / 样本数 / NaN、Inf | `test_barrier::test_wrong_round_is_rejected_without_state_change`、`test_malformed_submissions_raise`；`test_rpc::test_submit_gradient_rejects_unknown_worker`、`test_submit_gradient_rejects_invalid_sample_count`、`test_get_parameters_rejects_unknown_worker` | 已覆盖；NaN/Inf 在 Trainer 层校验，RPC 层与非法样本数共用 `InvalidSubmissionError → INVALID_ARGUMENT` 路径 |
| Barrier 超时失败且参数不变 | `test_barrier::test_barrier_timeout_marks_training_failed_without_update`；`test_rpc::test_barrier_timeout_is_reported_before_rpc_deadline` | 已覆盖；同时校验错误日志 |
| Checkpoint 原子写入与损坏快照拒绝启动 | `test_checkpoint::test_replace_failure_keeps_previous_snapshot`、`test_incomplete_temp_file_is_not_treated_as_snapshot`、`test_corrupt_snapshot_is_rejected`（19 种非法输入）、`test_server_process_exits_with_corrupt_checkpoint` | 已覆盖；损坏快照时 PS 退出码 2 且日志含明确错误 |
| 恢复参数、轮次、学习率后继续训练 | `test_checkpoint::test_trainer_restores_round_id_and_parameters`、`test_training_continues_from_restored_round`；`test_recovery::*` | 已覆盖 |
| 不同实验 Checkpoint 目录隔离 | `test_checkpoint::test_checkpoint_directories_are_isolated`；`test_recovery::...` 校验两个阶段共用独立目录且不同于基础配置目录 | 已覆盖 |
| 日志记录关键训练过程与错误 | `test_training::test_two_worker_processes_complete_training` 校验 server.log 的逐轮聚合、global_loss、checkpoint saved，以及 Worker 日志的逐轮 local_loss/grad；`test_recovery::test_restart_restores_round_and_continues_training` 校验 save/restore 日志；`test_checkpoint::test_server_process_exits_with_corrupt_checkpoint` 校验错误日志；`test_barrier::test_barrier_timeout_marks_training_failed_without_update` 校验超时失败日志 | 已覆盖 |

## 3. 阶段 6 新增测试

| 测试目标 | 对应测试 | 状态 |
|---|---|---|
| 单 Worker 配置下一次提交即完成一轮 | `test_barrier::test_single_worker_round_completes_with_one_submission` | 已覆盖 |
| JSONL 指标字段、追加写入、文件重置和目录隔离 | `test_metrics::test_writer_writes_one_jsonl_record`、`test_new_writer_starts_a_fresh_file`、`test_metrics_files_in_different_directories_are_isolated` | 已覆盖 |
| Trainer 每轮写入指标且数值与状态一致 | `test_metrics::test_trainer_writes_metrics_after_each_round` | 已覆盖 |
| 指标写入失败不影响训练正确性并记录错误 | `test_metrics::test_metrics_write_failure_does_not_fail_the_round` | 已覆盖 |
| 非法指标记录被拒绝 | `test_metrics::test_load_metrics_rejects_invalid_records` | 已覆盖 |
| 瞬时文件锁下原子替换重试（Windows） | `test_checkpoint::test_transient_file_lock_is_retried` | 已覆盖 |
| 真实训练产生 100 行指标且最终值与 Checkpoint/汇总一致 | `test_training::test_two_worker_processes_complete_training` | 已覆盖 |
| 恢复后指标从恢复轮次继续 | `test_recovery::test_restart_restores_round_and_continues_training` | 已覆盖 |

## 4. 阶段 7 交付验证

| 测试目标 | 对应测试 | 状态 |
|---|---|---|
| README 中的单 Worker + 独立 Checkpoint 命令可执行，且单 Worker 使用全量数据、忽略基础配置目录 | `test_training::test_run_training_cli_single_worker_with_checkpoint_override` | 已覆盖 |

## 5. 测试隔离与可重复性

- [tests/conftest.py](../tests/conftest.py) 默认关闭 Checkpoint，并让服务器绑定随机端口，防止读写开发者目录。
- 涉及 Checkpoint、日志和真实进程的用例全部使用 pytest `tmp_path`，不会互相污染。
- 真实多进程用例通过 `socket` 获取空闲端口；启动前不依赖固定端口或固定休眠。
- 多线程同步使用条件轮询、`threading.Event` 和带超时的 `join`，不依赖单一固定 `sleep` 把握时序。
- 端到端用例除退出码外，还校验最终轮次、参数、训练状态、快照内容和日志内容。

## 6. 已知边界（不属于本阶段范围）

- 不测试 Worker 崩溃后的自动重新加入（规格明确不实现）。
- 不模拟真实 `kill -9` 恰好在写盘过程中发生的场景；原子性通过 `os.replace` 失败注入和崩溃临时文件验证。
- 性能实验由 `scripts/run_benchmark.py` 与 `docs/experiment.md` 记录，不作为 pytest 用例（运行时间较长且依赖机器状态）。
- 恢复后不会重建启动前的 `completed_rounds` 历史，因此重启前已结束轮次的“重复提交”会被当作非法轮次拒绝；未完成轮次的梯度本就不保存（规格 6.4/16.3）。
