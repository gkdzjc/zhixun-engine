# 工程问题修复（2026-11-27）

本文件对应组员提出的三个工程问题。

## C 数据准备与 wall-clock

- `WorkspaceV2Source` 现在把 SDK 已解析的行直接交给规范化器，不再先生成
  JSONL 字符串再解析。
- C 单轮准备实测从约 `5.06s / 1.08GB` 降到约 `2.78s / 0.58GB`（本机）。
- `RoundContext.started_monotonic` 在读取数据之前创建，因此数据准备时间
  也纳入本轮 wall-clock。

## rows.json 状态上限

- 行状态改为固定大小的 Bloom filter（`row-bloom-v1`），不再保存无界的
  全部哈希字符串。
- C 单轮 `rows.json` 约 `5.33MB`，重复相同轮次不会继续增长。
- `enforce_state_budget()` 现在同时检查文件数量和总字节数。

Bloom filter 有极小的假阳性概率，因此新行识别是保守的；它不会保存验证集
或隐藏集内容。

## SwanLab

- `swanlab==0.10.5` 已成为运行依赖，镜像会安装它。
- 运行记录默认仍保持离线，平台或构建环境可设置
  `SWANLAB_MODE=online` 和 `SWANLAB_API_KEY` 启用在线记录。
- `evidence_status=pending` 时，离线验收整体状态为 `warning`，不会被误当成
  完整最终证据；需要完整证据时必须使用 `--strict-evidence` 或完成 SwanLab
  回填。
