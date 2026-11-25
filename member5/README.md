# 成员 5：评测、上线门控与实验记录

## 已提供

- `member5.evaluator:EvaluationGate`：校验候选检查点及父哈希，在独立验证集上
  比较当前模型和候选模型。
- `compare_metrics()`：统一处理最大化/最小化指标，检查主指标提升和辅助指标
  最大退化。
- `member5.record:write_round_record()`：每轮生成不可覆盖的本地 JSON 记录，
  默认离线；设置 `SWANLAB_MODE=online` 时尝试上传 SwanLab。
- `member5.robustness`：按分组确定性拆分验证集，分别比较父模型和候选模型。
  它只记录稳健性风险，不擅自改变现有 `promote / rollback` 结论。
- `member5.metrics`：生成分类逐类 precision/recall/F1、Macro 指标和混淆矩阵；
  回归额外记录最差批次 RMSE/MAE。详细指标保存在独立审计文件中，不改变门控。
- `member5.audit`：检查父/候选哈希、真实调用 ID、指标方向、门控理由和
  自适应候选试验，并生成 Markdown、CSV、JSON 三种验收汇总。

门控不会修改当前模型。候选失败或未达到门控要求时返回 `rollback`，编排器继续
选择父产物。

## 配置

`configs/harness.member5.json` 已注册评测组件，并启用两折稳健性审计。
成员 4 的 `train_candidate` 合并后，再把其 `module:Class` 注册到
`pipeline.train_candidate`。稳健性审计失败只写入门控理由和
`members/evaluation/`，不会代替正式门控规则。

自适应候选的成员 4 应在 `candidate.config` 中保留：

- `selected_plan`
- `trials`
- 每个 trial 的 `best_epoch`、`training_rows`、`best_metrics`
- 剪枝迁移信息、历史回放行数和失败原因

成员 5 验收工具会把这些字段整理进总表；字段缺失会标记为错误或警告。

## 必需测试

```bash
python -m pytest -q tests/test_member5_gate.py tests/test_member5_records.py
```

测试使用真实 A 基线检查点验证加载，使用注入的轻量评测函数覆盖提升、退化和
检查点损坏分支，不访问外网。

新增验收和稳健性测试：

```bash
python -m pytest -q tests/test_member5_audit.py tests/test_member5_robustness.py
```

## 生成验收报告

平台轮次结束后，把 `/workspace/records` 目录导出到开发机，然后运行：

```bash
python scripts/member5_report.py \
  --records /workspace/records \
  --output /workspace/member5-report
```

如果 Windows 虚拟环境不能直接执行脚本文件，可改用：

```powershell
python -X utf8 -m member5.report_cli --records .\records --output .\member5-report
```

输出：

```text
round-summary.json
round-summary.md
round-summary.csv
```

启用了 `detailed_metrics` 后，每轮还会生成：

```text
/workspace/records/member5-metrics/metrics-<task>-<round>.json
```

该文件包含父模型和候选模型的逐类 recall、precision、F1、混淆矩阵或回归
最差批次。汇总 Markdown 会自动附上分类混淆矩阵。

如果用于提交前门禁，可增加 `--fail-on-error`。该选项只根据证据完整性和
标准字段判断，不会把尚未运行的平台实验当成已通过。

## 证据完整性

轮次记录会优先从以下位置解析代码提交号：

```text
ZHIXUN_GIT_COMMIT
GIT_COMMIT
SOURCE_VERSION
/app/GIT_COMMIT
/workspace/GIT_COMMIT
```

正式镜像应由成员 1 在构建时写入提交号。如果 `git_commit` 为空，验收报告会
标记 `GIT_COMMIT_MISSING`，该轮不能作为正式实验证据。
