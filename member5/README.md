# 成员 5：评测、上线门控与实验记录

## 已提供

- `member5.evaluator:EvaluationGate`：校验候选检查点及父哈希，在独立验证集上
  比较当前模型和候选模型。
- `compare_metrics()`：统一处理最大化/最小化指标，检查主指标提升和辅助指标
  最大退化。
- `member5.record:write_round_record()`：每轮生成不可覆盖的本地 JSON 记录，
  默认离线；设置 `SWANLAB_MODE=online` 时尝试上传 SwanLab。

门控不会修改当前模型。候选失败或未达到门控要求时返回 `rollback`，编排器继续
选择父产物。

## 配置

`configs/harness.member5.json` 已注册评测组件，但成员 4 尚未提交真实
`train_candidate`，所以当前只能执行 `no_update`。训练组件到位后，在
`pipeline.train_candidate` 中加入其 `module:Class`。

## 必需测试

```bash
python -m pytest -q tests/test_member5_gate.py tests/test_member5_records.py
```

测试使用真实 A 基线检查点验证加载，使用注入的轻量评测函数覆盖提升、退化和
检查点损坏分支，不访问外网。
