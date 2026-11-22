# 成员 5 验收记录

日期：2026-11-20

## 已验证功能

| 功能 | 证据 |
| --- | --- |
| 候选模型与当前模型比较 | A/B/C 官方检查点在相同验证集上完成评测；105 项测试全部通过 |
| 上线门控 | 集成测试验证候选提升时返回 `promote`，提交候选产物并选择 `model-2` |
| 回滚门控 | 集成测试验证候选退化、相同、损坏或父哈希不符时返回 `rollback`，继续选择父产物 |
| 本地轮次记录 | 每轮生成不可覆盖的 JSON 和 `index.jsonl`；断网时仍可写入 |
| SwanLab 在线记录 | 已创建公开冒烟实验，在线上传 22 条记录并正常结束 |
| Docker 环境 | 4 CPU、8 GB、`--network none`、非 root 用户下启动成功 |
| 模型权重合规 | 镜像中未发现 `.npz`、`.pt`、`.pth` 或 `.safetensors` 文件 |

## 公开 SwanLab 冒烟实验

- 项目：`zhixun-engine`
- 实验：`SMOKE-MEMBER5-round-0001-no_update-round-re`
- 链接：https://swanlab.cn/@Bay/zhixun-engine/runs/tbtm6can
- 状态：Finished

该记录只验证在线写入，不是比赛训练成绩。

## 镜像

- 镜像名：`zhixun-harness:member5`
- 镜像 ID：`sha256:b5c187df16139c73e1aee3e7bbbbaf7812cfc1b5a422683b39ab39ac862b525f`
- 镜像大小：约 328 MB
- 运行用户：`65534:65534`
- 入口：`python3 /app/harness.py`

## 当前依赖边界

成员 4 的真实 `train_candidate` 已合入。`tests/test_full_system.py` 现在使用
真实成员二诊断、成员三决策校验、成员四 A 包续训和成员五门控跑通一轮：
Macro-F1 从 0.7140 提升到 0.7257，候选被采纳。该结果来自本地 CPU 测试宿主，
不是平台正式评分；正式 Linux/amd64 镜像和平台试运行仍需完成。
