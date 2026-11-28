# 成员 4 合入成员 5（2026-11-28）

目标分支：`feature/member5-evaluation-logging`。
合入来源：`feature/member4-training`，提交 `ab0ab50370489187a3a3c2660e65fae20348557e`。
来源已包含成员 5 原提交，使用 fast-forward 保留双方历史。

本轮在成员 5 分支上补充了稳定冠军的有限探测策略：

- A、B、C 均在连续 4 个稳定轮次后允许一次探测；
- 探测最多比较 1 个候选、每候选 1 个 epoch，且 CPU 至少剩余 25%；
- 连续 2 次探测均未提升后冷却 8 个稳定轮次；
- 成功上线或发生普通数据驱动训练时重置探测失败序列；
- 只有实际生成候选并进入门控的探测才累计失败，决策到期但没有训练不计入；
- 决策层强制探测为 1 个候选、1 个 epoch，冷却期内不开放训练动作；
- 本轮出现退化或新增训练数据时，优先执行本轮训练，历史探测资格失效；
- 候选仍必须通过与父模型相同的成员 5 验证门控，策略层不能直接上线。

无新增训练数据且成绩未下降时，探测到期会给出 `finetune` 和
`adaptive_update(1,1)` 提示；未到期或处于冷却期时保持 `no_update`。
性能退化、明确新工况和真实新增数据仍走原有训练路径。

诊断日志的 `rows.new` 现在只表示本轮新增训练行；验证集行数单独记录在
`rows.validation`，`rows.new_known` 表示行差分是否可用。

策略版本升级为 `member4-champion-challenger-v3`，决策提示升级为
`member3-decision-v6`。

验证环境：Windows、Python 3.12.10、NumPy 1.26.4、pytest 9.2.0、SDK 1.0.5。

- 主机全套 UTF-8 运行：286 passed、13 skipped、2 deselected。
- 镜像验收：12 passed，包含 A/B/C 预测、A/C 单轮、B/C 各 5 轮稳定探测、
  非 root、离线只读和 SIGTERM。
- 跳过：12 项镜像验收在主机无 Docker 时跳过，1 项 Windows 符号链接权限测试；
  镜像测试已在 Linux VM 中全部执行。
- 排除：两个依赖 POSIX SIGTERM 语义的用例（Windows 会直接终止进程）。

测试结果不代表隐藏测试集效果改善。平台仍以上传镜像后的真实试运行为准。
