# 成员 4 合入成员 5（2026-11-28）

目标分支：`feature/member5-evaluation-logging`。
合入来源：`feature/member4-training`，提交 `ab0ab50370489187a3a3c2660e65fae20348557e`。
来源已包含成员 5 原提交，使用 fast-forward 保留双方历史。

本轮在成员 5 分支上补充了稳定冠军的有限探测策略：

- A、B、C 均在连续 4 个稳定轮次后允许一次探测；
- 探测最多比较 1 个候选、每候选 1 个 epoch，且 CPU 至少剩余 25%；
- 连续 2 次探测均未提升后冷却 8 个稳定轮次；
- 成功上线或发生普通数据驱动训练时重置探测失败序列；
- 候选仍必须通过与父模型相同的成员 5 验证门控，策略层不能直接上线。

无新增训练数据且成绩未下降时，探测到期会给出 `finetune` 和
`adaptive_update(1,1)` 提示；未到期或处于冷却期时保持 `no_update`。
性能退化、明确新工况和真实新增数据仍走原有训练路径。

诊断日志的 `rows.new` 现在只表示本轮新增训练行；验证集行数单独记录在
`rows.validation`，`rows.new_known` 表示行差分是否可用。

策略版本升级为 `member4-champion-challenger-v2`。

验证环境：Windows、Python 3.12.10、NumPy 1.26.4、pytest 9.2.0、SDK 1.0.5。

- 全套 UTF-8 运行：280 passed、11 skipped、2 deselected。
- 策略、成员2、成员3提示与轮次守卫专项：57 passed。
- 协议子进程专项：11 passed。
- 跳过：10 项镜像验收（未配置镜像），1 项 Windows 符号链接权限测试。
- 排除：两个依赖 POSIX SIGTERM 语义的用例（Windows 会直接终止进程）。

本次未构建或提交平台镜像，测试结果不代表隐藏测试集效果改善。
