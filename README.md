# 智训引擎：工业模型自进化系统

第二届北京市大学生“人工智能+”创新大赛“智训引擎”赛题项目。

本项目面向数据持续变化的工业场景，目标是在没有人工干预的情况下完成：

```text
漂移监测 -> 诊断归因 -> 实验优化 -> 评估上线 -> 失败回滚
```

系统既支持对工业模型进行持续训练，也支持通过大模型智能体与 Harness
自动选择优化策略。所有训练、调整和评估实验都需要记录到 SwanLab。

> 当前状态：项目骨架和开发环境已经建立，正在等待官方数据包、评测 SDK
> 和《实验记录规范》。在收到官方资料前，不猜测数据字段或评测接口。

## 新手先理解三个工具

| 工具 | 作用 | 不是什么 |
| --- | --- | --- |
| Git / GitHub | 保存代码、配置和修改历史，方便多人协作与回滚 | 不负责训练模型 |
| PyTRiO | 提供远程大模型训练和推理算力 | 不会自动替我们完成比赛系统 |
| SwanLab | 记录指标、参数、日志和实验链接 | 不负责训练或提供模型算力 |

本地程序负责数据处理、训练控制、评估和上线决策；PyTRiO 负责执行远端
计算；SwanLab 负责保存实验过程。三者是配合关系。

## 当前环境

- 团队开发环境：macOS（Apple Silicon）与 Windows 10/11
- Python：官方要求 3.10 及以上；团队正式开发时建议统一锁定 Python 3.12
- 当前 macOS 开发环境：Python 3.15.2，已通过基础连通性验证
- 项目管理：Git + 私有 GitHub 仓库
- 代码编辑器：Visual Studio Code
- 实验记录：SwanLab
- 远端训练与推理：PyTRiO
- 本机 GPU：无

官方说明基础任务可以使用普通 CPU，并可能提供预提取特征。是否需要在本地
使用深度学习框架，以官方数据包的依赖说明为准。

## Windows 兼容性

模型的前向传播、反向传播和推理在 PyTRiO 云端执行，因此 Windows 成员的
电脑没有 NVIDIA GPU，也不会影响远端模型训练。

需要保证兼容的是 Windows 成员本地运行的部分：

- PyTRiO 和 SwanLab 的 Python SDK
- 数据读取与特征处理
- Harness 状态机与工具调用
- 单元测试、日志处理和文件读写
- 最终提交的系统镜像与运行入口

### 推荐方案：Windows + WSL2

可选的团队统一方案是让 Windows 成员使用 WSL2 和 Ubuntu。它便于统一
shell、文件路径和 Python 行为，也方便后续使用容器工具。该方案是我们的
开发建议，不是官方公布的评测要求。

在管理员 PowerShell 中安装 WSL：

```powershell
wsl --install -d Ubuntu
```

安装完成并重启后，从开始菜单打开 Ubuntu，然后执行：

```bash
sudo apt update
sudo apt install -y python3 python3-venv python3-pip git
```

建议把代码放在 WSL 的 Linux 文件系统中，例如：

```text
~/projects/zhixun-engine
```

不要把项目放在 `/mnt/c` 下进行大量训练和文件读写，否则可能明显变慢。

在 VS Code 中安装 **WSL** 扩展，执行 `WSL: Connect to WSL`，再打开 Linux
文件系统中的项目。

### 备选方案：Windows 原生环境

如果暂时不安装 WSL，也可以直接在 Windows PowerShell 中开发。先打开
PowerShell，进入项目目录：

```powershell
cd path\to\智训引擎
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

确认解释器：

```powershell
python --version
where.exe python
```

路径中应包含 `.venv\Scripts\python.exe`。在 VS Code 中选择：

```text
.venv\Scripts\python.exe
```

如果 PowerShell 不允许激活脚本，可以只对当前终端临时放行：

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Windows 原生环境可以调用 PyTRiO 远端训练。正式提交前必须在组委会公布的
基础镜像或运行环境中完成端到端验证；在官方说明发布前，不能推定评测环境
一定是某个操作系统。

### 跨平台开发规则

为了避免 macOS、Windows 和 Linux 之间出现隐藏差异，所有成员必须遵守：

- Python 路径使用 `pathlib.Path`，不要写死 `/` 或 `\`。
- 核心入口使用 Python 模块或跨平台 CLI，不要把业务逻辑只写在 shell 脚本中。
- 不依赖 `source`、`bash`、`chmod`、符号链接或 POSIX 信号实现核心功能。
- 文件名区分大小写，不使用 Windows 专属字符。
- 文本文件统一使用 UTF-8；Git 统一管理换行符。
- 第三方依赖必须写入项目依赖文件并锁定版本。
- 提交前由至少一名不同操作系统的成员运行测试，或者统一在相同的容器中
  运行测试。
- 最终运行结果以组委会评测环境和官方基础镜像为准，不以某位成员的电脑
  或未经确认的本地环境为准。

## 系统架构

```mermaid
flowchart LR
    A[数据流] --> B[漂移监测]
    B --> C[诊断归因]
    C --> D{优化策略}
    D --> E[持续训练]
    D --> F[Harness / Agent]
    E --> G[候选模型]
    F --> G
    G --> H[离线评测]
    H --> I{是否优于基线}
    I -- 是 --> J[上线]
    I -- 否 --> K[回滚]
    J --> L[SwanLab 记录]
    K --> L
```

## 目录结构

```text
.
├── src/
│   ├── monitor/       # 漂移监测
│   ├── diagnose/      # 漂移诊断与归因
│   ├── optimize/      # 训练、调参和优化策略
│   ├── evaluate/      # 候选模型评估
│   ├── rollback/      # 回滚与安全保护
│   └── harness/       # 自动闭环和工具调度
├── configs/           # 不含密钥的实验配置
├── scripts/           # 启动、验证、打包脚本
├── tests/             # 单元测试与端到端测试
├── docs/              # 架构、实验规范和运行手册
├── data/              # 官方数据，不提交到 Git
└── swanlab_smoke_test.py
```

模型权重、checkpoint、实验输出和虚拟环境不进入 Git 仓库。

## 快速开始

### 1. 获取代码

仓库建立 GitHub 远程地址后，团队成员使用：

```bash
git clone <私有仓库地址>
cd 智训引擎
```

### 2. 创建虚拟环境

macOS、Linux 或 WSL：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

确认当前使用的是项目环境：

```bash
which python
python --version
```

路径中应该包含 `智训引擎/.venv`。

Windows PowerShell 原生环境：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python --version
where.exe python
```

路径中应该包含 `.venv\Scripts\python.exe`。

### 3. 安装当前平台依赖

依赖清单将在官方数据包发布后锁定。当前环境已使用：

```bash
python -m pip install swanlab pytrio jupyterlab ipykernel
```

如项目后续提供 `requirements.txt` 或 `pyproject.toml`，应以锁定版本为准。

### 4. 登录平台

SwanLab：

```bash
swanlab login
swanlab verify
```

PyTRiO：

```bash
trio login
```

API Key 只能保存在本机，禁止提交、截图或发送给他人。

### 5. 验证环境

SwanLab 连通性测试：

```bash
python swanlab_smoke_test.py
```

PyTRiO 只读连接测试：

```bash
python -c "import pytrio as trio; print(trio.ServiceClient().get_supported_models())"
```

连接测试不要提交训练任务，避免误消耗额度。

## 团队协作

### 五人建议分工

| 角色 | 主要职责 |
| --- | --- |
| 队长 / 架构 | 赛题对接、进度管理、接口设计、代码审查和最终材料 |
| 数据 / 漂移 | 数据校验、漂移监测、漂移指标和归因分析 |
| 模型 / 优化 | 静态基线、持续训练、调参和候选模型管理 |
| Harness / 工程 | 自动闭环、PyTRiO 接入、日志、状态机和容器化 |
| 评测 / 实验 | 指标复现、SwanLab 规范、成本统计、对照实验和报告 |

每位成员应有明确主责，同时也应了解另一项工作的基本流程，避免关键工作只由
一人掌握。

### 日常开发流程

开始工作前先同步远程代码：

```bash
git pull --rebase
```

每次修改使用独立分支：

```bash
git switch -c feature/<简短功能名>
```

提交前检查：

```bash
git status
git diff
```

提交并推送：

```bash
git add <本次修改的文件>
git commit -m "<清楚的提交说明>"
git push -u origin HEAD
```

团队成员通过 Pull Request 审查后合并到 `main`。不要把一个成员的全部修改未经
检查直接合并。

## 实验规范

实验名称建议包含日期、任务和关键变量：

```text
20261106_baseline_seed42
20261106_drift_threshold_v1
20261106_retrain_candidate_v1
```

每次实验至少记录：

- 负责人和代码提交版本
- 数据版本或数据哈希
- 模型与 Adapter 路径
- 超参数和随机种子
- 准确性、稳定性等评测指标
- CPU/GPU 时间、Token 和标注成本
- SwanLab 实验链接
- 结论、失败原因和是否回滚

## 当前开发顺序

1. 等待并获取官方数据包、评测 SDK 和《实验记录规范》。
2. 跑通官方静态基线，保存基线分数和资源消耗。
3. 建立数据适配层和可复现的评价流程。
4. 实现漂移监测和诊断。
5. 实现至少一条自动优化路径。
6. 加入候选模型评估、上线和回滚机制。
7. 在断网和资源限制下验证无人干预闭环。
8. 按官方规范制作系统镜像和系统运行说明。

## 安全与合规

- 不把官方隐藏测试集、API Key 或账号密码提交到 GitHub。
- 不访问未授权的外部网络资源。
- 不攻击或绕过评测平台。
- 为自动迭代设置最大轮数、超时、Token、算力和标注预算。
- 任何候选模型上线前必须经过评测；未通过门槛时自动回滚。
- 引用开源代码和模型时遵守对应许可证。

## 当前限制

- 官方数据和评测接口尚未就绪，因此算法代码暂不锁定。
- 正式提交镜像格式、CPU/内存限制和启动命令尚未公布。
- PyTRiO 校选赛阶段没有官方额度，获取账号后不要随意提交训练任务。
- macOS 或 Windows 本地环境只用于开发；正式评测使用组委会统一、离线的
  运行环境，其操作系统、架构和镜像规范尚未在现有赛题规则中明确。

## 相关平台

- [SwanLab](https://swanlab.cn/)
- [PyTRiO](https://pytrio.com/)
- [PyTRiO 文档](https://docs.pytrio.com/)
