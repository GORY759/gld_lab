# GLD Lab

**GLD Team ROBOCON Quadruped Robot Challenge Series**

面向 ROBOCON 足式机器人挑战赛的四足机器人强化学习训练与仿真验证框架。

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB) ![Isaac Lab](https://img.shields.io/badge/Isaac%20Lab-3.0-76B900) ![PyTorch](https://img.shields.io/badge/PyTorch-RL-EE4C2C) ![Physics](https://img.shields.io/badge/Physics-OvPhysX-blue) ![Algorithm](https://img.shields.io/badge/Algorithm-PPO-orange) [![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<p align="center">
  <img src="robot_descriptions/standing_pose.png" alt="GLD Quadruped Robot" width="600">
</p>

> **Main 分支：** 面向四足机器人基础运动与复杂地形适应研究，包含 Flat 和 Rough 训练任务。竞赛专项越障任务请参阅 [develop 分支](https://github.com/GORY759/gld_lab/tree/develop)。

## 1. 项目介绍

GLD Lab 面向自研四足机器人的运动控制、步态生成、速度指令跟踪与复杂地形适应研究。

项目基于 NVIDIA Isaac Lab 3.0 的 Manager-Based RL 框架，采用仓库内基于 PyTorch 的 PPO 强化学习实现，结合基于运动学的参考步态与强化学习残差控制（Residual RL），提供从机器人建模、任务配置、并行训练、策略回放到模型导出与浏览器离线仿真的工作流程。

主要功能：

- 四足机器人 URDF 建模及关节执行器配置。
- 平地站立、前后运动、横移、转向及组合速度指令跟踪。
- 台阶、高低方块、随机起伏及坡面等复杂地形训练。
- 对角小跑（Trot）参考步态、线性化逆运动学与残差策略控制。
- PPO、非对称 Actor-Critic、GAE、对称性约束、域随机化及课程学习。
- TensorBoard 训练监控、Viser 策略回放、TorchScript / ONNX 导出及 MuJoCo 浏览器离线仿真。

## 2. 开发环境与技术栈

| 环境 / 框架 | 版本与说明 |
| --- | --- |
| 操作系统 | 推荐 Ubuntu 22.04 / 24.04（Linux x86_64），以 Isaac Lab 的兼容性要求为准 |
| Python | 3.12，项目声明 `>=3.12` |
| Isaac Lab | 3.0 系列，Manager-Based RL |
| 物理仿真 | OvPhysX，默认物理后端 |
| PyTorch / CUDA | 开发环境版本记录为 PyTorch 2.11.0+cu130 / CUDA 13.0（PyTorch 构建版本）；实际使用需与 Isaac Lab、NVIDIA 驱动兼容 |
| 强化学习算法 | 仓库内 PPO 实现，不依赖 RSL-RL 训练入口 |
| Gymnasium | 任务注册与环境交互 |
| TensorBoard / Viser | 训练数据分析与仿真可视化 |
| ONNX / ONNXScript | 策略模型导出 |
| MuJoCo WASM | 浏览器端离线仿真 |

项目主要使用 Python 开发，机器人模型采用 URDF / XML 和 STL，浏览器离线仿真采用 HTML、CSS、JavaScript 和 WebAssembly。

环境搭建请参考 [Isaac Lab 官方安装文档（v3.0.0）](https://isaac-sim.github.io/IsaacLab/v3.0.0/source/isaaclab/installation.html)，配置支持 CUDA 的 NVIDIA GPU 环境，并确保已安装 OvPhysX 和 Viser 对应依赖。当前任务默认采用 OvPhysX，可通过 Kit-less 路线运行，无需启动完整的 Isaac Sim 图形界面。

GLD Lab 作为独立 Python 扩展包使用，包依赖见 [`source/gld_lab/setup.py`](source/gld_lab/setup.py) 和 [`extension.toml`](source/gld_lab/config/extension.toml)。完成上游环境配置后，将 `source/gld_lab` 安装至同一 Python 环境（推荐 editable 模式），并保留完整仓库目录及机器人模型资源。开发时使用的 Conda 环境名为 `env_isaaclab_300`，复现时可自行命名。项目未锁定所有依赖版本，实际环境组合需自行验证。

## 3. 项目结构

```text
gld_lab/
├── robot_descriptions/                 # 机器人模型资源
│   ├── meshes/                         # STL 网格
│   ├── urdf/urdf3.urdf                  # URDF 机器人模型
│   └── standing_pose.png               # 机器人标称站姿
├── scripts/
│   ├── train.py                        # 强化学习训练与续训
│   ├── play.py                         # 策略回放与模型导出
│   └── cli_args.py                     # 命令行参数与模型加载
├── source/gld_lab/
│   ├── config/extension.toml           # 扩展配置
│   ├── setup.py                        # Python 包及依赖配置
│   ├── pyproject.toml                  # Python 构建配置
│   └── gld_lab/
│       ├── assets/
│       │   └── gld_robot.py            # 机器人与执行器配置
│       ├── algorithms/
│       │   ├── actor_critic/mlp.py     # Actor-Critic 网络
│       │   ├── algorithms/ppo.py       # PPO 算法实现
│       │   ├── runners/
│       │   │   ├── on_policy_runner.py # 训练循环、日志与模型保存
│       │   │   └── wrapper.py          # Isaac Lab 环境适配
│       │   ├── storage/rollout_storage.py # 采样缓存、GAE 与回报计算
│       │   └── utils/common_modules.py # 网络构建工具
│       └── tasks/manager_based/locomotion/
│           ├── agents/ppo_cfg.py      # 通用 PPO 参数配置
│           └── robots/gld/
│               ├── __init__.py         # Gymnasium 任务注册
│               ├── flat_env_cfg.py     # 平地任务配置
│               ├── rough_env_cfg.py    # 复杂地形任务配置
│               ├── agents/ppo_cfg.py   # 任务专用 PPO 参数配置
│               └── mdp/
│                   ├── rewards.py     # 步态、动作、观测、奖励及课程函数
│                   └── symmetry.py   # 观测与动作镜像映射
├── rough_offline_testing.html          # 浏览器端复杂地形离线仿真
├── logs/                               # 运行时生成的训练日志与模型
├── .gitignore
├── LICENSE                             # 仓库级 MIT 许可证
└── README.md
```

目录树省略部分包初始化文件。`logs/` 为运行时生成目录，不纳入版本管理。

训练入口通过 Gymnasium Task ID 加载任务环境和 PPO 配置；Isaac Lab 负责物理仿真及环境交互，环境适配器将观测、奖励和终止信息传递至 Runner，由 PPO 完成策略更新。

## 4. 机器人模型与控制框架

机器人采用自由基座四足结构，每条腿包含三个主动关节，共 12 个关节。模型资源位于 [`robot_descriptions/`](robot_descriptions/)，关节顺序、初始姿态、执行器及运动学参数由 [`gld_robot.py`](source/gld_lab/gld_lab/assets/gld_robot.py) 统一定义。

| 参数 | 配置 |
| --- | --- |
| 关节顺序 | FL → FR → BR → BL，每腿 Hip、Thigh、Calf |
| 执行器 | DCMotor，参考 Unitree GO-M8010-6 关节侧特性 |
| 仿真周期 | 0.005 s（200 Hz） |
| 控制降采样系数（Decimation） | 4 |
| 策略控制周期 | 0.02 s（50 Hz） |
| 单回合时长 | 20 s |

### Residual RL

项目并非直接由神经网络生成完整关节目标，而是根据速度指令生成对角小跑参考步态，通过站姿附近的线性化足端逆运动学得到关节参考增量，再叠加 Actor 输出的残差动作。

```mermaid
flowchart LR
    A[速度指令] --> B[Trot 参考步态]
    B --> C[线性化足端 IK]
    D[Actor] --> E[12 维残差动作]
    C --> F[关节目标生成]
    E --> F
    F --> G[限幅与 PD 控制]
    G --> H[机器人]
    H --> I[状态观测]
    I --> D
    A --> D
```

最终关节目标由标称站姿、参考步态关节增量及缩放后的强化学习残差组成，并经过关节软限位、目标变化率限制等处理；训练时还可模拟动作延迟。具体实现位于 `mdp/rewards.py` 和 `assets/gld_robot.py`。

## 5. 训练任务

| 训练任务（Train） | 回放任务（Play） | 说明 |
| --- | --- | --- |
| `GLD-Velocity-Flat-v0` | `GLD-Velocity-Flat-Play-v0` | 平地速度跟踪 |
| `GLD-Velocity-Rough-v0` | `GLD-Velocity-Rough-Play-v0` | 复杂地形速度跟踪 |

### Flat：平地运动

在平坦地面上学习零速站立、前后运动、横移、转向及组合速度指令跟踪。奖励设计主要考虑速度跟踪、机身稳定性、参考步态、足端滑移与关节约束。

对应配置：[`flat_env_cfg.py`](source/gld_lab/gld_lab/tasks/manager_based/locomotion/robots/gld/flat_env_cfg.py)。

### Rough：复杂地形运动

在 Flat 基础配置上增加上下行台阶、高低方块、随机起伏及上下行坡面六类地形，并引入高度扫描、地形相关奖励与课程学习。Actor 通过本体感知历史学习地形适应能力，高度扫描用于 Critic 特权观测及地形相关环境计算。

对应配置：[`rough_env_cfg.py`](source/gld_lab/gld_lab/tasks/manager_based/locomotion/robots/gld/rough_env_cfg.py)。

### 基础训练配置

| 参数 | Flat | Rough |
| --- | --- | --- |
| 默认并行环境数 | 4096 | 4096 |
| Actor 观测历史 | 3 帧 | 10 帧 |
| Actor 输入维度 | 141 | 470 |
| Critic 输入维度 | 54 | 89（默认高度扫描配置） |
| Actor 输出维度 | 12 | 12 |
| Actor / Critic 隐藏层 | 256, 256, 128 | 512, 256, 128 |
| 默认训练迭代数 | 5001 | 5001 |

表中为当前默认配置，实际网络输入维度以运行时输出为准。两类任务均采用非对称 Actor-Critic 架构。Actor 观测包含机身角速度、投影重力、速度指令、关节位置与速度、上一关节目标及步态时钟；Critic 额外使用机身线速度、足端接触等特权信息。Rough 的 Critic 还包含地形高度扫描。训练阶段采用域随机化与对称性损失，Play 阶段关闭或减少训练扰动。

Flat 与 Rough 的默认网络结构及观测维度不同，不应直接互换 checkpoint。完整参数以相应环境配置及 `agents/ppo_cfg.py` 为准。

## 6. 训练、回放与断点续训

以下命令均针对当前 `main` 分支，在已激活且配置完成的 Python 环境中，从 `gld_lab` 仓库根目录执行。任务默认使用 OvPhysX，无需额外指定物理后端。

### Train

```bash
# Flat
python scripts/train.py --task=GLD-Velocity-Flat-v0 --num_envs 4096 --seed 42 --viz none

# Rough
python scripts/train.py --task=GLD-Velocity-Rough-v0 --num_envs 4096 --seed 42 --viz none
```

首次运行或调试任务时，可将 `--num_envs` 降至 32 或 64，再根据显存情况增加环境数。`--viz none` 仅关闭可视化，不影响物理仿真和策略训练。

### Play

```bash
# Flat
python scripts/play.py --task=GLD-Velocity-Flat-Play-v0 --num_envs 1 --viz viser

# Rough
python scripts/play.py --task=GLD-Velocity-Rough-Play-v0 --viz viser

# 指定训练目录与 checkpoint
python scripts/play.py --task=GLD-Velocity-Rough-Play-v0 \
    --load_run 'YOUR_RUN_FOLDER' --checkpoint 'model_3000\.pt' --viz viser
```

Viser 的访问地址见启动日志。不指定模型时，脚本按默认规则查找匹配的 checkpoint，并非根据训练奖励自动选择最佳模型。

### Resume

```bash
python scripts/train.py --task=GLD-Velocity-Rough-v0 \
    --num_envs 4096 --seed 42 --viz none --resume \
    --load_run 'YOUR_RUN_FOLDER' --checkpoint 'model_3000\.pt' \
    --max_iterations 2000
```

`YOUR_RUN_FOLDER` 和 `model_3000.pt` 为示例，替换为实际训练目录及模型文件。续训加载网络权重、优化器状态及训练迭代进度，并创建新的日志目录；上述命令表示在已有进度基础上继续训练 2000 次迭代。环境由当前任务配置重新构建，并非恢复全部仿真状态。

### 常用参数

| 参数 | 说明 |
| --- | --- |
| `--task` | 选择训练或回放任务 |
| `--num_envs` | 并行环境数量 |
| `--seed` | 环境随机种子（Train） |
| `--max_iterations` | 本次训练迭代次数（Train） |
| `--device` | 仿真及训练设备，例如 `cuda:0` |
| `--run_name` | 自定义训练记录名称 |
| `--experiment_name` | 自定义实验目录，续训与回放时保持一致 |
| `--resume` | 启用断点续训 |
| `--load_run` | 训练目录名称匹配规则（正则表达式） |
| `--checkpoint` | 模型文件匹配规则（正则表达式） |
| `--viz none` / `--viz viser` | 关闭可视化 / 启用 Viser |

训练时也可通过 `algorithm.learning_rate=3e-4` 等点号参数覆盖已有 PPO 配置。环境奖励、观测和地形参数仍在对应任务配置文件中修改。

## 7. 训练日志与数据分析

训练日志默认存放于 `logs/ppo/gld_flat/` 或 `logs/ppo/gld_rough/`，每次训练生成独立的时间戳目录，包含：

| 文件 | 用途 |
| --- | --- |
| `params/env.yaml` | 本次训练的环境配置 |
| `params/agent.yaml` | 网络与 PPO 算法配置 |
| `events.out.tfevents.*` | TensorBoard 训练数据 |
| `model_*.pt` | 训练 checkpoint，默认每 100 次迭代保存 |
| `exported/` | 策略回放或导出后生成的模型目录 |

使用 TensorBoard 查看训练数据：

```bash
tensorboard --logdir logs/ --port 6006
```

浏览器访问 [http://localhost:6006](http://localhost:6006)。如仅查看某个任务，可将 `--logdir` 指向对应的实验目录。重点关注 `Train/mean_reward`、`Train/mean_episode_length`、`Loss/*`、`Episode/*`、`Metrics/actuator_power` 及 Rough 任务的 `Metrics/residual_clip_fraction` 等指标，结合策略回放、速度跟踪、跌倒情况和动作输出进行综合评估。其中 `Metrics/actuator_power` 为各关节力矩与角速度乘积绝对值之和的环境平均值，是仿真机械功率指标，并非实物电功耗。

## 8. 模型导出与离线仿真

### Policy Export

`play.py` 支持将 Actor 导出为 TorchScript（`policy.pt`）和 ONNX（`policy.onnx`）。正常回放时也会自动导出策略，可使用 `--export_policy` 仅导出后退出。

导出的模型默认保存在对应 checkpoint 目录下的 `exported/` 中，也可通过 `--export_dir` 指定位置。导出 Actor 的输出为 12 维残差动作，不是完整的关节目标或力矩。进行 Sim-to-Sim 或 Sim-to-Real 时，需要同步实现观测历史及缩放、关节映射、参考步态、残差处理和底层关节控制。

### MuJoCo Offline Testing

[`rough_offline_testing.html`](rough_offline_testing.html) 提供基于 MuJoCo WebAssembly 的六类地形浏览器离线仿真。下载后使用支持 WebAssembly 和 `DecompressionStream` 的现代浏览器打开，无需运行 Isaac Lab 训练环境。

- `W / S`：前进 / 后退
- `A / D`：左转 / 右转
- `← / →`：左移 / 右移

HTML 中内置固定版本的机器人模型与策略，重新训练或导出模型不会自动更新该文件。目前仓库主要提供训练、仿真与导出功能，不包含完整实物实时控制和通信部署程序；仿真表现不代表已完成实物验证。

## 9. 二次开发

| 开发方向 | 对应文件 |
| --- | --- |
| 机器人模型、关节与电机参数 | `robot_descriptions/`、`assets/gld_robot.py` |
| 场景、指令、观测、奖励与随机化 | `flat_env_cfg.py`、`rough_env_cfg.py` |
| 参考步态、动作、奖励及课程函数 | `mdp/rewards.py` |
| 镜像对称性约束 | `mdp/symmetry.py` |
| PPO 参数、网络与训练配置 | `agents/ppo_cfg.py`（通用及任务专用） |
| PPO 算法逻辑 | `algorithms/algorithms/ppo.py` |
| 训练流程与日志记录 | `algorithms/runners/on_policy_runner.py` |
| 新任务注册 | `robots/gld/__init__.py` |

新增任务建议继承现有 Flat 或 Rough 环境配置，定义独立的 Train / Play 配置及 PPO 参数，并注册新的 Task ID。修改观测、动作或关节结构时，应同步检查网络维度、镜像映射及部署接口。

## 10. 参考与致谢

感谢以下开源项目及研究工作：

- [NVIDIA Isaac Lab](https://github.com/isaac-sim/IsaacLab)
- [PyTorch](https://pytorch.org/)
- [Gymnasium](https://gymnasium.farama.org/)
- [MuJoCo](https://github.com/google-deepmind/mujoco)
- [Viser](https://github.com/nerfstudio-project/viser)
- [Proximal Policy Optimization Algorithms (PPO)](https://arxiv.org/abs/1707.06347)
- [Generalized Advantage Estimation (GAE)](https://arxiv.org/abs/1506.02438)
- [DDT Lab](https://github.com/DDTRobot/DDT_Lab)：为本项目的强化学习训练框架设计与工程组织提供了参考

## 11. 开源许可证

本仓库根目录提供 [MIT License](LICENSE)。项目中由相应权利人以 MIT 许可发布的原创内容，可按照该许可证进行使用、复制、修改和分发；使用及再分发时须保留适用的版权声明和许可证文本。

部分源文件保留 Isaac Lab 的 BSD-3-Clause 版权及许可声明，此类文件及其他第三方代码、依赖库、模型资源和内嵌组件仍受各自适用的许可证及授权条件约束。仓库级 MIT 许可证不替代原有第三方许可证，也不扩大任何第三方资源的授权范围。使用、修改或再分发时，应遵守相关许可条款，并保留必要的版权声明、许可证全文及免责声明。

项目按适用许可证所规定的方式提供，不附带额外保证。涉及实物机器人部署时，应独立验证策略、控制接口及安全保护机制。