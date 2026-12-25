# sim2real 与真机观测验证

本文件记录 `Robot_skill_Mutouren` 的真机观测重建对齐、域随机化评估和部署
ONNX 闭环验证结果。

## 1. 真机观测重建对齐

部署侧 `deployment_runtime.py` 从 IMU 姿态/角速度和 22 关节位置/速度重建：

- `walk_current(1,71)` / `walk_history(1,355)`
- `freeze_obs(1,135)` / `freeze_cmd(1,1)`

关键实现：

- 根节点高度：最低支撑踝的刚体运动学，`ankle_sole_height=0.041 m`
- 根节点水平速度：由最低支撑脚反推，避免摆动脚污染
- 脚部相对位置/速度：Q1 左右腿精确运动学链
- CPG：与官方 Q1 `RuntimeCPG` 的起步相移、停步逻辑一致
- 行走历史：在下一硬件状态到达时更新，与仿真
  `step → update_after_step` 顺序一致

对 `data/official_walk_snapshots.npz` 全部 425 个真实 Q1 行走快照逐元素比较：

| 观测分组 | 索引 | RMSE | 最大绝对误差 |
|---|---:|---:|---:|
| 全部 135 维 | `0:135` | `0.00138` | `0.0468` |
| projected gravity | `0:3` | `9.7e-9` | `3.0e-8` |
| root linear velocity (body) | `3:6` | `0.00533 m/s` | `0.0468 m/s` |
| root angular velocity (body) | `6:9` | `0` | `0` |
| root height | `9:10` | `0.000137 m` | `0.000354 m` |
| hold root height | `10:11` | `0.000137 m` | `0.000354 m` |
| 22 关节位置/速度、冻结姿态、误差、残差 | `11:123` | `0` | `0` |
| 脚部相对位置 | `123:129` | `5.1e-9 m` | `1.5e-8 m` |
| 脚部速度 | `129:135` | `0.00533 m/s` | `0.0468 m/s` |

数据文件：[real_observation_alignment.json](real_observation_alignment.json)。

另外，部署侧 71 维行走观测与官方 Q1 `walk_run` 观测构造逐元素完全一致；
部署 CPG 与向量化官方 CPG 连续 600 tick 的最大状态差为 `0`。

## 2. sim2real 档位

`Q1FreezeHoldVecEnv` 提供两档配置。`hardware` 档除了传感器噪声，还直接模拟
部署侧观测估计器的系统误差：

- 假设最低脚静止，因此根速度和脚速度会带上最低脚真实速度的偏差；根速度
  限幅 0.8 m/s、脚速度限幅 1.5 m/s
- 根节点高度由最低脚相对骨盆高度加 `ankle_sole_height=0.041 m` 重建，并
  限幅到 `[0.20, 0.80] m`
- 关节编码器零偏同时作用于当前关节位置和锁存目标位置；关节误差中抵消
- 动作目标每 50 Hz 帧最多变化 0.2 rad，与部署 Runner 一致
- 最高 2 帧（40 ms）动作延迟、初始线速度/角速度扰动

`hardware` 与 `stress` 的附加高斯观测噪声标准差如下：

| 观测项 | `hardware` sigma | `stress` sigma |
|---|---:|---:|
| projected gravity | 0.010 | 0.020 |
| root linear velocity | 0.020 m/s | 0.080 m/s |
| root angular velocity | 0.030 rad/s | 0.080 rad/s |
| root height | 0.005 m | 0.015 m |
| joint position | 0.006 rad | 0.022 rad |
| scaled joint velocity | 0.050 | 0.300 |
| hold joint position | 0.003 rad | 0.010 rad |
| joint error | 0.006 rad | 0.018 rad |
| last residual scaled | 0.010 | 0.020 |
| foot relative position | 0.006 m | 0.012 m |
| foot velocity | 0.030 m/s | 0.080 m/s |

两档共同包含：

- 关节编码器零偏：`±0.02 rad * level`
- 初始根线速度扰动：`±0.12 m/s * level`
- 初始根角速度扰动：`±0.22 rad/s * level`
- 动作延迟：`round(2 * level)` 个 50 Hz 控制帧（最高 40 ms）
- `level` 对上述所有量线性缩放

`hardware` 档由部署估计器的实测误差（根速度约 `0.005 m/s`、脚速度约
`0.005 m/s`、根高度约 `0.00014 m`）加上安全裕量标定，并叠加上述最低脚
估计误差模型。`stress` 档保留原高强度噪声压力测试。

在扰动/滑动状态下，最低脚可能已经离地，部署估计器的根速度误差会远超正常
行走快照中的 `0.005 m/s`。闭环诊断中观测到的误差为：均值约
`0.067 m/s`、P95 约 `0.39 m/s`、最大约 `2.6 m/s`。EMA、中值滤波、变化率
限制和“候选中最近上一帧”等简单滤波器均未降低 P95，因此最终没有用滤波
掩盖这一物理可观测性问题，而是把它加入训练观测模型。

### 2.1 DWAQ/DreamWaQ 历史速度估计器

QyroTech `qyro_rl_mjlab` 目前只包含 DWAQ/DreamWaQ 的配置声明
（`history_length=5`、CENet 输出 `3 + 16 + 16 = 35` 维），没有可直接加载
的模型文件。本仓库按该契约为 Q1 实现并训练了可导出 ONNX 的 CENet：

- 输入：10 帧 × 59 维硬件可观特征
  - projected gravity、base angular velocity
  - 22 关节位置、22 缩放关节速度、6 脚部相对位置
  - 最低脚速度先验（用于在扰动下学习何时信任/纠正运动学估计）
- 输出：`velocity(3) + latent_mu(16) + latent_log_std(16)`
- 训练：官方行走序列 + 当前冻结策略在 `hardware` 扰动下的真实闭环轨迹，
  真值标签为模拟器的 `base_lin_vel_b`
- 损失：速度 MSE + `1e-4 ×` 潜变量 KL（DreamWaQ 式正则）

验证集速度估计误差（完整数据见
[dwaq_velocity_validation.json](dwaq_velocity_validation.json)）：

| 验证集 | DWAQ RMSE | DWAQ P95 | 最低脚基线 RMSE | 基线 P95 |
|---|---:|---:|---:|---:|
| 全部验证窗口 | `0.01708 m/s` | `0.04119 m/s` | `0.02546 m/s` | `0.04312 m/s` |
| 扰动冻结轨迹 | `0.01932 m/s` | `0.04942 m/s` | `0.02968 m/s` | `0.06337 m/s` |
| 稳态行走序列 | `0.00866 m/s` | `0.02495 m/s` | `0.00533 m/s` | `0.00977 m/s` |

结论：DWAQ 在扰动/冻结轨迹上降低了根速度估计误差，在稳态行走上不如
最低脚基线；部署时会用 DWAQ 输出替换 `base_lin_vel_b`，并把速度差值同步
修正到左右脚速度观测。Runner 默认自动加载 `media/policies/dwaq_velocity_estimator.onnx`，
传 `--no-velocity-estimator` 可退回最低脚运动学基线。

## 3. 评估结果

评估条件：128 回合、64 并行环境、64 维固定随机种子 `20261225`、
每个检查点独立重置环境、确定性策略输出。

| 模型 | 模式 | 回合长度 | 摔倒率 | 保持成功 | 最终姿态 RMSE | 最终速度 |
|---|---|---:|---:|---:|---:|---:|
| 旧的 `model_50`（未按估计器误差训练） | hardware 1.0 | 142.69 | 14.062% | 82.812% | 0.0925 rad | 0.2776 m/s |
| 估计器对齐 `model_30` | hardware 1.0 | 147.52 | 7.031% | 72.656% | 0.1347 rad | 0.1455 m/s |
| 最终候选 `model_40` | clean | 150.00 | 0.000% | 100.000% | 0.1024 rad | 0.0044 m/s |
| 最终候选 `model_40` | hardware 1.0 | 144.63 | 12.500% | 85.938% | 0.1153 rad | 0.2315 m/s |
| 过训练对照 `model_119` | hardware 1.0 | 148.49 | 7.031% | 0.000% | 0.3462 rad | 0.1629 m/s |

结论：

- 旧的 98.4% 结果是在“真实根速度 + 小高斯噪声”下得到的，加入真机最低脚
  估计误差后明显偏乐观，不能作为上机依据。
- `model_40` 在保持成功率和摔倒率之间最好：干净 100% 成功，硬件估计器档
  85.94% 成功、12.5% 摔倒。
- 继续训练到 119 轮会为了不摔倒而牺牲冻结姿态，姿态误差升至约 0.35 rad，
  不可部署。
- 当前网络结构仍无法在最低脚估计严重失真时同时保持姿态与稳定；真机若不
  吊装/保护，仍存在不能接受的摔倒风险。

最终权重：

- `models/q1_freeze_hold_hardware.pt`（`model_40` 的稳定副本）
- `dist/q1_freeze_controller.onnx`（由该权重导出的部署组合 ONNX）
- `models/dwaq_velocity_estimator.pt`
- `dist/dwaq_velocity_estimator.onnx`

## 4. 部署 ONNX 闭环验证

`scripts/verify_deployment_rollout.py` 使用：

- `DeploymentFreezeController`：NumPy + ONNX Runtime
- `RealObservationEstimator`：从模拟关节/IMU 状态重建真机同形观测
- Q1 MuJoCo 物理环境

使用 16 并行环境、部署侧 `DeploymentFreezeController` 和真机观测估计器：

| 权重 | 模式 | 回合数 | 摔倒率 | 保持成功 | 姿态 RMSE | 最终速度 |
|---|---|---:|---:|---:|---:|---:|
| `model_50` | hardware 1.0 | 64 | 12.500% | 87.500% | 0.0864 rad | 0.2272 m/s |
| `model_30` | hardware 1.0 | 64 | 6.250% | 78.125% | 0.1371 rad | 0.0960 m/s |
| **最终 `model_40` + DWAQ（默认）** | clean | 32 | 0.000% | 100.000% | 0.1011 rad | 0.0043 m/s |
| **最终 `model_40`（最低脚基线）** | hardware 1.0 | 64 | **10.938%** | **89.062%** | **0.1093 rad** | **0.1930 m/s** |
| **最终 `model_40` + DWAQ** | hardware 1.0 | 64 | **7.812%** | **92.188%** | **0.1073 rad** | **0.1222 m/s** |

部署闭环与训练环境在估计器误差档下数量级一致，说明观测重建链路已对齐；
clean 闭环启用 DWAQ 后仍为 100% 保持成功；在加入关节限位与目标连续性保护
后的最新 `hardware 1.0` 复测中，DWAQ 将摔倒率从最低脚基线的 10.94% 降到
7.81%，保持成功率从 89.06% 提升到 92.19%。剩余 7.81% 风险仍主要来自
40 ms 动作延迟、初始扰动和策略本身；当前状态只适合吊装/保护测试，
不能直接在无保护地面运行。

结果文件：

- [deployment_rollout_clean.json](deployment_rollout_clean.json)
- [deployment_rollout_hardware.json](deployment_rollout_hardware.json)
- [deployment_rollout_hardware_dwaq.json](deployment_rollout_hardware_dwaq.json)
- [dwaq_velocity_validation.json](dwaq_velocity_validation.json)

### 4.1 停止到站立与安全退场动态验证

`scripts/verify_safe_exit_mujoco.py` 用真实部署引擎（组合 ONNX + DWAQ +
官方站立/躺下策略）驱动 Q1 MuJoCo 模型：策略 50 Hz，物理与 PD 控制 1 kHz。

停止流程验证了：

- 行走阶段先用零速度命令继续运行官方 walk 策略，等待 CPG 完成当前步；
- CPG `standing` 后继续零命令主动平衡 0.6 秒；
- 以进入瞬间的实测关节角为起点，立即切换官方 `STAND_KP/STAND_KD`，
  2.5 秒 smoothstep 过渡到 `BIPED_STAND_DEFAULT`；
- 到达后保持 `stand_hold` 2 秒。

结果：9/9 成功（8 个不同行走相位 + 冻结保持中停止），停止到
`stand_hold` 耗时 3.10–4.32 秒，全程最小直立余弦 ≥ 0.982，最终
`stand_hold` 直立余弦 ≈ 0.9999、骨盆高度 ≈ 0.420 m、姿态 RMSE ≈ 0.007 rad；
全过程最大目标变化 `≤ 0.200 rad/frame`。停步阶段增加了 4 秒姿态门限保护：
若 roll/pitch 零偏导致严格 `stop_ok` 长期不满足，会在下一个 CPG 过零点强制
停步后继续 settle 和站立过渡。

安全退场验证了：

- 站立 → 官方 `LIE_FACE_UP`（50 Hz、320 帧 / 6.38 秒）→ 2 秒阻尼；
- 行走中 / 冻结保持中触发时，先完成停步和站立，再执行躺下；
- 躺下过程中不因正常横躺姿态触发 upright 故障，但传感器断流会立即阻尼。

结果：3/3 成功（站立中、行走中、冻结保持中），最终骨盆高度约 0.044 m，
投影重力约 `[-0.988, -0.065, -0.143]`（与官方参考终帧
`[-0.983, -0.135, -0.121]` 一致），线速度/角速度接近 0，`shutdown_complete`
为真。数据文件：[mujoco_safe_exit_validation.json](mujoco_safe_exit_validation.json)。

## 5. 真机仍未完成的项目

当前开发机没有 ROS 2、PrimeConsole、Q1 机器人连接和桌面显示环境，
Q1 默认地址 `10.1.1.100` 访问超时。因此以下项目必须在机器人现场验收：

1. `/aima/hal/joint/state`、`/aima/hal/imu/state` 的实际频率、零位和轴向；
2. 500 Hz Python 命令线程在 Q1 板载 CPU 上的漏拍率；
3. 组合 ONNX 在 Q1 板载 CPU 上的单次推理耗时；
4. `PlayEmotion` / `PlayAudioFile` 服务接受度、优先级替换和屏幕实际循环；
5. 吊装状态下的冻结、恢复、急停、正常停止后的停步 / 2.5 秒站立过渡、
   `stand_hold`，以及 SIGTERM / `safe_exit` 触发的 `LIE_FACE_UP → damping`
   退场。

若后续要把 7.8% 摔倒率进一步降到可放行水平，建议针对 40 ms 动作延迟做
专项课程训练（延迟抖动、延迟 1–3 帧随机化）；同时检查站立过渡和
`LIE_FACE_UP` 在真实 Q1 上的地面接触、增益和关节零位表现。

机器人上可运行：

```bash
python3 /home/user/q1_mutouren/media/robot/q1_face_audio_smoke.py \
  --package-root /home/user/q1_mutouren
```

确认服务就绪后，用 `--execute` 在有人观察/拍摄时验证脸部循环和音视频切换。
