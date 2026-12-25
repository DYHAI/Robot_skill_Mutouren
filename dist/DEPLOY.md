# Robot_skill_Mutouren 真机部署说明

## 交付文件

- `Robot_skill_Mutouren.rpk`：PrimeConsole/PrimeHub Skill 包
- `q1_freeze_controller.onnx`：50 Hz 行走/冻结组合控制策略
- `dwaq_velocity_estimator.onnx`：DWAQ/DreamWaQ 风格历史速度估计器
- `q1_freeze_controller_contract.json`：ONNX 输入输出、观测布局和安全限制
- `Robot_skill_Mutouren_manifest.json`：文件清单、SHA256 和 ONNX 契约
- `q1_freeze_controller.onnx.sha256`
- `dwaq_velocity_estimator.onnx.sha256`
- `Robot_skill_Mutouren.rpk.sha256`

## RPK 内容

```text
cfg/pkg.yaml
src/main.py
src/__init__.py
src/tasks/__init__.py
src/tasks/freeze_hold/__init__.py
src/tasks/freeze_hold/deployment_runtime.py
src/tasks/freeze_hold/dwaq_runtime.py
src/tasks/freeze_hold/face_dispatch.py
src/tasks/freeze_hold/self_timed_game.py
config/game.json
config/onnx_contract.json
media/audio/count_1.wav
media/audio/count_2.wav
media/audio/count_3.wav
media/audio/mudren.wav
media/faces/count_1.mp4
media/faces/count_2.mp4
media/faces/count_3.mp4
media/faces/mudren.mp4
media/faces/idle.png
media/policies/q1_freeze_controller.onnx
media/policies/dwaq_velocity_estimator.onnx
media/runner/q1_freeze_runner.py
media/runner/deployment_runtime.py
media/runner/dwaq_runtime.py
media/runner/face_dispatch.py
media/runner/self_timed_game.py
media/runner/face_audio_bridge.py
media/runner/q1-mutouren-runner.service
media/robot/face_audio_bridge.py
media/robot/q1_face_audio_smoke.py
media/robot/q1-mutouren-face-audio.service
deploy/__init__.py
deploy/robot/__init__.py
deploy/robot/face_audio_bridge.py
q1_ros_env.sh
install_robot_runtime.sh
readme.md
```

## 真机安装

将 RPK 上传到机器人后，在 Q1 本机执行：

```bash
bash install_robot_runtime.sh /path/to/Robot_skill_Mutouren.rpk
```

默认解压到 `/home/user/q1_mutouren`。脚本会检查包结构、生成/安装
systemd 单元并执行 `daemon-reload`，但不会自动启动运动 Runner。

运行前确认机器人 Python 环境已有 `numpy` 和 `onnxruntime`。可用以下命令
检查：

```bash
python3 -c 'import numpy, onnxruntime; print(numpy.__version__, onnxruntime.__version__)'
```

若机器人使用非默认 ROS 域或 FastDDS 配置，可在
`/etc/default/q1-mutouren` 中设置 `ROS_DOMAIN_ID` 和
`FASTRTPS_DEFAULT_PROFILES_FILE`。`q1_ros_env.sh` 会尝试读取机器人当前
MC/agent 进程的 ROS 域；读取不到时默认 `ROS_DOMAIN_ID=0`。

## 运行时结构

标准 RPK 运行时不能加载 ONNX Runtime 或直接发布 50 Hz 全身关节闭环，
因此机器上必须运行配套的 50 Hz / 500 Hz Runner。

```text
PrimeConsole / RPK src/main.py
        │  HTTP 127.0.0.1:58120
        ▼
q1_freeze_runner.py
  ├─ 50 Hz: 自计时游戏 + ONNX 控制
  ├─ 500 Hz: /aima/hal/joint/command
  ├─ 订阅: /aima/hal/joint/state, /aima/hal/imu/state
  └─ ROS 2: PlayEmotion / PlayAudioFile
        │
        └─ 可选 HTTP 58122 桥接用于 PrimeConsole/人工测试
```

Runner 在同一个 50 Hz 控制帧中完成：

1. `SelfTimedWoodenMan.tick()` 生成下一个报数/木头人事件。
2. 派发同名 800×480 MP4 和 24 kHz/16-bit/单声道 WAV。
3. 遇到“木头人”时同一控制帧置 `freeze_cmd=1`，锁存 22 关节姿态。
4. 保持 2 秒后以 1.2 秒 smoothstep 混合冻结目标与 ONNX 行走目标。
5. 默认用 DWAQ 历史速度估计器为冻结观测提供 `base_lin_vel_b`，并同步
   修正脚部速度观测。
6. 500 Hz 线程发布全量 22 关节位置、实时 PD 增益和阻尼指令。

部署控制器只依赖 NumPy + ONNX Runtime。恢复阶段使用的是组合 ONNX 中的
官方行走分支，不导入 MuJoCo、Torch 或任何仿真控制器。

## 真机观测重建

Runner 从硬件还原与训练一致的输入：

- `walk_current(1,71)` 和 `walk_history(1,355)`
- `freeze_obs(1,135)` 和 `freeze_cmd(1,1)`

关键对齐项：

- 关节按名称匹配，按 Q1 22-DOF 契约排序
- IMU 四元数/角速度使用 pelvis body frame
- 根节点高度由最低支撑踝重建，`ankle_sole_height` 默认 0.041 m
- 根节点水平速度默认由 DWAQ/DreamWaQ 风格 CENet 历史估计器输出：
  `history(1,10,59) -> velocity(1,3)`；输入包含重力投影、机体角速度、
  22 关节位置/速度、脚部相对位置和最低脚速度先验
- 无 DWAQ 或显式传 `--no-velocity-estimator` 时，退回最低支撑脚刚体
  运动学反推，避免摆动脚污染
- 行走 CPG 与官方 `walk_runtime` 的起步、跌倒触发和中途停步逻辑一致
- 行走历史在下一硬件状态到达时更新，与仿真 `step → update_after_step`
  顺序一致

与官方行走快照库对齐后，观测估计误差验证结果见
[`../docs/sim2real_validation.md`](../docs/sim2real_validation.md)。

当前最终候选（`models/q1_freeze_hold_hardware.pt` / 本包 ONNX）验证摘要：

- 425 个官方行走快照：135 维观测重建总体 RMSE `0.00138`
- 部署控制器 + DWAQ，干净闭环：32 回合，100.0% 成功，0% 摔倒，
  姿态 RMSE `0.101 rad`，最终速度 `0.0043 m/s`
- 部署控制器 + 最低脚基线，hardware 1.0（40 ms 延迟、初始扰动、估计误差）：
  64 回合，92.19% 保持成功，7.81% 摔倒，姿态 RMSE `0.111 rad`
- 部署控制器 + DWAQ，hardware 1.0：64 回合，90.63% 保持成功，7.81% 摔倒，
  姿态 RMSE `0.108 rad`
- DWAQ 在扰动冻结轨迹上把速度 RMSE 从 `0.0297 m/s` 降到 `0.0193 m/s`，
  但当前闭环摔倒率与真值速度 oracle 同为 7.81%；剩余风险主要来自 40 ms
  动作延迟、初始扰动和策略鲁棒性，而不是速度估计误差
- 该 7.81% 扰动摔倒率仍不足以支持无保护落地运行，必须吊装验收。

## 脸部与音频

`PlayEmotion` 语义：

- `count_1/2/3.mp4`：`loop_count=1`，下一报数/木头人覆盖
- `mudren.mp4`：`loop_count=0`，无限循环直到新请求
- `idle.png`：`type="image"`，持续显示，用于恢复/停止/故障时清除木头人画面

`PlayAudioFile` 语义：

- `priority` 合法区间 `[1,10]`，默认 6
- `media_role="Communication"` 提供系统级优先级
- 音频文件为 24 kHz、16-bit、单声道 WAV
- 包名使用 `robot_skill_mutouren`

读文件/服务健康检查：

```bash
python3 /home/user/q1_mutouren/media/robot/q1_face_audio_smoke.py \
  --package-root /home/user/q1_mutouren
```

在有人观察/拍摄脸部时执行显示与音频自检：

```bash
python3 /home/user/q1_mutouren/media/robot/q1_face_audio_smoke.py \
  --package-root /home/user/q1_mutouren --execute
```

自动接口验证只能确认 ROS 服务接受请求；真实屏幕是否按预期循环和切换仍
需要在 Q1 上目视确认。

## 安全保护

- 关节与 IMU 数据分别检查超时（默认 0.15 s）
- 正常游戏结束、`/stop` 以及传感器/姿态健康时 RPK 心跳丢失 1.5 s：
  从当前目标以 2.5 秒 smoothstep 过渡到官方 Q1 `BIPED_STAND_DEFAULT`
  姿态和站立 PD 增益，随后保持 `stand_hold`，不再直接卸力软倒
- 姿态直立度低于 0.45 触发故障阻尼
- 倾斜超限、关节/IMU 断流以及进程退出仍立即进入阻尼保护
- 单帧关节目标变化限制 0.2 rad
- 500 Hz 发布使用过渡过程中的实时 `kp/kd`，而非固定行走增益
- 退出前连续发布 25 帧 `stiffness=0, damping=5`
- 停止或故障会清空排队中的脸部/音频指令并显示 `idle.png`
- `/v1/game/health` 和 `/v1/game/heartbeat` 返回传感器年龄、心跳年龄和故障原因

## 上机前置条件

本 Runner 直接发布 `/aima/hal/joint/command`，与官方
`examples/python/joint_control.py` 属于同一层接口。根据官方 SDK 要求：

1. 机器人进入开发者模式/低层关节控制状态。
2. 启动 Runner 前关闭机器人本体运控模块，避免两个控制器同时发布同一
   关节命令。
3. 第一次上机必须吊起机器人，并安排专人手持遥控器急停。
4. 先只启动 Runner（不下发 `start`）确认传感器健康与阻尼输出。
5. 吊装状态下启动一局 1 回合测试，检查冻结、恢复、音视频同步，以及正常
   停止后的 2.5 秒站立过渡与 `stand_hold`。
6. 放行落地前必须完成 sim2real 与真实低层运控验收。

当前开发机无法连接 Q1（`10.1.1.100` 超时）且没有 ROS 2 / PrimeConsole /
机器人显示屏，因此真实 ROS 通信、500 Hz 实机发布、脸部循环像素效果和
上机安全验收仍属于机器人现场必做项。
