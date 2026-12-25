# Robot Skill Mutouren

启元 Q1 自计时“一二三木头人”技能。

- RPK 负责启动/停止游戏会话、显示任务状态并接受任务调度。
- 随机停顿、“木头人”音频和 `freeze_cmd=1` 在同一个 50 Hz 运控 Runner
  控制帧内原子触发。
- 每个报数事件同时派发同名音频和 800×480 MP4 脸部视频。
  “1 / 2 / 3”视频分别为 2.48 / 2.48 / 4.48 秒，
  下一个报数会替换上一画面；“木头人”以 `loop_count=0` 持续整个冻结阶段，
  并在恢复运动、停止或故障时切回 `idle.png`。
- RPK 标准运行时不能加载 ONNX Runtime 或直接控制关节，因此必须同时部署
  `media/runner` 中的 50 Hz ONNX Runner。Runner 与音频/脸部 ROS 2 服务均在
  本机调用，RPK 入口通过 `127.0.0.1:58120` 启停游戏会话。
- ONNX 文件随包放在 `media/policies/q1_freeze_controller.onnx` 和
  `media/policies/dwaq_velocity_estimator.onnx`；官方 `LIE_FACE_UP` 资产放在
  `media/policies/q1_lie_v1.1_20260709.onnx` 和同名 `.npz`。Runner 默认加载
  DWAQ 历史速度估计器与躺下策略；`--no-velocity-estimator` / `--no-safe-exit`
  可分别禁用。
- 正常游戏结束、`/stop` 或传感器健康时的心跳丢失：先以零速度命令让官方
  CPG 完成当前步并原地稳定 0.6 秒，再立即切官方站立 PD，用 2.5 秒过渡到
  `BIPED_STAND_DEFAULT` 并保持 `stand_hold`。若姿态零偏使严格停步门限超过
  4 秒未满足，Runner 会在下一个 CPG 过零点强制停步，避免永久卡住。
- 上一局还在停止过渡时再次启动，RPK 会自动等待 `stand_hold`（最多约 6 秒）
  后重试 `/v1/game/start`。
- 正常关闭 Runner（SIGINT/SIGTERM/systemctl stop）或
  `POST /v1/game/safe_exit`：`停止行走 → 站稳 → 官方 LIE_FACE_UP 躺下 →
  2 秒阻尼 → 退出`。倾斜超限、传感器断流会直接进入阻尼；SIGKILL/掉电无法
  执行躺下策略，依赖 HAL watchdog 阻尼。
- `install_robot_runtime.sh` 可将 RPK 解压到 `/home/user/q1_mutouren`
  并生成 systemd 单元；不会自动启动运动 Runner。
- `media/robot/q1_face_audio_smoke.py` 提供真机脸部循环与音频服务自检。

实际运行前必须吊起机器人、准备遥控器急停并完成 Q1 低层运控安全验证。
当前 ONNX 候选在 clean 闭环 100% 成功；加入 40 ms 延迟、估计器误差和初始
扰动后，最新复测中 DWAQ 将摔倒率从最低脚基线的 10.94% 降到 7.81%，
仍不可在无保护条件下落地运行。
