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
  `media/policies/dwaq_velocity_estimator.onnx`。Runner 默认加载 DWAQ
  历史速度估计器；传 `--no-velocity-estimator` 可退回最低脚运动学估计。
- 正常游戏结束、停止或传感器健康时的心跳丢失会先用 2.5 秒 smoothstep
  过渡到官方 `BIPED_STAND_DEFAULT` 站立姿态并保持；倾斜超限、传感器
  断流和进程退出才进入阻尼保护。
- `install_robot_runtime.sh` 可将 RPK 解压到 `/home/user/q1_mutouren`
  并生成 systemd 单元；不会自动启动运动 Runner。
- `media/robot/q1_face_audio_smoke.py` 提供真机脸部循环与音频服务自检。

实际运行前必须吊起机器人、准备遥控器急停并完成 Q1 低层运控安全验证。
当前 ONNX 候选在 clean 闭环 100% 成功；加入 40 ms 延迟、估计器误差和初始
扰动后 DWAQ 与最低脚基线的摔倒率均约为 7.8%，不可在无保护条件下落地运行。
