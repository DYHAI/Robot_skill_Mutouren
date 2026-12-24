# Robot_skill_Mutouren

**Q1 人形机器人「一二三木头人」技能包**

`Q1 22-DoF` · `mjlab` · `MuJoCo Warp` · `RSL-RL PPO` · `ONNX Runtime`

这个仓库把 Q1 的「一二三木头人」能力整理成了一个独立技能包：

- 两台 Q1 在圆形平台上并排向前走
- 听到随机时刻的「1、2、3、木头人」后立即刹停
- 冻结瞬间记录 22 个关节角，并作为保持目标
- 冻结后维持身体形状、直立和零速度
- 第二轮从定住姿态平滑恢复，连续地继续向前走
- 再次听到「木头人」时再次冻结

![两轮木头人连续恢复演示](docs/images/two_rounds_demo.gif)

**▶ 播放完整 15 秒 MP4：** [q1_two_rounds_resume.mp4](media/videos/two_rounds/q1_two_rounds_resume.mp4)

---

## 效果概览

| 指标 | 结果 |
|---|---|
| 单次冻结保持（确定性评估） | 128 / 128 成功，0 摔倒 |
| 关节姿态误差 | 0.0427 rad 均值，P95 0.0511 rad |
| 保持后的最终速度 | 0.0049 m/s 均值 |
| 两轮演示第一轮冻结误差 | 0.0397 / 0.0387 rad |
| 平滑恢复过渡时间 | 1.2 秒 |
| 恢复过程最大单帧目标变化 | 0.085 rad |
| 两台均恢复到 0.2 m/s | 1.38 秒 |
| 两轮演示最终冻结误差 | 0.0420 / 0.0417 rad |
| 两轮演示最终速度 | 0.0008 / 0.0008 m/s |
| 最低直立度 | 0.999，未摔倒 |

![两轮关键帧](docs/images/two_rounds_preview.jpg)

![平滑恢复连续帧](docs/images/resume_transition_preview.jpg)

---

## 视频演示

所有冻结演示视频均只保留中文报数语音，**不包含背景音乐**。

### 1. 两轮冻结与连续恢复

- [q1_two_rounds_resume.mp4](media/videos/two_rounds/q1_two_rounds_resume.mp4)
- [时间与指标 manifest](media/videos/two_rounds/manifest.json)

第一轮在 4.77 秒冻结并保持 2 秒；第二轮从 6.77 秒重新报「1」开始，利用 1.2 秒
`smoothstep` 过渡把冻结控制器目标连续混合回行走控制器目标，在 11.34 秒第二次
「木头人」时再次冻结。

### 2. 五组不同停顿的随机测试

停顿规则：`1` 后随机 0.5–2 秒，`2` 后随机 0.5–2 秒，`3` 后随机 0.5–4 秒。

![五组随机冻结对比](docs/images/freeze_five_comparison.jpg)

| 方案 | 1 后停顿 | 2 后停顿 | 3 后停顿 | 木头人时刻 | 视频 |
|---|---:|---:|---:|---:|---|
| 1 | 1.61 s | 2.00 s | 3.41 s | 8.70 s | [MP4](media/videos/freeze_five/round_1_freeze_8.70s_gaps_1.61_2.00_3.41.mp4) |
| 2 | 1.40 s | 0.65 s | 3.78 s | 7.50 s | [MP4](media/videos/freeze_five/round_2_freeze_7.50s_gaps_1.40_0.65_3.78.mp4) |
| 3 | 1.73 s | 0.90 s | 0.80 s | 5.10 s | [MP4](media/videos/freeze_five/round_3_freeze_5.10s_gaps_1.73_0.90_0.80.mp4) |
| 4 | 1.48 s | 1.18 s | 0.89 s | 5.22 s | [MP4](media/videos/freeze_five/round_4_freeze_5.22s_gaps_1.48_1.18_0.89.mp4) |
| 5 | 0.90 s | 0.57 s | 3.28 s | 6.42 s | [MP4](media/videos/freeze_five/round_5_freeze_6.42s_gaps_0.90_0.57_3.28.mp4) |

完整时间记录：[freeze_five/manifest.json](media/videos/freeze_five/manifest.json)

### 3. 三组随机冻结时间对比

![三组随机冻结对比](docs/images/freeze_three_comparison.jpg)

- [方案 1：3.56 s](media/videos/freeze_triplets/round_1_early_freeze_3.56s.mp4)
- [方案 2：4.04 s](media/videos/freeze_triplets/round_2_mid_freeze_4.04s.mp4)
- [方案 3：4.54 s](media/videos/freeze_triplets/round_3_late_freeze_4.54s.mp4)

### 4. 基础演示

- [单机器人随机冻结演示](media/videos/q1_freeze_hold_demo.mp4)
- [双机器人圆形平台向前走](media/videos/two_q1_circle_walk.mp4)
- [官方 Q1 行走策略前进演示](media/videos/q1_official_walk_forward.mp4)

---

## 控制方案

控制链路分成三条可组合的分支：

```text
官方 Q1 Walk 观测 ──► OfficialWalkTorchModel ──► walk_target ────────┐
                                                                     │
冻结观测(135) ─────► PPO freeze residual MLP ──► freeze_target ──────┼─► joint_target(22)
                                                                     │
恢复阶段：joint_target = (1 - α) · freeze_target + α · walk_target ───┘
          α = smoothstep(0 → 1)，默认 1.2 s
```

### 输入通道

`freeze_cmd` 是显式的二值模式通道：

- `0`：官方向前行走
- `1`：冻结并保持冻结瞬间的身体形状

冻结策略的 135 维观测中：

- 索引 `121` 是 `freeze_cmd`
- 索引 `55:77` 是冻结瞬间记录的 22 个目标关节角
- 其余输入包含姿态、角速度、关节位置/速度、脚部状态、冻结年龄等

### 组合 ONNX 接口

文件：[q1_freeze_controller.onnx](src/assets/policies/q1_official_walk/q1_freeze_controller.onnx)

| 输入 | 形状 | 说明 |
|---|---|---|
| `walk_current` | `[1, 71]` | 当前官方 Walk 观测 |
| `walk_history` | `[1, 355]` | 5 帧历史，旧帧在前 |
| `freeze_obs` | `[1, 135]` | 冻结策略观测 |
| `freeze_cmd` | `[1, 1]` | `0=行走，1=冻结` |

| 输出 | 形状 | 说明 |
|---|---|---|
| `joint_target` | `[1, 22]` | 绝对关节位置目标 |
| `raw_action` | `[1, 22]` | 相对 HOME 姿态、scale=0.5 的 mjlab 动作 |

### 平滑恢复

恢复阶段不是直接切换权重，而是：

1. 冻结控制器继续保持原来的身体形状
2. 官方行走控制器继续从冻结前的步态历史和 CPG 生成下一步目标
3. 用 `smoothstep` 在 1.2 秒内连续混合两者的关节目标
4. 每一步都用真实状态更新行走控制器的历史和 CPG

这样恢复第一帧的目标变化接近 0，整个恢复过程最大单帧目标变化约 0.085 rad。

---

## 训练与评估

### 训练设置

- 算法：PPO，非对称 actor / critic
- 并行环境：1024
- 训练轮数：320（每 50 轮保存，保留 0–300 轮检查点；仓库打包选中 `model_200`）
- 随机冻结帧：从真实官方行走轨迹采样 425 个步态帧
- 策略观测：135 维；critic 观测：140 维
- 动作：22 维冻结残差
- 动作尺度：0.5
- 残差范围：±3.0
- 冻结回合长度：150 步（3 秒）

奖励同时约束：

- 22 个关节角接近冻结瞬间的目标
- 基座平移速度、旋转速度接近 0
- 保持直立和冻结时高度
- 脚部停止、关节速度、动作变化率和残差幅度
- 摔倒惩罚

![PPO 训练曲线](docs/images/training_curves.png)

### 确定性评估

详细 JSON：[data/evaluation_metrics.json](data/evaluation_metrics.json)

| 检查点 | 成功保持 | 摔倒 | 最终姿态误差均值 | 最终速度均值 |
|---|---:|---:|---:|---:|
| `model_150` | 100% | 0% | 0.0389 rad | 0.0085 m/s |
| `model_200`（打包选中） | 100% | 0% | 0.0427 rad | 0.0049 m/s |
| `model_300` | 100% | 0% | 0.0457 rad | 0.0034 m/s |

每个检查点评估 128 个随机行走帧。`model_200` 在身体姿态和完全刹停之间取得平衡，
因此作为最终权重随仓库发布。

---

## 快速开始

### 环境要求

- Ubuntu 22.04
- Python 3.11
- NVIDIA GPU + CUDA
- MuJoCo EGL 离屏渲染可用

### 安装

先安装 QyroTech 的 `mjlab` 分支，再安装本仓库：

```bash
git clone https://github.com/DYHAI/Robot_skill_Mutouren.git
cd Robot_skill_Mutouren

git clone https://github.com/QyroTech/mjlab.git ../mjlab
pip install -e ../mjlab

pip install -r requirements.txt
pip install -e .

export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
```

### 评估冻结策略

```bash
python scripts/evaluate_q1_freeze_hold.py \
  --checkpoints src/assets/policies/q1_official_walk/q1_freeze_hold.pt \
  --num-envs 64 \
  --episodes 128
```

### 渲染视频

```bash
# 两轮冻结 → 平滑恢复 → 第二次冻结
python scripts/render_q1_two_rounds.py

# 五组随机停顿
python scripts/render_q1_freeze_five.py

# 三组随机冻结时间
python scripts/render_q1_freeze_triplets.py

# 单机器人冻结
python scripts/render_q1_freeze_hold.py

# 双机器人圆形平台行走
python scripts/render_two_q1_circle_walk.py
```

### 从零训练

```bash
python scripts/train_q1_freeze_hold.py \
  --num-envs 1024 \
  --max-iterations 800 \
  --steps-per-env 32 \
  --save-interval 50
```

### 重新导出组合控制器

```bash
python scripts/export_q1_freeze_controller.py \
  --checkpoint src/assets/policies/q1_official_walk/q1_freeze_hold.pt
```

---

## 目录结构

```text
Robot_skill_Mutouren/
├── README.md
├── requirements.txt
├── pyproject.toml
├── THIRD_PARTY_NOTICES.md
├── assets/
│   ├── audio/                         # 中文报数语音
│   └── fonts/                         # Noto Sans SC Bold
├── data/
│   ├── official_walk_snapshots.npz    # 425 个真实行走冻结帧
│   └── evaluation_metrics.json
├── docs/images/                       # README 截图、GIF、训练曲线
├── media/videos/
│   ├── two_rounds/                    # 两轮连续恢复主演示
│   ├── freeze_five/                   # 五组随机停顿对比
│   ├── freeze_triplets/               # 三组随机冻结时间
│   └── *.mp4                          # 基础行走/单机器人冻结演示
├── scripts/
│   ├── train_q1_freeze_hold.py
│   ├── evaluate_q1_freeze_hold.py
│   ├── export_q1_freeze_controller.py
│   ├── render_q1_two_rounds.py
│   ├── render_q1_freeze_five.py
│   ├── render_q1_freeze_triplets.py
│   ├── render_q1_freeze_hold.py
│   ├── render_two_q1_circle_walk.py
│   └── render_q1_official_walk.py
└── src/
    ├── assets/
    │   ├── policies/q1_official_walk/
    │   └── robots/q1_v3/
    └── tasks/
        ├── forward_walk/              # 官方行走 ONNX / PyTorch 封装
        ├── freeze_hold/               # 冻结训练、组合控制器、观测构建
        └── two_robot_walk/            # 圆形平台与双机器人两轮状态机
```

---

## 已知限制

- 当前为 MuJoCo / MuJoCo Warp 仿真结果，尚未在真机上做安全吊挂验证。
- 游戏计分、三颗心生命值、认输/越线判定和机器人与儿童交互尚未集成到本技能包。
- 实机部署前需要接入厂商低层运控的安全保护、急停、电流/力矩限制和 watchdog。
- 官方 `walk_run.onnx` 与 Q1 模型来自 QyroTech 公开仓库；上游部分仓库没有顶层许可证，
  对外分发或商用前请先确认授权。详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 致谢

- [QyroTech/mjlab](https://github.com/QyroTech/mjlab)
- [QyroTech/qyro_rl_mjlab](https://github.com/QyroTech/qyro_rl_mjlab)
- [QyroTech/mc_framework_q1](https://github.com/QyroTech/mc_framework_q1)
- [DoyoDia/q1-humanoid-rl](https://github.com/DoyoDia/q1-humanoid-rl)
- [Noto CJK](https://github.com/notofonts/noto-cjk)
