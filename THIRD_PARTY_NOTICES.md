# Third-Party Assets and Licenses

This repository packages a demonstration skill built on top of publicly
available Q1 robot assets and policies. Verify upstream terms before
commercial redistribution.

## Qyro Q1 v3 robot model

- Source: `QyroTech/qyro_rl_mjlab` and `QyroTech/qyro-q1-urdf`
- Files: `src/assets/robots/q1_v3/`
- Model and mesh copyright belongs to QyroTech / the original robot vendor.

## Official walking policy

- Source: <https://github.com/QyroTech/mc_framework_q1>
- Upstream path: `mc_core_q1/build-aarch64/configs_encrypted/models/walk_run.onnx`
- Packaged file: `src/assets/policies/q1_official_walk/walk_run.onnx`
- SHA-256: `34ea16aebb6ab2b94b78f10ca9d6ab1c47339a2650d92729279b5ddf1ff3f61a`
- The upstream repository does not contain a top-level license file. Confirm
  redistribution and commercial-use terms with QyroTech before publishing or
  using this model externally.

The walk observation layout and runtime CPG model are informed by the public
`DoyoDia/q1-humanoid-rl` project (`robots/q1/contract/obs_spec.json` and
`q1_rl/envs/walk.py`, MIT).

## Official `LIE_FACE_UP` policy and reference trajectory

- Source: <https://github.com/QyroTech/mc_framework_q1>
- Upstream paths:
  - `examples/configs/assets/rl_models/q1_lie_v1.1_20260709.onnx`
  - `examples/configs/assets/npz/q1_lie_v1.1_20260709.npz`
- Packaged files:
  - `src/assets/policies/q1_lie_face_up/q1_lie_v1.1_20260709.onnx`
  - `src/assets/policies/q1_lie_face_up/q1_lie_v1.1_20260709.npz`
- SHA-256:
  - ONNX: `cdabe95892aff3feb014bea7f78b9084ce4deb034fae5be88239fa32e61e9259`
  - NPZ: `99d6dba6cb56ed7761975e23c0b34d1386cb7ef4b5bf09e748c6cec815b7c363`
- The upstream repository does not contain a top-level license file. Confirm
  redistribution and commercial-use terms with QyroTech before external use.

## Trained freeze policy and combined controller

- `src/assets/policies/q1_official_walk/q1_freeze_hold.pt`
- `src/assets/policies/q1_official_walk/q1_freeze_controller.onnx`

These files were produced by training/combining the official walking policy
with the Q1 freeze-hold task in this repository.

## Font

- Noto Sans SC Bold (`assets/fonts/NotoSansSC-Bold.otf`)
- Source: <https://github.com/notofonts/noto-cjk>
- License: SIL Open Font License 1.1.

## Voice clips

- `assets/audio/count_1_trim.wav`, `count_2_trim.wav`, `count_3_trim.wav`,
  `mudren_trim.wav`
- Synthesized with `edge-tts` (`zh-CN-XiaoxiaoNeural`).
- Replace with a recorded/custom voice if required by your distribution terms.

No background music is included in the rendered videos.
