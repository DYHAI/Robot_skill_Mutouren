"""Two white Q1 humanoids walking forward on a raised circular platform."""

from __future__ import annotations

import math
from dataclasses import replace

import mujoco
import torch
from tensordict import TensorDict

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.utils.lab_api.math import quat_apply
from mjlab.viewer import ViewerConfig
from rsl_rl.env import VecEnv
from src.tasks.freeze_hold.env import get_walk_gain_robot_cfg
from src.tasks.forward_walk.official_walk import (
  DEFAULT_Q1_XML,
  JOINT_NAMES,
  WALK_DEFAULT_DOF_POS,
  solve_walk_stand_height,
)
from src.tasks.forward_walk.official_walk_torch import (
  TorchOfficialWalkController,
)


PLATFORM_RADIUS = 2.15
PLATFORM_TOP = 0.030
PLATFORM_THICKNESS = 0.060
ROBOT_START_X = -1.05
ROBOT_START_Y = 0.44
WALK_STAND_ROOT_Z = solve_walk_stand_height(
  mujoco.MjModel.from_xml_path(str(DEFAULT_Q1_XML))
)
ROBOT_START_Z = PLATFORM_TOP + WALK_STAND_ROOT_Z
MAX_EPISODE_STEPS = 1000
ACTION_SCALE = 0.5

WALK_POSE = {
  name: float(value)
  for name, value in zip(JOINT_NAMES, WALK_DEFAULT_DOF_POS)
}


def _add_circle_platform(spec: mujoco.MjSpec) -> None:
  """Raised, friction-bearing round stage with a flat decorative rim."""
  world = spec.worldbody
  world.add_geom(
    name="circle_platform",
    type=mujoco.mjtGeom.mjGEOM_CYLINDER,
    size=[PLATFORM_RADIUS, PLATFORM_THICKNESS / 2.0, 0.0],
    pos=[0.0, 0.0, PLATFORM_TOP - PLATFORM_THICKNESS / 2.0],
    rgba=[0.055, 0.080, 0.125, 1.0],
    contype=1,
    conaffinity=1,
    priority=1,
    friction=[0.8, 0.005, 0.0001],
  )

  segments = 72
  half_length = math.pi * PLATFORM_RADIUS / segments
  for index in range(segments):
    angle = 2.0 * math.pi * index / segments
    tangent = angle + math.pi / 2.0
    quat = [
      math.cos(tangent / 2.0),
      0.0,
      0.0,
      math.sin(tangent / 2.0),
    ]
    world.add_geom(
      name=f"platform_rim_{index:02d}",
      type=mujoco.mjtGeom.mjGEOM_BOX,
      size=[half_length, 0.012, 0.0015],
      pos=[
        PLATFORM_RADIUS * math.cos(angle),
        PLATFORM_RADIUS * math.sin(angle),
        PLATFORM_TOP + 0.002,
      ],
      quat=quat,
      rgba=[0.35, 0.49, 0.68, 0.95],
      contype=0,
      conaffinity=0,
      group=1,
    )

  # Dark studio sky instead of the robot asset's default environment.
  spec.add_texture(
    name="studio_sky",
    type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
    builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
    rgb1=[0.055, 0.075, 0.115],
    rgb2=[0.008, 0.012, 0.020],
    width=100,
    height=200,
  )


def _get_white_q1_cfg(
  *,
  x: float,
  y: float,
  yaw: float,
):
  base_cfg = get_walk_gain_robot_cfg()
  base_spec_fn = base_cfg.spec_fn
  yaw_quat = (
    math.cos(yaw / 2.0),
    0.0,
    0.0,
    math.sin(yaw / 2.0),
  )
  init_state = replace(
    base_cfg.init_state,
    pos=(x, y, ROBOT_START_Z),
    rot=yaw_quat,
    joint_pos=dict(WALK_POSE),
  )

  def spec_fn() -> mujoco.MjSpec:
    spec = base_spec_fn()
    pelvis = spec.body("pelvis")
    pelvis.pos = [x, y, ROBOT_START_Z]
    pelvis.quat = list(yaw_quat)
    for geom in spec.geoms:
      is_visual_mesh = geom.group == 1
      is_wrist_box = geom.type == mujoco.mjtGeom.mjGEOM_BOX
      if is_visual_mesh or is_wrist_box:
        geom.rgba = [0.96, 0.96, 0.96, 1.0]
      else:
        geom.rgba = [0.96, 0.96, 0.96, 0.0]
    return spec

  return replace(
    base_cfg,
    init_state=init_state,
    spec_fn=spec_fn,
  )


def _dummy_observation(env: ManagerBasedRlEnv) -> torch.Tensor:
  return env.scene["robot_a"].data.root_link_pos_w[:, 2:3]


def make_two_robot_walk_env_cfg(
  num_envs: int = 1,
  *,
  width: int = 1280,
  height: int = 720,
) -> ManagerBasedRlEnvCfg:
  if num_envs != 1:
    raise ValueError("Two-robot circle walk preview currently uses num_envs=1")
  scene = SceneCfg(
    num_envs=num_envs,
    env_spacing=8.0,
    terrain=TerrainEntityCfg(
      terrain_type="plane",
      textures=(),
      materials=(),
    ),
    entities={
      "robot_a": _get_white_q1_cfg(
        x=ROBOT_START_X,
        y=-ROBOT_START_Y,
        yaw=0.015,
      ),
      "robot_b": _get_white_q1_cfg(
        x=ROBOT_START_X,
        y=ROBOT_START_Y,
        yaw=-0.015,
      ),
    },
    spec_fn=_add_circle_platform,
  )
  return ManagerBasedRlEnvCfg(
    decimation=20,
    episode_length_s=MAX_EPISODE_STEPS / 50.0,
    auto_reset=False,
    scene=scene,
    observations={
      "state": ObservationGroupCfg(
        terms={
          "dummy": ObservationTermCfg(func=_dummy_observation),
        },
        concatenate_terms=True,
        enable_corruption=False,
      )
    },
    actions={
      "joint_pos_a": JointPositionActionCfg(
        entity_name="robot_a",
        actuator_names=(".*",),
        scale=ACTION_SCALE,
        use_default_offset=True,
      ),
      "joint_pos_b": JointPositionActionCfg(
        entity_name="robot_b",
        actuator_names=(".*",),
        scale=ACTION_SCALE,
        use_default_offset=True,
      ),
    },
    commands={},
    events={},
    rewards={},
    terminations={},
    sim=SimulationCfg(
      nconmax=128,
      njmax=400,
      mujoco=MujocoCfg(
        timestep=0.001,
        iterations=20,
        ls_iterations=30,
        ccd_iterations=100,
      ),
    ),
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.WORLD,
      lookat=(0.0, 0.0, 0.27),
      distance=4.2,
      fovy=44.0,
      elevation=-20.0,
      azimuth=180.0,
      width=width,
      height=height,
      max_extra_envs=0,
    ),
  )


class Q1TwoRobotCircleWalkVecEnv(VecEnv):
  """Drive two Q1 robots with the public ``walk_run.onnx`` policy."""

  def __init__(self, raw_env: ManagerBasedRlEnv) -> None:
    if raw_env.num_envs != 1:
      raise ValueError("Q1TwoRobotCircleWalkVecEnv requires num_envs=1")
    self.env = raw_env
    self.num_envs = 1
    self.num_actions = 44
    self.device = torch.device(raw_env.device)
    self.max_episode_length = MAX_EPISODE_STEPS
    self.robot_a = raw_env.scene["robot_a"]
    self.robot_b = raw_env.scene["robot_b"]
    self.episode_steps = 0
    self._obs = TensorDict(
      {"policy": torch.zeros(1, 1, device=self.device)},
      batch_size=[1],
      device=self.device,
    )

    command = torch.tensor(
      [
        [0.30, 0.0, 0.0],
        [0.29, 0.0, 0.0],
      ],
      dtype=torch.float32,
      device=self.device,
    )
    self.controller = TorchOfficialWalkController(
      num_streams=2,
      command=command,
      device=self.device,
    )
    self.reset()

  @property
  def unwrapped(self) -> ManagerBasedRlEnv:
    return self.env.unwrapped

  @property
  def cfg(self) -> ManagerBasedRlEnvCfg:
    return self.unwrapped.cfg

  @property
  def render_mode(self):
    return self.env.render_mode

  def render(self):
    return self.env.render()

  def close(self) -> None:
    self.env.close()

  def seed(self, seed: int = -1) -> int:
    self.unwrapped.seed(seed)
    return seed

  def _gather_walk_state(
    self,
  ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    quat = torch.cat(
      [
        self.robot_a.data.root_link_quat_w[0:1],
        self.robot_b.data.root_link_quat_w[0:1],
      ],
      dim=0,
    )
    ang_vel = torch.cat(
      [
        self.robot_a.data.root_link_ang_vel_b[0:1],
        self.robot_b.data.root_link_ang_vel_b[0:1],
      ],
      dim=0,
    )
    joint_pos = torch.cat(
      [
        self.robot_a.data.joint_pos[0:1],
        self.robot_b.data.joint_pos[0:1],
      ],
      dim=0,
    )
    joint_vel = torch.cat(
      [
        self.robot_a.data.joint_vel[0:1],
        self.robot_b.data.joint_vel[0:1],
      ],
      dim=0,
    )
    return quat, ang_vel, joint_pos, joint_vel

  def reset(self) -> tuple[TensorDict, dict]:
    ids = torch.tensor([0], dtype=torch.long, device=self.device)
    self.unwrapped.sim.reset(ids)
    self.unwrapped.scene.reset(ids)
    self.unwrapped.action_manager.reset(ids)
    self.unwrapped.episode_length_buf[ids] = 0
    self.unwrapped._manual_reset_pending[ids] = False
    self.unwrapped.sim.forward()
    self.controller.reset(*self._gather_walk_state())
    self.episode_steps = 0
    return self._obs, {}

  def get_observations(self) -> TensorDict:
    return self._obs

  def step(
    self,
    actions: torch.Tensor | None = None,
  ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
    del actions
    _, full_actions = self.controller.infer()
    raw_actions = torch.cat(
      [full_actions[0:1], full_actions[1:2]],
      dim=-1,
    )
    self.unwrapped.step(raw_actions)
    self.episode_steps += 1
    state = self._gather_walk_state()
    self.controller.update_after_step(*state)

    origins = self.unwrapped.scene.env_origins
    pos_a = self.robot_a.data.root_link_pos_w - origins
    pos_b = self.robot_b.data.root_link_pos_w - origins
    vel_a = self.robot_a.data.root_link_lin_vel_w[0, :2]
    vel_b = self.robot_b.data.root_link_lin_vel_w[0, :2]
    upright_a = torch.clamp(
      -self.robot_a.data.projected_gravity_b[:, 2],
      0.0,
      1.0,
    )
    upright_b = torch.clamp(
      -self.robot_b.data.projected_gravity_b[:, 2],
      0.0,
      1.0,
    )
    radius_a = torch.linalg.vector_norm(pos_a[:, :2], dim=-1)
    radius_b = torch.linalg.vector_norm(pos_b[:, :2], dim=-1)

    fall_a = (pos_a[:, 2] < PLATFORM_TOP + 0.24) | (upright_a < 0.35)
    fall_b = (pos_b[:, 2] < PLATFORM_TOP + 0.24) | (upright_b < 0.35)
    out_a = radius_a > PLATFORM_RADIUS + 0.15
    out_b = radius_b > PLATFORM_RADIUS + 0.15
    timeout = self.episode_steps >= self.max_episode_length
    done = fall_a | fall_b | out_a | out_b | timeout

    extras: dict = {
      "time_outs": timeout & ~(fall_a | fall_b | out_a | out_b),
      "log": {
        "two_walk/distance_a_m": float(pos_a[0, 0].item() - ROBOT_START_X),
        "two_walk/distance_b_m": float(pos_b[0, 0].item() - ROBOT_START_X),
        "two_walk/speed_a_mps": float(
          torch.linalg.vector_norm(vel_a).item()
        ),
        "two_walk/speed_b_mps": float(
          torch.linalg.vector_norm(vel_b).item()
        ),
        "two_walk/upright_min": float(
          torch.minimum(upright_a[0], upright_b[0]).item()
        ),
        "two_walk/radius_max": float(
          torch.maximum(radius_a[0], radius_b[0]).item()
        ),
        "two_walk/fall_rate": float(
          (fall_a | fall_b).float().mean().item()
        ),
      },
    }
    if bool(done.any().item()):
      self.reset()
    return self._obs, torch.zeros(1, device=self.device), done.long(), extras
