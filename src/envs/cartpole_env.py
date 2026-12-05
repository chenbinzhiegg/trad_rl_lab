from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

ASSET = Path(__file__).resolve().parents[2] / "assets" / "cartpole.xml"


class CartPoleEnv(gym.Env):
    """Minimal MuJoCo cart-pole environment.

    Observation order: [theta, theta_dot, x, x_dot]
    Action: Box(-1, 1), scaled to [-20, 20] N inside step().
    """

    metadata = {"render_modes": []}

    def __init__(self, frame_skip: int = 1, max_steps: int = 1000):
        self.model = mujoco.MjModel.from_xml_path(str(ASSET))
        self.data = mujoco.MjData(self.model)
        self.frame_skip = frame_skip
        self.max_steps = max_steps
        self.steps = 0

        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        high = np.array([0.6, 10.0, 2.5, 10.0], dtype=np.float32)
        self.observation_space = spaces.Box(-high, high, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if seed is not None:
            np.random.seed(seed)
        self.data.qpos[0] = self.np_random.uniform(-0.05, 0.05)
        self.data.qpos[1] = self.np_random.uniform(-0.08, 0.08)
        self.data.qvel[:] = 0.0
        self.steps = 0
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def _obs(self) -> np.ndarray:
        x, theta = self.data.qpos
        x_dot, theta_dot = self.data.qvel
        return np.array([theta, theta_dot, x, x_dot], dtype=np.float32)

    def step(self, action):
        u = float(np.clip(action[0], -1.0, 1.0)) * 20.0
        self.data.ctrl[0] = u
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.steps += 1
        theta, theta_dot, x, x_dot = self._obs()
        reward = 1.0 - 0.1 * abs(theta) - 0.01 * abs(x) - 0.001 * u * u
        terminated = abs(theta) > 0.5 or abs(x) > 2.0
        truncated = self.steps >= self.max_steps
        return np.array([theta, theta_dot, x, x_dot], dtype=np.float32), reward, terminated, truncated, {}
