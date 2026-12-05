"""Evaluate a trained PPO policy and save the same curves as PID/LQR."""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np
from stable_baselines3 import PPO

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.envs.cartpole_env import CartPoleEnv
from src.plotting import plot_run, save_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=str(ROOT / "outputs" / "ppo_cartpole.zip"))
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--theta-deg", type=float, default=5.0)
    parser.add_argument("--outdir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    model = PPO.load(args.model, device="cpu")
    env = CartPoleEnv()
    env.reset(seed=0)
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = np.radians(args.theta_deg)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    dt = float(env.model.opt.timestep)
    steps = int(args.seconds / dt)
    obs = env._obs()
    t, theta_hist, x_hist, force_hist = [], [], [], []

    for k in range(steps):
        action, _ = model.predict(obs, deterministic=True)
        u = float(action[0]) * 20.0
        env.data.ctrl[0] = u
        mujoco.mj_step(env.model, env.data)
        obs = env._obs()

        x, theta = env.data.qpos
        t.append(k * dt)
        theta_hist.append(theta)
        x_hist.append(x)
        force_hist.append(u)

        if abs(theta) > np.radians(60) or abs(x) > 3.0:
            break

    t = np.array(t)
    theta_hist = np.array(theta_hist)
    x_hist = np.array(x_hist)
    force_hist = np.array(force_hist)

    outdir = Path(args.outdir)
    save_csv(outdir / "ppo_curves.csv", t, theta_hist, x_hist, force_hist)
    metrics = plot_run(
        outdir / "ppo_curves.png", t, theta_hist, x_hist, force_hist,
        title="PPO (learned policy)",
    )
    print("Saved:", outdir / "ppo_curves.png")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
