"""Run random actions to see what a failure looks like."""

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.envs.cartpole_env import CartPoleEnv
from src.plotting import plot_run, save_csv


def main():
    env = CartPoleEnv()
    env.reset(seed=1)
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = np.radians(5.0)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    rng = np.random.default_rng(0)
    dt = float(env.model.opt.timestep)
    t, theta_hist, x_hist, force_hist = [], [], [], []

    for k in range(int(10.0 / dt)):
        u = float(rng.uniform(-20.0, 20.0))
        env.data.ctrl[0] = u
        mujoco.mj_step(env.model, env.data)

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

    outdir = ROOT / "outputs"
    save_csv(outdir / "random_curves.csv", t, theta_hist, x_hist, force_hist)
    metrics = plot_run(
        outdir / "random_curves.png", t, theta_hist, x_hist, force_hist,
        title="Random actions (baseline)",
    )
    print("Saved:", outdir / "random_curves.png")
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
