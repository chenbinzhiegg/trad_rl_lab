"""Run a PID/PD controller on the MuJoCo cart-pole and save curves."""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.envs.cartpole_env import CartPoleEnv
from src.controllers.pid import PIDController
from src.plotting import plot_run, save_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--theta-deg", type=float, default=5.0)
    parser.add_argument("--kp", type=float, default=200.0)
    parser.add_argument("--kd", type=float, default=5.0)
    parser.add_argument("--ki", type=float, default=0.0)
    parser.add_argument("--kx", type=float, default=0.5)
    parser.add_argument("--kv", type=float, default=0.5)
    parser.add_argument("--outdir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    env = CartPoleEnv()
    env.reset(seed=0)
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = np.radians(args.theta_deg)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    controller = PIDController(
        kp=args.kp, kd=args.kd, ki=args.ki, kx=args.kx, kv=args.kv
    )

    dt = float(env.model.opt.timestep)
    steps = int(args.seconds / dt)
    t, theta_hist, x_hist, force_hist = [], [], [], []

    for k in range(steps):
        x, theta = env.data.qpos
        x_dot, theta_dot = env.data.qvel
        u = controller.act(theta, theta_dot, x, x_dot, dt)
        env.data.ctrl[0] = u
        mujoco.mj_step(env.model, env.data)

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
    csv_path = outdir / "pid_curves.csv"
    png_path = outdir / "pid_curves.png"
    save_csv(csv_path, t, theta_hist, x_hist, force_hist)
    metrics = plot_run(
        png_path, t, theta_hist, x_hist, force_hist,
        title=f"PID (kp={args.kp}, kd={args.kd}, kx={args.kx}, kv={args.kv})",
    )

    print("Saved:", csv_path)
    print("Saved:", png_path)
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
