"""Run an LQR controller on the MuJoCo cart-pole and save curves."""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.envs.cartpole_env import CartPoleEnv
from src.controllers.lqr import LQRController
from src.plotting import plot_run, save_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--theta-deg", type=float, default=5.0)
    parser.add_argument("--cart-mass", type=float, default=1.0)
    parser.add_argument("--pole-mass", type=float, default=0.1)
    parser.add_argument("--pole-com", type=float, default=0.25)
    parser.add_argument("--outdir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    env = CartPoleEnv()
    env.reset(seed=0)
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = np.radians(args.theta_deg)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    controller = LQRController(
        cart_mass=args.cart_mass,
        pole_mass=args.pole_mass,
        pole_com=args.pole_com,
    )
    print("LQR gain K:", np.round(controller.K, 3).tolist())

    dt = float(env.model.opt.timestep)
    steps = int(args.seconds / dt)
    t, theta_hist, x_hist, force_hist = [], [], [], []

    for k in range(steps):
        x, theta = env.data.qpos
        x_dot, theta_dot = env.data.qvel
        u = controller.act(x, x_dot, theta, theta_dot)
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
    csv_path = outdir / "lqr_curves.csv"
    png_path = outdir / "lqr_curves.png"
    save_csv(csv_path, t, theta_hist, x_hist, force_hist)
    metrics = plot_run(
        png_path, t, theta_hist, x_hist, force_hist,
        title="LQR (linearized model)",
    )

    print("Saved:", csv_path)
    print("Saved:", png_path)
    for key, value in metrics.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
