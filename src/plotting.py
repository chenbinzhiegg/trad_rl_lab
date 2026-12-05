import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def compute_metrics(t, theta, x, force):
    theta_deg = np.degrees(theta)
    abs_theta = np.abs(theta_deg)
    abs_x = np.abs(x)

    settle_time = None
    outside = np.where(abs_theta > 2.0)[0]
    if len(outside) > 0 and outside[-1] < len(t) - 1:
        settle_time = float(t[outside[-1] + 1])

    return {
        "max_theta_deg": float(abs_theta.max()),
        "rms_theta_deg": float(np.sqrt(np.mean(theta_deg**2))),
        "max_cart_x_m": float(abs_x.max()),
        "rms_force_n": float(np.sqrt(np.mean(force**2))),
        "settle_time_s": settle_time,
        "final_theta_deg": float(theta_deg[-1]),
        "final_x_m": float(x[-1]),
    }


def save_csv(path, t, theta, x, force):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "theta_deg", "x_m", "force_n"])
        for row in zip(t, np.degrees(theta), x, force):
            writer.writerow([f"{v:.6f}" for v in row])


def plot_run(path, t, theta, x, force, title="CartPole"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(t, theta, x, force)
    theta_deg = np.degrees(theta)
    theta_dot = np.gradient(theta, t)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    ax = axes[0, 0]
    ax.plot(t, theta_deg, label="theta")
    ax.axhline(2.0, color="gray", ls="--", lw=0.8)
    ax.axhline(-2.0, color="gray", ls="--", lw=0.8)
    ax.set_ylabel("theta (deg)")
    ax.set_title("Pole angle")

    ax = axes[0, 1]
    ax.plot(t, x, color="tab:orange", label="cart x")
    ax.set_ylabel("x (m)")
    ax.set_title("Cart position")

    ax = axes[1, 0]
    ax.plot(t, force, color="tab:green", label="force")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("force (N)")
    ax.set_title("Control force")

    ax = axes[1, 1]
    ax.plot(theta_deg, theta_dot, color="tab:red", lw=1.0)
    ax.set_xlabel("theta (deg)")
    ax.set_ylabel("theta_dot (rad/s)")
    ax.set_title("Phase portrait")

    for ax in axes.flat:
        ax.grid(alpha=0.3)

    fig.suptitle(
        f"{title} | max|theta|={metrics['max_theta_deg']:.1f} deg, "
        f"RMS theta={metrics['rms_theta_deg']:.1f} deg, "
        f"max|x|={metrics['max_cart_x_m']:.2f} m"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return metrics
