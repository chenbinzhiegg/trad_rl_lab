"""在同一扰动下并排播放 PID / LQR / PPO，并导出 GIF 与关键帧拼图。

三个控制器从同一个竖直初始状态出发，在 t=push_time 时刻受到同一个角速度脉冲，
分成三栏同步渲染。脚本同时输出：
  - outputs/compare_animation.gif       用于 PPT / 聊天窗口的动态对比
  - outputs/compare_keyframes.png       3 控制器 x 4 时刻的关键帧拼图

用法：
    conda activate mujoco_env
    python scripts/06_compare_animation.py
    python scripts/06_compare_animation.py --controllers pid lqr
    python scripts/06_compare_animation.py --push-vel 2.0 --seconds 8
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.controllers.lqr import LQRController
from src.controllers.pid import PIDController
from src.envs.cartpole_env import CartPoleEnv

LABEL = {"pid": "PID", "lqr": "LQR", "ppo": "PPO"}
COLOR = {"pid": "#1f77b4", "lqr": "#2ca02c", "ppo": "#d62728"}

CART_W, CART_H = 0.4, 0.2
HINGE_Z = 0.2
POLE_LEN = 0.5
X_LIMIT, THETA_LIMIT_DEG = 1.95, 60.0


def setup_fonts():
    """图里要写中文，优先用系统自带的中文字体。"""
    plt.rcParams["font.family"] = [
        "Noto Sans CJK JP",
        "Droid Sans Fallback",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False


def find_ppo_model(explicit):
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise FileNotFoundError(f"找不到 PPO 模型：{path}")
        return path
    candidates = sorted(
        (ROOT / "outputs").glob("ppo_cartpole*.zip"),
        key=lambda p: p.stat().st_mtime,
    )
    return candidates[-1] if candidates else None


def rollout(kind, args, model=None):
    """跑一条完整轨迹；失败后剩余时刻留 NaN，方便画图时冻结画面。"""
    env = CartPoleEnv()
    env.reset(seed=args.seed)
    env.data.qpos[0] = 0.0
    env.data.qpos[1] = np.radians(args.theta_deg)
    env.data.qvel[:] = 0.0
    mujoco.mj_forward(env.model, env.data)

    if kind == "pid":
        controller = PIDController(kp=args.kp, kd=args.kd, kx=args.kx, kv=args.kv)
    elif kind == "lqr":
        controller = LQRController()
    else:
        controller = None

    dt = float(env.model.opt.timestep)
    n_steps = int(round(args.seconds / dt))
    push_step = int(round(args.push_time / dt))

    t = np.arange(n_steps) * dt
    xs = np.full(n_steps, np.nan)
    thetas = np.full(n_steps, np.nan)
    failed_at = None

    for k in range(n_steps):
        x, theta = env.data.qpos
        x_dot, theta_dot = env.data.qvel

        if kind == "pid":
            u = controller.act(theta, theta_dot, x, x_dot, dt)
        elif kind == "lqr":
            u = controller.act(x, x_dot, theta, theta_dot)
        else:
            action, _ = model.predict(env._obs(), deterministic=True)
            u = float(action[0]) * 20.0

        if k == push_step:
            env.data.qvel[1] += args.push_vel

        env.data.ctrl[0] = u
        mujoco.mj_step(env.model, env.data)

        x, theta = env.data.qpos
        xs[k] = x
        thetas[k] = theta

        if abs(theta) > np.radians(THETA_LIMIT_DEG) or abs(x) > X_LIMIT:
            failed_at = k * dt
            break

    return {"kind": kind, "t": t, "x": xs, "theta": thetas, "failed_at": failed_at}


def last_valid(arr, idx):
    """取第 idx 帧的值；该帧之后已失败时，沿用最后一个有效值冻结画面。"""
    idx = min(idx, len(arr) - 1)
    seg = arr[: idx + 1]
    mask = np.isfinite(seg)
    return float(seg[mask][-1]) if mask.any() else 0.0


def plot_cartpole(ax, x, theta, color, alpha=1.0):
    """在 ax 上画一个小车+杆，返回需要逐帧更新的图元。"""
    cart = Rectangle(
        (x - CART_W / 2, 0.0), CART_W, CART_H,
        facecolor=color, edgecolor="none", alpha=alpha,
    )
    ax.add_patch(cart)
    pole = Line2D(
        [x, x + POLE_LEN * np.sin(theta)],
        [HINGE_Z, HINGE_Z + POLE_LEN * np.cos(theta)],
        color=color, lw=4, solid_capstyle="round", alpha=alpha,
    )
    ax.add_line(pole)
    hinge = Line2D([x], [HINGE_Z], marker="o", ms=5,
                   color="white", markeredgecolor=color, alpha=alpha)
    ax.add_line(hinge)
    return cart, pole, hinge


def style_panel(ax):
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-0.45, 1.2)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.plot([-2.3, 2.3], [0.0, 0.0], color="#b8b8b8", lw=2, zorder=0)
    for wall in (-2.0, 2.0):
        ax.axvline(wall, color="#dcdcdc", ls=":", lw=1, zorder=0)


def build_figure(results, args, n_steps, steps_per_frame):
    n = len(results)
    fig = plt.figure(figsize=(4.1 * n, 4.9))
    grid = fig.add_gridspec(2, n, height_ratios=[1.2, 1.0], hspace=0.28, wspace=0.22)

    anim_axes, trace_axes = [], []
    theta_max = max(
        (np.nanmax(np.abs(np.degrees(r["theta"]))) for r in results if np.isfinite(r["theta"]).any()),
        default=10.0,
    )
    ylim = min(65.0, float(theta_max) + 5.0)

    for i, res in enumerate(results):
        kind = res["kind"]

        ax = fig.add_subplot(grid[0, i])
        style_panel(ax)
        ax.text(0.02, 0.99, LABEL[kind], transform=ax.transAxes, va="top", ha="left",
                fontsize=13, fontweight="bold", color=COLOR[kind])
        cart, pole, hinge = plot_cartpole(ax, 0.0, 0.0, COLOR[kind])
        status = ax.text(0.98, 0.99, "", transform=ax.transAxes, va="top", ha="right",
                         fontsize=9, family="monospace", color="#333333")
        fail_tag = ax.text(0.15, 0.99, "", transform=ax.transAxes, va="top", ha="left",
                           fontsize=11, color="#d62728", fontweight="bold")

        ax_t = fig.add_subplot(grid[1, i])
        ax_t.set_xlim(0.0, args.seconds)
        ax_t.set_ylim(-ylim, ylim)
        ax_t.grid(alpha=0.3)
        ax_t.set_xlabel("时间 (s)")
        if i == 0:
            ax_t.set_ylabel("杆角 θ (deg)")
        trace, = ax_t.plot([], [], color=COLOR[kind], lw=1.5)
        playhead = ax_t.axvline(0.0, color="#888888", lw=1)
        if res["failed_at"] is not None:
            ax_t.axvline(res["failed_at"], color="#d62728", ls="--", lw=1)
            ax_t.text(res["failed_at"], ylim * 0.82, " 失败", color="#d62728", fontsize=9)
        if i == 0:
            ax_t.axvline(args.push_time, color="#555555", ls=":", lw=1)
            ax_t.text(args.push_time, -ylim * 0.92, " push", color="#555555", fontsize=9)

        anim_axes.append((cart, pole, hinge, status, fail_tag))
        trace_axes.append((ax_t, trace, playhead))

    fig.subplots_adjust(top=0.87, bottom=0.17, left=0.05, right=0.98)
    fig.suptitle(f"同一扰动下的三种控制器（t={args.push_time:g} s 推杆）", fontsize=15)
    fig.text(0.5, 0.025,
             f"初始 θ={args.theta_deg:g}°　推杆冲量 {args.push_vel:g} rad/s　"
             f"判定失败：|θ|>{THETA_LIMIT_DEG:g}° 或 |x|>{X_LIMIT:g} m",
             ha="center", fontsize=9, color="#666666")

    def update(frame):
        idx = min(frame * steps_per_frame, n_steps - 1)
        now = idx * float(1.0 / (n_steps / args.seconds))
        artists = []
        for (cart, pole, hinge, status, fail_tag), res in zip(anim_axes, results):
            x = last_valid(res["x"], idx)
            theta = last_valid(res["theta"], idx)
            failed = res["failed_at"] is not None and now >= res["failed_at"]
            color = "#9a9a9a" if failed else COLOR[res["kind"]]
            alpha = 0.45 if failed else 1.0

            cart.set_xy((x - CART_W / 2, 0.0))
            cart.set_facecolor(color)
            cart.set_alpha(alpha)
            pole.set_data(
                [x, x + POLE_LEN * np.sin(theta)],
                [HINGE_Z, HINGE_Z + POLE_LEN * np.cos(theta)],
            )
            pole.set_color(color)
            pole.set_alpha(alpha)
            hinge.set_data([x], [HINGE_Z])
            hinge.set_markeredgecolor(color)
            hinge.set_alpha(alpha)

            status.set_text(
                f"t={now:4.2f}s  θ={np.degrees(theta):+5.1f}°  x={x:+.2f}m"
            )
            fail_tag.set_text("失败" if failed else "")
            artists += [cart, pole, hinge, status, fail_tag]

        for (ax_t, trace, playhead), res in zip(trace_axes, results):
            trace.set_data(res["t"][: idx + 1], np.degrees(res["theta"][: idx + 1]))
            playhead.set_xdata([now, now])
            artists += [trace, playhead]
        return artists

    return fig, update


def save_keyframes(path, results, args, n_steps):
    dt = args.seconds / n_steps
    times = [0.0, args.push_time + 0.4, args.push_time + 1.4, args.seconds]
    fig, axes = plt.subplots(
        len(results), len(times),
        figsize=(11.5, 1.55 * len(results) + 0.7),
        squeeze=False,
    )
    for row, res in enumerate(results):
        for col, t_snap in enumerate(times):
            ax = axes[row, col]
            idx = min(int(round(t_snap / dt)), n_steps - 1)
            x = last_valid(res["x"], idx)
            theta = last_valid(res["theta"], idx)
            failed = res["failed_at"] is not None and t_snap >= res["failed_at"]
            color = "#9a9a9a" if failed else COLOR[res["kind"]]
            plot_cartpole(ax, x, theta, color, alpha=0.45 if failed else 1.0)
            style_panel(ax)
            if row == 0:
                ax.set_title(f"t = {t_snap:g} s", fontsize=12)
            if col == 0:
                ax.text(0.02, 0.98, LABEL[res["kind"]], transform=ax.transAxes,
                        va="top", fontsize=13, fontweight="bold", color=COLOR[res["kind"]])
            if failed:
                ax.text(0.98, 0.98, "失败", transform=ax.transAxes,
                        va="top", ha="right", fontsize=11, color="#d62728", fontweight="bold")

    fig.suptitle(
        f"同一起点、同一扰动：t={args.push_time:g} s 推杆（{args.push_vel:g} rad/s）",
        fontsize=14,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--controllers", nargs="+", default=["pid", "lqr", "ppo"],
                        choices=["pid", "lqr", "ppo"])
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--seconds", type=float, default=6.0)
    parser.add_argument("--theta-deg", type=float, default=0.0)
    parser.add_argument("--push-time", type=float, default=2.0)
    parser.add_argument("--push-vel", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--kp", type=float, default=200.0)
    parser.add_argument("--kd", type=float, default=5.0)
    parser.add_argument("--kx", type=float, default=0.5)
    parser.add_argument("--kv", type=float, default=0.5)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--dpi", type=int, default=90)
    parser.add_argument("--outdir", type=str, default=str(ROOT / "outputs"))
    args = parser.parse_args()

    setup_fonts()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    kinds = list(dict.fromkeys(args.controllers))
    model, model_path = None, None
    if "ppo" in kinds:
        model_path = find_ppo_model(args.model)
        if model_path is None:
            print("未找到 PPO 模型，跳过 PPO。先运行 scripts/04_train_ppo.py 再试。")
            kinds = [k for k in kinds if k != "ppo"]
        else:
            from stable_baselines3 import PPO

            model = PPO.load(str(model_path), device="cpu")
            print("PPO 模型:", model_path)
    if not kinds:
        raise SystemExit("没有可运行的控制器。")

    results = []
    for kind in kinds:
        res = rollout(kind, args, model)
        results.append(res)
        max_x = float(np.nanmax(np.abs(res["x"])))
        max_theta = float(np.nanmax(np.degrees(np.abs(res["theta"]))))
        print(
            f"{LABEL[kind]:4s} | 最大|θ|={max_theta:5.1f}° | 最大|x|={max_x:.2f} m | "
            f"失败时刻={res['failed_at'] if res['failed_at'] is None else round(res['failed_at'], 2)}"
        )

    dt = float(CartPoleEnv().model.opt.timestep)
    n_steps = int(round(args.seconds / dt))
    steps_per_frame = max(1, int(round(1.0 / (args.fps * dt))))
    n_frames = int(np.ceil(n_steps / steps_per_frame))

    fig, update = build_figure(results, args, n_steps, steps_per_frame)
    gif_path = outdir / "compare_animation.gif"
    anim = FuncAnimation(
        fig, update, frames=n_frames, interval=1000 / args.fps, blit=False
    )
    anim.save(str(gif_path), writer=PillowWriter(fps=args.fps), dpi=args.dpi)
    plt.close(fig)
    print("已保存:", gif_path)

    keyframe_path = outdir / "compare_keyframes.png"
    save_keyframes(keyframe_path, results, args, n_steps)
    print("已保存:", keyframe_path)


if __name__ == "__main__":
    main()
