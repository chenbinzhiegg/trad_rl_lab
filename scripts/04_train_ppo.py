"""Train PPO on the MuJoCo cart-pole."""

import argparse
import sys
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.envs.cartpole_env import CartPoleEnv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--outdir", type=str, default=str(ROOT / "outputs"))
    parser.add_argument("--tb-log", type=str, default=str(ROOT / "outputs" / "tb"))
    parser.add_argument("--run-name", type=str, default="ppo_cartpole")
    parser.add_argument("--save-name", type=str, default="ppo_cartpole")
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    Path(args.tb_log).mkdir(parents=True, exist_ok=True)

    env = Monitor(CartPoleEnv())
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        n_steps=1024,
        batch_size=256,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        seed=args.seed,
        device="cpu",
        tensorboard_log=args.tb_log,
    )
    model.learn(total_timesteps=args.steps, tb_log_name=args.run_name)
    path = outdir / args.save_name
    model.save(str(path))
    print("Saved model:", str(path) + ".zip")
    print("TensorBoard logs:", args.tb_log)
    print(f"Open: tensorboard --logdir {args.tb_log} --port 6006")


if __name__ == "__main__":
    main()
