# 传统控制 vs 强化学习 · Cart-Pole 同扰动对比

> 2026-12-06 ｜ MuJoCo 3.14 ｜ 6 s / 600 步 ｜ `scripts/06_compare_animation.py`

**结论：PID 的角度控制并不差，差在位置反馈太软；LQR 用更大的瞬时动作换来了更小的稳态漂移；PPO 能学会平衡，但位置精度仍不如模型驱动的 LQR。**

## 同扰动对比

三种控制器从竖直状态出发，在 t = 2 s 受到同一角速度脉冲（1.5 rad/s）。

![PID、LQR、PPO 同扰动对比](report/assets/compare_animation.gif)

![关键帧](report/assets/compare_keyframes.png)

## 指标

| 控制器 | 最大 \|θ\| | 最大 \|x\| | 最终 \|x\| | 结果 |
|---|---:|---:|---:|---|
| PID | 3.0° | 1.95 m | 1.95 m | 5.24 s 撞轨道限位 |
| LQR | 7.7° | 0.34 m | 0.01 m | 稳住并回中 |
| PPO | 5.3° | 0.98 m | 0.96 m | 稳住，回中偏慢 |

## 实验设置

| 项 | 设置 |
|---|---|
| 对象 | MuJoCo Cart-Pole，小车 1.0 kg，杆 0.1 kg / 0.5 m |
| 初始状态 | x = 0，θ = 0°，速度全为 0 |
| 扰动 | t = 2.0 s 施加 +1.5 rad/s 角速度脉冲 |
| 失败判据 | \|θ\| > 60° 或 \|x\| > 1.95 m |
| PID | kp=200, kd=5, kx=0.5, kv=0.5 |
| LQR | Q=diag(20,1,200,5), R=1 |
| PPO | SB3 MlpPolicy，20 万步，n_steps=1024，batch=256，lr=3e-4，seed 0 |

## 解读

- **PID 角度最稳却最先失败**：增益几乎全压在角度项（kp=200），位置反馈只有 kx=0.5。被推后角度迅速压回，但小车已获得横向速度，位置误差缓慢累积，5.24 s 到达轨道尽头。角度稳定和位置稳定是两个独立指标。
- **LQR 的代价与收益**：全状态反馈，允许杆摆到 7.7°，换取更大的回中力，最终位置误差收在 0.34 m 内并回到原点。用瞬时超调换稳态精度。
- **PPO 学到了什么**：能稳定平衡、被推后可恢复，但位置峰值 0.98 m、最终 0.96 m，说明它学会了"不倒"，还没学会"回中"，与位置项权重和训练步数有关。

## 局限

- 单 seed、单扰动幅值，尚不足以形成统计结论
- PPO 仅 20 万步，位置精度仍有提升空间
- 未做域随机化（质量、杆长、摩擦）
- 缺少恢复时间、控制能量等指标

## 复现

```bash
conda activate mujoco_env
cd ~/trad_rl_lab

python scripts/06_compare_animation.py
python scripts/06_compare_animation.py --push-vel 2.5
python scripts/06_compare_animation.py --controllers pid lqr
```

> 完整排版版本：[docs/report/index.html](report/index.html)
