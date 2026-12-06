# trad_rl_lab

传统控制 vs 强化学习：在 MuJoCo 里用同一个 cart-pole 问题，对比 **PD/PID、LQR、PPO**，并练习“看曲线”。

> 目标不是把算法跑通，而是能回答：这条曲线说明什么？哪个指标变好/变坏？为什么？
>
> 完整 10 周学习计划见：`/home/egg/trae-artifacts/学习计划_传统vsRL.md`
>
> **最新实验报告**：[在线版](https://chenbinzhiegg.github.io/trad_rl_lab/report/) ｜ [Markdown 版](docs/report.md)

---

## 环境

使用 `mujoco_env`（Python 3.10 + MuJoCo 3.14）：

```bash
conda activate mujoco_env
cd ~/trad_rl_lab
```

依赖：`mujoco`、`numpy`、`matplotlib`、`scipy`、`gymnasium`、`stable-baselines3`、`torch`。

---

## 快速开始

```bash
# 1) 随机动作：先看“失败”长什么样
python scripts/03_random_demo.py

# 2) PD/PID：角度能稳住，但小车会漂
python scripts/01_pid_demo.py

# 3) LQR：角度 + 位置都能收住
python scripts/02_lqr_demo.py

# 4) PPO：训练（正式训练建议 20 万步以上）
python scripts/04_train_ppo.py --steps 200000
python scripts/05_eval_ppo.py

# 5) TensorBoard：看训练曲线
tensorboard --logdir outputs/tb --port 6006
# 浏览器打开 http://localhost:6006
```

每次运行会在 `outputs/` 生成：

| 文件 | 内容 |
|---|---|
| `pid_curves.png/csv` | PID 的 theta、x、force、相图 |
| `lqr_curves.png/csv` | LQR 的四张图 |
| `random_curves.png/csv` | 随机动作的失败曲线 |
| `ppo_curves.png/csv` | PPO 策略的曲线 |
| `ppo_cartpole.zip` | PPO 模型 |

---

## 当前基线（初始扰动 5°）

| 方法 | max\|theta\| | RMS theta | max\|x\| | 结论 |
|---|---:|---:|---:|---|
| 随机动作 | 60.2° | 22.7° | 0.13 m | 很快倒下 |
| PID（kp=200, kd=5, kx=0.5, kv=0.5） | 5.0° | 0.38° | 0.43 m | 角度稳，小车漂 |
| LQR（Q=diag(20,1,200,5), R=1） | 5.0° | 0.64° | 0.09 m | 角度和位置都收住 |
| PPO（8k 步冒烟） | 65.2° | 10.6° | 2.03 m | 未训练充分，仅证明链路可跑 |

> PPO 的 8k 步只是冒烟测试；正式训练用 20 万步以上，并固定 seed、记录回报曲线。

---

## 目录

```text
trad_rl_lab/
├── assets/cartpole.xml          # MuJoCo 模型
├── src/
│   ├── envs/cartpole_env.py     # Gymnasium 包装
│   ├── controllers/pid.py       # PD/PID
│   ├── controllers/lqr.py       # LQR（线性化 + CARE）
│   └── plotting.py              # 指标、CSV、四联图
├── scripts/
│   ├── 01_pid_demo.py
│   ├── 02_lqr_demo.py
│   ├── 03_random_demo.py
│   ├── 04_train_ppo.py
│   └── 05_eval_ppo.py
├── docs/
│   ├── 学习计划.md
│   ├── 曲线阅读指南.md
│   ├── TensorBoard怎么看.md
│   ├── GitHub创建仓库教程.md
│   ├── 每周PPT模板.md
│   ├── report.md               # 实验报告（GitHub 直接可读）
│   └── report/                 # 实验报告排版版（HTML + 图片）
└── outputs/                     # 运行结果
    └── tb/                      # TensorBoard 日志
```

---

## 每周流程

1. 先写一句预测：这周改什么，曲线会怎么变？
2. 跑实验，保存图和数据。
3. 写 5 页 PPT：本周问题 / 做了什么 / 关键图 / 原来以为 vs 现在知道 / 没懂的问题。
4. 每两周发一次给学长或同学，问“哪里讲错了”。

---

## 下一步

- 把 cart-pole 换成**轮式倒立摆（WIP）**，更接近 D1 的两轮模式。
- 加入扰动测试、质量/摩擦随机化。
- 做 PID / LQR / PPO 的统一指标表和 3 分钟视频。
- 有余力再把同样的对比迁到 Isaac Lab / D1 仿真。
