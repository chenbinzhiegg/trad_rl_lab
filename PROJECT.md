# PROJECT: trad_rl_lab

> 这是学习工作区的入口文件。打开这个工作区时，先读这一页。

## 1. 这是什么

一个“传统控制 vs 强化学习”的学习仓库：在 MuJoCo 的 cart-pole 上，对比 **PD/PID、LQR、PPO**，练习看曲线、做对照实验、写周报。

## 2. 目标

- 会看控制曲线和训练曲线，能说出“好/坏/为什么/下一步”。
- 把 PID、状态空间、LQR、MDP、PPO 和代码、图对应起来。
- 10 周产出一个复试可用的作品：3 分钟视频 + 5 页报告 + 每周 PPT。

## 3. 当前阶段

- **第 1 周**：跑通三个 demo，学会看 theta / x / force / 相图。
- 当前基线：PID 角度稳但 x 漂 0.43 m；LQR 角度和位置都收住（x 0.09 m）。
- PPO 只做了冒烟测试，尚未正式训练。

## 4. 本周任务

1. 跑 `03_random_demo.py`、`01_pid_demo.py`、`02_lqr_demo.py`。
2. 回答：为什么 PID 的 x 会漂，而 LQR 不会？
3. 做 PPT1 五页，发给一个同学，只问“哪里讲错了”。

## 5. 运行环境

```bash
conda activate mujoco_env
cd ~/trad_rl_lab
python scripts/03_random_demo.py
python scripts/01_pid_demo.py
python scripts/02_lqr_demo.py
```

## 6. 关键文件

| 文件 | 作用 |
|---|---|
| `README.md` | 仓库说明、命令、当前结果 |
| `docs/学习计划.md` | 完整 10 周计划 |
| `docs/曲线阅读指南.md` | 控制/训练曲线怎么读 |
| `docs/TensorBoard怎么看.md` | TensorBoard 启动与指标解释 |
| `docs/每周PPT模板.md` | 5 页周报模板 |
| `src/controllers/pid.py` | PID |
| `src/controllers/lqr.py` | LQR |
| `src/envs/cartpole_env.py` | MuJoCo cart-pole 的 Gymnasium 包装 |
| `scripts/04_train_ppo.py` | PPO 训练（带 TensorBoard 日志） |

## 7. 不要做

- 不碰真机、不碰机械臂。
- 不追 SuperMimic 代码。
- 不同时开 Isaac Gym / Isaac Lab / MuJoCo 多条线。
- 不新建第二个学习仓库。

## 8. 下一个里程碑

第 2 周：完成 PID 参数对比表（kp/kd/kx/kv 四组），并能解释每组曲线为什么变。

## 9. 跨工作区参考

- `/home/egg/trae-artifacts/我的情况.md`
- `/home/egg/trae-artifacts/学习计划_传统vsRL.md`
- `/home/egg/trae-artifacts/2026-12-05_项目总览.md`
