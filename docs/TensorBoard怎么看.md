# TensorBoard 怎么看

> 一句话：TensorBoard 是一个网页仪表盘，把训练过程中记录的数字（回报、损失、熵、KL…）画成曲线，让你判断“到底学没学、哪里坏了”。

---

## 1. 它是什么

训练时，PPO 每一步都会产生很多数字：

- 平均回报 `ep_rew_mean`
- 平均存活步数 `ep_len_mean`
- 策略损失 `policy_gradient_loss`
- 价值损失 `value_loss`
- 熵 `entropy_loss`
- 策略更新幅度 `approx_kl`
- 学习率、FPS……

TensorBoard 把这些数字按“步数/时间”画成曲线。你不需要盯着终端滚动的日志。

---

## 2. 怎么启动

本仓库的 PPO 已经把日志写到 `outputs/tb/`：

```bash
conda activate mujoco_env
cd ~/trad_rl_lab

# 先训练（日志会写入 outputs/tb）
python scripts/04_train_ppo.py --steps 200000

# 再启动 TensorBoard
tensorboard --logdir outputs/tb --port 6006
```

浏览器打开：

```text
http://localhost:6006
```

如果 6006 被占用，换端口：

```bash
tensorboard --logdir outputs/tb --port 6007
```

> 当前 `outputs/tb` 里是 4k 步的冒烟日志，只用来熟悉界面；正式结论要跑 20 万步以上。

---

## 3. 界面里看什么

左侧栏主要看 **SCALARS**（标量曲线），这是最常用的。

| 面板/指标 | 含义 | 怎么看 |
|---|---|---|
| `rollout/ep_rew_mean` | 平均回报 | 应该上升；长期平坦=没学 |
| `rollout/ep_len_mean` | 平均存活步数 | 应该变长；变短=策略早死 |
| `train/policy_gradient_loss` | 策略损失 | 看量级和震荡，不必追求降到 0 |
| `train/value_loss` | 价值损失 | 回报变大时上升不一定坏；爆炸才是问题 |
| `train/entropy_loss` | 熵/探索 | 迅速变小=过早确定 |
| `train/approx_kl` | 策略更新幅度 | 长期过大=训练不稳定 |
| `train/learning_rate` | 学习率 | 是否被 schedule 降没 |
| `time/fps` | 速度 | 评估训练成本 |

### 读图的四个步骤

1. **看轴**：横轴是 step 还是 wall time？纵轴是什么单位？
2. **看趋势**：上升、下降、平台、塌陷？
3. **看波动**：方差多大？有没有离群点？
4. **看对照**：和哪个 run 比？只改了一个变量吗？

### 平滑滑块

右上角有 Smoothing（默认 0.6 左右）。

- 平滑太高：会把塌陷抹平，看起来“很稳”。
- 平滑太低：噪声大，容易过度解读。
- 建议：先看 0.6，再切到 0 看原始曲线。

---

## 4. 常见“坏曲线”长什么样

| 现象 | 可能原因 | 下一步 |
|---|---|---|
| `ep_rew_mean` 一直平 | 奖励太稀疏/观测不对/动作饱和 | 先检查环境和奖励 |
| `ep_rew_mean` 先升后塌 | 学习率太大/训练不稳定 | 降 lr，减小 clip |
| `ep_len_mean` 变短 | 策略学会“早死” | 检查终止条件和惩罚 |
| `entropy_loss` 迅速接近 0 | 探索消失 | 增大 `ent_coef` |
| `approx_kl` 长期很大 | 每次更新太猛 | 降 lr / 减小 `n_epochs` |
| `value_loss` 爆炸 | 回报尺度太大/网络不稳 | 检查 reward scale、梯度裁剪 |

---

## 5. 本仓库的练习

1. 跑 4k 步，打开 TensorBoard，找到 `rollout/ep_rew_mean`。
2. 回答：它是上升、下降还是平的？为什么 4k 步不能说明问题？
3. 跑 20 万步，再对比：
   - 回报是否上升？
   - `ep_len_mean` 是否变长？
   - `approx_kl` 是否稳定？
4. 把两张图截到 PPT 第 3 页，各写一句结论。

> 记住：**训练曲线好看 ≠ 策略好**。最终一定要用 `05_eval_ppo.py` 做 deterministic 评估，并看 theta/x/force 曲线。
