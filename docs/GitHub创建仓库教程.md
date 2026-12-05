# 把仓库传到 GitHub（超简单教程）

> 前提：已经装好 `git`（终端输入 `git --version` 能出版本号）。
> 下面命令都在 `~/trad_rl_lab` 目录里执行。

---

## 第 1 步：在 GitHub 网页上建一个空仓库

1. 打开 https://github.com ，登录。
2. 右上角 `+` → `New repository`。
3. 填写：
   - `Repository name`：`trad_rl_lab`
   - 可见性：选 `Private`（自己练习）或 `Public`（想给别人看）
4. **不要勾选** `Add a README file`、`.gitignore`、`license`（保持空仓库）。
5. 点 `Create repository`。

建好后网页会显示一串命令，先别关页面，第 3 步要用到里面的仓库地址。

---

## 第 2 步：在本地把代码变成 Git 仓库

```bash
cd ~/trad_rl_lab

git init                          # 初始化仓库
git add .                         # 把当前所有文件加入暂存
git commit -m "first commit"      # 提交一次
```

> 如果提示 `Please tell me who you are`，先设置名字和邮箱（只需一次）：
>
> ```bash
> git config --global user.name "你的名字"
> git config --global user.email "你的邮箱"
> ```
>
> 然后重新执行 `git commit -m "first commit"`。

---

## 第 3 步：关联 GitHub 并推送

```bash
# 把 <你的用户名> 换成自己的 GitHub 用户名
git remote add origin https://github.com/<你的用户名>/trad_rl_lab.git

git branch -M main                # 主分支改名为 main
git push -u origin main
```

第一次 `push` 会要求登录：

- 弹窗的话，选 `Sign in with your browser`，浏览器授权即可。
- 命令行要求密码时，**不能填 GitHub 登录密码**，要填 **Personal Access Token**：
  GitHub 网页 → 右上角头像 → `Settings` → 最下面 `Developer settings`
  → `Personal access tokens` → `Tokens (classic)` → `Generate new token (classic)`
  → 勾选 `repo` → 生成后复制，粘贴到密码位置。

推送成功后，刷新 GitHub 页面就能看到代码了。

---

## 第 4 步：以后每天怎么提交

```bash
cd ~/trad_rl_lab

git status                    # 看哪些文件改了
git add .                     # 加入本次修改
git commit -m "说明这次改了什么"
git push                      # 推到 GitHub
```

---

## 常见问题

| 现象 | 原因 / 解决 |
|---|---|
| `remote origin already exists` | 已经关联过了。改地址用：`git remote set-url origin <新地址>` |
| `Authentication failed` | 密码处要填 Token，不是登录密码；或重新 `git push` 走浏览器授权 |
| `rejected (fetch first)` | GitHub 上有本地没有的提交，先 `git pull --rebase origin main` 再 `git push` |
| 不小心把大文件提交了 | 训练输出（`outputs/`）建议不传：在 `.gitignore` 里加一行 `outputs/` |

---

## 记住三件事

1. GitHub 上先建**空仓库**，本地再 `git init`，避免冲突。
2. 每次改完代码：`git add .` → `git commit -m "..."` → `git push`。
3. 提交信息写清楚“改了什么、为什么”，以后回看才有用。
