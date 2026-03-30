"""
第五章  数值实验
流数据环境下期望分位回归的在线更新方法

实验设计原则
────────────
数值实验不逐条验证理论推导的精确结论（收敛阶、协方差等），
而是集中回答方法论层面的四个核心问题：

  Exp 1  可更新估计是否足够接近全数据估计？
         —— 改变批次数 b（总样本量固定）与批量大小 n_b（批次数固定）
  Exp 2  与已有在线基线相比，本文方法是否更稳、更快？
         —— 基线：在线梯度下降（SGD）、仅用当前批次估计（Batch-only）
  Exp 3  高维惩罚：变量选择与估计精度在不同稀疏度 / 维数下的表现？
         —— 与全数据 SCAD、LASSO 基线比较
  Exp 4  异方差鲁棒性
         —— 同方差 / 异方差 DGP 下各方法的 RMSE 对比

依赖：numpy, scipy, matplotlib, pandas
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import warnings
warnings.filterwarnings("ignore")

plt.rcParams['font.sans-serif']=['STHeiti']
plt.rcParams['axes.unicode_minus']=False

# ════════════════════════════════════════════════════════════════
#  §0  排版设置
# ════════════════════════════════════════════════════════════════
plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 10.5, "axes.labelsize": 10,
    "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "figure.dpi": 160, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.8, "lines.markersize": 5,
})
C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
M = ["o", "s", "^", "D", "v", "P"]


# ════════════════════════════════════════════════════════════════
#  §1  基础工具函数
# ════════════════════════════════════════════════════════════════

def omega(r, tau):
    return np.where(r >= 0, tau, 1.0 - tau)

def psi(r, tau):
    return omega(r, tau) * r

def als_loss(r, tau):
    return 0.5 * omega(r, tau) * r ** 2

def scad_deriv(t, lam, a=3.7):
    t = np.abs(t)
    return np.where(t <= lam, lam,
           np.where(t <= a * lam, (a * lam - t) / (a - 1), 0.0))

def soft_threshold(z, lam):
    return np.sign(z) * np.maximum(np.abs(z) - lam, 0.0)


# ════════════════════════════════════════════════════════════════
#  §2  求解器
# ════════════════════════════════════════════════════════════════

# ──── 2.1  全数据 IRLS ────────────────────────────────────────
def irls_full(X, y, tau, max_iter=500, tol=1e-9, kappa=1e-8):
    """全数据期望分位回归 IRLS（第2章式2-30）"""
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(max_iter):
        r = y - X @ beta
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        A = X.T @ np.diag(w) @ X + kappa * np.eye(p)
        beta_new, *_ = np.linalg.lstsq(A, X.T @ (np.diag(w) @ y), rcond=None)
        if np.linalg.norm(beta_new - beta) / max(1., np.linalg.norm(beta)) < tol:
            beta = beta_new; break
        beta = beta_new
    r = y - X @ beta
    J = X.T @ np.diag(np.clip(omega(r, tau), 1e-12, 1.)) @ X
    return beta, J


# ──── 2.2  可更新 IRLS（第3章式3-37）────────────────────────
def irls_online(Xb, yb, tau, beta_prev, J_bar, max_iter=200,
                tol=1e-9, kappa=1e-8):
    """
    可更新 IRLS：β^(r+1) = (J̄_{b-1} + Xb'Wb Xb)^{-1}(J̄_{b-1}β̂_{b-1} + Xb'Wb yb)
    返回 (beta_hat, J_batch)
    """
    p = Xb.shape[1]
    beta = beta_prev.copy()
    for _ in range(max_iter):
        r = yb - Xb @ beta
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        XtWX = Xb.T @ np.diag(w) @ Xb
        A = J_bar + XtWX + kappa * np.eye(p)
        c = J_bar @ beta_prev + Xb.T @ (np.diag(w) @ yb)
        beta_new, *_ = np.linalg.lstsq(A, c, rcond=None)
        if np.linalg.norm(beta_new - beta) / max(1., np.linalg.norm(beta)) < tol:
            beta = beta_new; break
        beta = beta_new
    r = yb - Xb @ beta
    J_batch = Xb.T @ np.diag(np.clip(omega(r, tau), 1e-12, 1.)) @ Xb
    return beta, J_batch


# ──── 2.3  在线 SGD 基线 ─────────────────────────────────────
def sgd_online(Xb, yb, tau, beta_prev, lr=None, nb_cum=None):
    """
    批次级 SGD 基线（每批做一次梯度步）。
    步长 = lr / sqrt(nb_cum)（Polyak-Ruppert 递减）
    梯度 = -1/nb * Xb' ψ_τ(yb - Xb β)
    """
    nb = len(yb)
    if lr is None:
        lr = 1.0
    if nb_cum is None:
        nb_cum = nb
    step = lr / np.sqrt(nb_cum)
    r = yb - Xb @ beta_prev
    grad = -Xb.T @ psi(r, tau) / nb
    return beta_prev - step * grad


# ──── 2.4  Batch-only 基线（仅用当前批次）───────────────────
def irls_batch_only(Xb, yb, tau, kappa=1e-8, max_iter=200, tol=1e-9):
    """仅用当前批次数据做全量 IRLS（忽略历史），作为 naive 基线"""
    nb, p = Xb.shape
    beta, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
    for _ in range(max_iter):
        r = yb - Xb @ beta
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        A = Xb.T @ np.diag(w) @ Xb + kappa * np.eye(p)
        beta_new, *_ = np.linalg.lstsq(A, Xb.T @ (np.diag(w) @ yb), rcond=None)
        if np.linalg.norm(beta_new - beta) / max(1., np.linalg.norm(beta)) < tol:
            beta = beta_new; break
        beta = beta_new
    return beta


# ──── 2.5  高维惩罚可更新（第4章，修正版）──────────────────
def penalized_online(Xb, yb, tau, beta_prev, J_bar, zeta_prev,
                     Nb, nb_prev, lam,
                     max_outer=12, max_cd=300, tol=1e-9, kappa=1e-8, a=3.7):
    """
    SCAD 惩罚可更新估计，LLA + 坐标下降（第4章式4-22~4-25）。
    软阈值阈值 = Nb · λ · w_lla[k]（正确缩放）
    """
    nb = len(yb); p = Xb.shape[1]; N = nb_prev + nb
    beta = beta_prev.copy()
    for _ in range(max_outer):
        r = yb - Xb @ beta
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        XtWX = Xb.T @ np.diag(w) @ Xb
        A = J_bar + XtWX + kappa * np.eye(p)
        c = J_bar @ beta_prev + Xb.T @ (np.diag(w) @ yb) + nb_prev * zeta_prev
        wlla = scad_deriv(beta, lam, a)
        beta_cd = beta.copy()
        for _ in range(max_cd):
            b_old = beta_cd.copy()
            for k in range(p):
                rk = c[k] - A[k] @ beta_cd + A[k, k] * beta_cd[k]
                beta_cd[k] = soft_threshold(rk, N * lam * wlla[k]) / A[k, k]
            if np.linalg.norm(beta_cd - b_old) / max(1., np.linalg.norm(b_old)) < tol:
                break
        if np.linalg.norm(beta_cd - beta) / max(1., np.linalg.norm(beta)) < tol:
            beta = beta_cd; break
        beta = beta_cd
    r = yb - Xb @ beta
    J_b = Xb.T @ np.diag(np.clip(omega(r, tau), 1e-12, 1.)) @ Xb
    zeta = scad_deriv(beta, lam, a) * np.sign(beta)
    return beta, J_b, zeta


def penalized_full(X, y, tau, lam, penalty="scad", max_outer=12,
                   max_cd=300, tol=1e-9, kappa=1e-8, a=3.7):
    """全数据 SCAD / LASSO 惩罚期望分位回归（LLA + 坐标下降）"""
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    for _ in range(max_outer):
        r = y - X @ beta
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        XtWX = X.T @ np.diag(w) @ X
        A = XtWX / n + kappa * np.eye(p)
        c = X.T @ (np.diag(w) @ y) / n
        wlla = scad_deriv(beta, lam, a) if penalty == "scad" else np.ones(p) * lam
        beta_cd = beta.copy()
        for _ in range(max_cd):
            b_old = beta_cd.copy()
            for k in range(p):
                rk = c[k] - A[k] @ beta_cd + A[k, k] * beta_cd[k]
                thr = lam * wlla[k] if penalty == "scad" else lam
                beta_cd[k] = soft_threshold(rk, thr) / A[k, k]
            if np.linalg.norm(beta_cd - b_old) / max(1., np.linalg.norm(b_old)) < tol:
                break
        if np.linalg.norm(beta_cd - beta) / max(1., np.linalg.norm(beta)) < tol:
            beta = beta_cd; break
        beta = beta_cd
    return beta


def bic_online(Xb, yb, tau, beta_hat, beta_prev, J_bar, zeta_prev, Nb, nb_prev):
    nb = len(yb)
    r = yb - Xb @ beta_hat
    loss = np.sum(als_loss(r, tau))
    delta = beta_hat - beta_prev
    obj = max((0.5 * delta @ J_bar @ delta + loss - nb_prev * (zeta_prev @ delta)) / Nb,
              1e-300)
    df = np.sum(np.abs(beta_hat) > 1e-6)
    return np.log(obj) + df * np.log(Nb) / Nb


def bic_full(X, y, tau, lam_seq, _unused=None):
    """全数据 BIC 选 λ（SCAD）"""
    n = len(y)
    best_bic, best_beta, best_lam = np.inf, None, lam_seq[0]
    for lam in lam_seq:
        b = penalized_full(X, y, tau, lam, "scad")
        r = y - X @ b
        obj = max(np.mean(als_loss(r, tau)), 1e-300)
        df = np.sum(np.abs(b) > 1e-6)
        bic = np.log(obj) + df * np.log(n) / n
        if bic < best_bic:
            best_bic, best_beta, best_lam = bic, b, lam
    return best_beta, best_lam


# ════════════════════════════════════════════════════════════════
#  §3  数据生成
# ════════════════════════════════════════════════════════════════

def make_data(n, p, beta0, hetero=True, rng=None):
    if rng is None: rng = np.random.default_rng()
    X = rng.standard_normal((n, p))
    sigma = (1.0 + 0.5 * np.abs(X[:, 0])) if hetero else np.ones(n)
    y = X @ beta0 + rng.normal(0, sigma)
    return X, y


# ════════════════════════════════════════════════════════════════
#  §4  实验一：可更新估计 vs 全数据估计
#      核心问题：固定总量改批次 / 固定批次改批量，gap 如何变化？
# ════════════════════════════════════════════════════════════════

def exp1_online_vs_full(tau_list=(0.25, 0.50, 0.75),
                         n_rep=300, p=5, seed=0):
    """
    两个子实验：
    1a  固定总样本量 N=1000，改变批次数 b ∈ {2,5,10,20,50}
        指标：RMSE_online / RMSE_full（相对效率），越接近 1 越好
    1b  固定批次数 b=10，改变批量大小 n_b ∈ {30,60,100,200,500}
        指标：同上
    """
    print("\n" + "═"*62)
    print("  实验一：可更新估计 vs 全数据估计")
    print("═"*62)

    rng = np.random.default_rng(seed)
    beta0 = np.array([1.5, -1.0, 0.8, -0.5, 0.3])
    N_fixed, b_fixed = 1000, 10

    # ── 1a：固定总量，改批次数 ──────────────────────────────
    b_list = [2, 5, 10, 20, 50]
    records_a = []
    for tau in tau_list:
        for b in b_list:
            nb = N_fixed // b
            rmse_o, rmse_f = [], []
            for _ in range(n_rep):
                X_all, y_all = make_data(nb * b, p, beta0, rng=rng)
                beta_f, _ = irls_full(X_all, y_all, tau)

                beta_o, Jbar = irls_full(X_all[:nb], y_all[:nb], tau)
                for j in range(1, b):
                    Xs, ys = X_all[j*nb:(j+1)*nb], y_all[j*nb:(j+1)*nb]
                    beta_o, Jb = irls_online(Xs, ys, tau, beta_o, Jbar)
                    Jbar = Jbar + Jb

                rmse_o.append(np.linalg.norm(beta_o - beta0))
                rmse_f.append(np.linalg.norm(beta_f - beta0))

            rel = np.mean(rmse_o) / np.mean(rmse_f)
            records_a.append({"tau": tau, "b": b, "N": nb*b,
                               "RMSE_online": np.mean(rmse_o),
                               "RMSE_full": np.mean(rmse_f),
                               "RelEff": rel})
            print(f"  [1a] τ={tau:.2f}  b={b:3d}  n_b={nb:4d} | "
                  f"RelEff={rel:.4f}  RMSE_o={np.mean(rmse_o):.4f}  "
                  f"RMSE_f={np.mean(rmse_f):.4f}")

    # ── 1b：固定批次数，改批量大小 ──────────────────────────
    nb_list = [30, 60, 100, 200, 500]
    records_b = []
    for tau in tau_list:
        for nb in nb_list:
            N = nb * b_fixed
            rmse_o, rmse_f = [], []
            for _ in range(n_rep):
                X_all, y_all = make_data(N, p, beta0, rng=rng)
                beta_f, _ = irls_full(X_all, y_all, tau)

                beta_o, Jbar = irls_full(X_all[:nb], y_all[:nb], tau)
                for j in range(1, b_fixed):
                    Xs, ys = X_all[j*nb:(j+1)*nb], y_all[j*nb:(j+1)*nb]
                    beta_o, Jb = irls_online(Xs, ys, tau, beta_o, Jbar)
                    Jbar = Jbar + Jb

                rmse_o.append(np.linalg.norm(beta_o - beta0))
                rmse_f.append(np.linalg.norm(beta_f - beta0))

            rel = np.mean(rmse_o) / np.mean(rmse_f)
            records_b.append({"tau": tau, "b": b_fixed, "N": N,
                               "n_b": nb, "RMSE_online": np.mean(rmse_o),
                               "RMSE_full": np.mean(rmse_f), "RelEff": rel})
            print(f"  [1b] τ={tau:.2f}  b={b_fixed}  n_b={nb:4d}  N={N:5d} | "
                  f"RelEff={rel:.4f}")

    return pd.DataFrame(records_a), pd.DataFrame(records_b)


# ════════════════════════════════════════════════════════════════
#  §5  实验二：与在线基线方法的比较
#      基线：(A) 批次级 SGD   (B) Batch-only（仅用当前批次）
#      本文方法：可更新 IRLS（Proposed）
#      指标：每个 τ 下，RMSE vs 真值 随批次累积的收敛轨迹
# ════════════════════════════════════════════════════════════════

def exp2_vs_baselines(tau_list=(0.25, 0.50, 0.75),
                       b_total=20, nb=100,
                       n_rep=200, p=5, seed=1):
    """
    三种方法逐批 RMSE 轨迹（平均 + 标准差带）
    """
    print("\n" + "═"*62)
    print("  实验二：与在线基线方法的比较")
    print("═"*62)

    rng = np.random.default_rng(seed)
    beta0 = np.array([1.5, -1.0, 0.8, -0.5, 0.3])

    # 存储每个 (tau, method) 的逐批 RMSE 矩阵 (n_rep × b_total)
    results = {}   # key: (tau, method)

    for tau in tau_list:
        traj_prop  = np.zeros((n_rep, b_total))   # Proposed
        traj_sgd   = np.zeros((n_rep, b_total))   # SGD
        traj_batch = np.zeros((n_rep, b_total))   # Batch-only

        for rep in range(n_rep):
            N = nb * b_total
            X_all, y_all = make_data(N, p, beta0, rng=rng)

            # ── 初始化（第1批）──
            X0, y0 = X_all[:nb], y_all[:nb]
            beta_prop, Jbar = irls_full(X0, y0, tau)
            beta_sgd   = irls_batch_only(X0, y0, tau)   # SGD 初始化用 batch-only
            beta_batch = irls_batch_only(X0, y0, tau)

            traj_prop[rep, 0]  = np.linalg.norm(beta_prop  - beta0)
            traj_sgd[rep, 0]   = np.linalg.norm(beta_sgd   - beta0)
            traj_batch[rep, 0] = np.linalg.norm(beta_batch - beta0)

            # ── 逐批更新 ──
            Nb_cum = nb
            for j in range(1, b_total):
                Xs, ys = X_all[j*nb:(j+1)*nb], y_all[j*nb:(j+1)*nb]
                Nb_cum += nb

                # Proposed
                beta_prop, Jb = irls_online(Xs, ys, tau, beta_prop, Jbar)
                Jbar = Jbar + Jb

                # SGD（批次级，步长 lr/√Nb_cum）
                beta_sgd = sgd_online(Xs, ys, tau, beta_sgd,
                                       lr=2.0, nb_cum=Nb_cum)

                # Batch-only
                beta_batch = irls_batch_only(Xs, ys, tau)

                traj_prop[rep, j]  = np.linalg.norm(beta_prop  - beta0)
                traj_sgd[rep, j]   = np.linalg.norm(beta_sgd   - beta0)
                traj_batch[rep, j] = np.linalg.norm(beta_batch - beta0)

        results[(tau, "Proposed")]   = traj_prop
        results[(tau, "SGD")]        = traj_sgd
        results[(tau, "Batch-only")] = traj_batch

        # 打印最终批次的均值
        final_prop  = traj_prop[:, -1].mean()
        final_sgd   = traj_sgd[:, -1].mean()
        final_batch = traj_batch[:, -1].mean()
        print(f"  τ={tau:.2f}  最终RMSE → Proposed={final_prop:.4f}  "
              f"SGD={final_sgd:.4f}  Batch-only={final_batch:.4f}")

    return results, b_total, nb


# ════════════════════════════════════════════════════════════════
#  §6  实验三：高维惩罚估计
#      核心：新方法（Penalized Online）vs 全数据 SCAD vs 全数据 LASSO
#      在不同维数 p 和稀疏度 s 下的变量选择与 RMSE 表现
# ════════════════════════════════════════════════════════════════

def exp3_penalized(tau=0.5,
                    configs=((20, 5), (40, 8), (60, 10)),
                    b=5, nb=200,
                    n_rep=120, seed=2):
    """
    configs: [(p, s), ...] — 不同 (维数, 真实非零数) 组合
    """
    print("\n" + "═"*62)
    print("  实验三：高维惩罚可更新估计 vs 全数据 SCAD / LASSO")
    print("═"*62)

    rng = np.random.default_rng(seed)
    lam_grid = np.array([0.05, 0.09, 0.14, 0.20, 0.28, 0.40, 0.55])
    lam_grid_full = np.array([0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.22])

    records = []

    for (p, s) in configs:
        beta0 = np.zeros(p)
        beta0[:s] = np.linspace(2.0, 0.4, s)
        active_set = set(range(s))
        N = nb * b

        metrics = {m: {"exact": [], "rmse_act": [], "rmse_inact": []}
                   for m in ("PenOnline", "FullSCAD", "FullLASSO")}

        for rep in range(n_rep):
            X_all, y_all = make_data(N, p, beta0, rng=rng)

            # ── Penalized Online ────────────────────────────
            X0, y0 = X_all[:nb], y_all[:nb]
            Nb_cum, nb_prev = nb, 0
            # 初始化：第一批
            best_bic, best_beta, best_lam = np.inf, None, lam_grid[0]
            for lam in lam_grid:
                bt, _, _ = penalized_online(X0, y0, tau,
                                             np.zeros(p), np.zeros((p, p)),
                                             np.zeros(p), nb, 0, lam)
                bic = bic_online(X0, y0, tau, bt, np.zeros(p),
                                  np.zeros((p, p)), np.zeros(p), nb, 0)
                if bic < best_bic:
                    best_bic, best_beta, best_lam = bic, bt, lam

            beta_pen = best_beta
            r0 = y0 - X0 @ beta_pen
            w0 = np.clip(omega(r0, tau), 1e-12, 1.)
            Jbar = X0.T @ np.diag(w0) @ X0
            zeta = scad_deriv(beta_pen, best_lam) * np.sign(beta_pen)

            for j in range(1, b):
                Xb, yb = X_all[j*nb:(j+1)*nb], y_all[j*nb:(j+1)*nb]
                Nb_cum += nb
                best_bic, best_beta_j, best_lam_j = np.inf, None, lam_grid[0]
                for lam in lam_grid:
                    bt, _, _ = penalized_online(Xb, yb, tau,
                                                 beta_pen, Jbar, zeta,
                                                 Nb_cum, nb_prev, lam)
                    bic = bic_online(Xb, yb, tau, bt, beta_pen,
                                      Jbar, zeta, Nb_cum, nb_prev)
                    if bic < best_bic:
                        best_bic, best_beta_j, best_lam_j = bic, bt, lam
                rb = yb - Xb @ best_beta_j
                wb = np.clip(omega(rb, tau), 1e-12, 1.)
                Jbar = Jbar + Xb.T @ np.diag(wb) @ Xb
                zeta = scad_deriv(best_beta_j, best_lam_j) * np.sign(best_beta_j)
                nb_prev = Nb_cum
                beta_pen = best_beta_j

            # ── Full SCAD ────────────────────────────────────
            beta_fscad, _ = bic_full(X_all, y_all, tau, lam_grid_full, lam_grid_full)

            # ── Full LASSO ───────────────────────────────────
            best_bic_l, best_beta_l = np.inf, None
            for lam in lam_grid_full:
                bl = penalized_full(X_all, y_all, tau, lam, "lasso")
                r = y_all - X_all @ bl
                obj = max(np.mean(als_loss(r, tau)), 1e-300)
                df = np.sum(np.abs(bl) > 1e-6)
                bic = np.log(obj) + df * np.log(N) / N
                if bic < best_bic_l:
                    best_bic_l, best_beta_l = bic, bl
            beta_flasso = best_beta_l

            # ── 评估 ─────────────────────────────────────────
            for name, beta_hat in [("PenOnline", beta_pen),
                                    ("FullSCAD", beta_fscad),
                                    ("FullLASSO", beta_flasso)]:
                est = set(np.where(np.abs(beta_hat) > 1e-6)[0])
                tp = len(est & active_set); fp = len(est - active_set)
                exact = 1 if (tp == s and fp == 0) else 0
                metrics[name]["exact"].append(exact)
                metrics[name]["rmse_act"].append(
                    np.linalg.norm(beta_hat[:s] - beta0[:s]))
                metrics[name]["rmse_inact"].append(
                    np.linalg.norm(beta_hat[s:]))

        row = {"p": p, "s": s, "N": N}
        for name in ("PenOnline", "FullSCAD", "FullLASSO"):
            m = metrics[name]
            row[f"ExactRate_{name}"] = np.mean(m["exact"])
            row[f"RMSE_act_{name}"]  = np.mean(m["rmse_act"])
            row[f"RMSE_inact_{name}"]= np.mean(m["rmse_inact"])

        records.append(row)
        print(f"  p={p:3d} s={s:3d} N={N:5d} | "
              f"ExactRate — PenOnline={row['ExactRate_PenOnline']:.3f}  "
              f"FullSCAD={row['ExactRate_FullSCAD']:.3f}  "
              f"FullLASSO={row['ExactRate_FullLASSO']:.3f} | "
              f"RMSE_act — PenOnline={row['RMSE_act_PenOnline']:.3f}  "
              f"FullSCAD={row['RMSE_act_FullSCAD']:.3f}")

    return pd.DataFrame(records)


# ════════════════════════════════════════════════════════════════
#  §7  实验四：异方差鲁棒性
#      同方差 vs 异方差 DGP 下三种方法的 RMSE 与 τ 路径
# ════════════════════════════════════════════════════════════════

def exp4_heteroskedasticity(tau_list=np.linspace(0.1, 0.9, 9),
                              b=10, nb=100, n_rep=200, p=4, seed=3):
    """
    比较三种方法在两种 DGP 下，不同 τ 处的 RMSE：
    · DGP-homo: ε ~ N(0, 1)
    · DGP-hetero: ε ~ N(0, (1 + 0.8|x₁|)²)
    方法：Proposed / SGD / Batch-only
    """
    print("\n" + "═"*62)
    print("  实验四：异方差鲁棒性")
    print("═"*62)

    rng = np.random.default_rng(seed)
    beta0 = np.array([1.5, -1.0, 0.8, -0.5])

    records = []
    for hetero in (False, True):
        dgp_name = "Hetero" if hetero else "Homo"
        for tau in tau_list:
            rmse_prop, rmse_sgd, rmse_batch = [], [], []
            for _ in range(n_rep):
                X_all, y_all = make_data(nb * b, p, beta0,
                                          hetero=hetero, rng=rng)
                # Proposed
                beta_p, Jbar = irls_full(X_all[:nb], y_all[:nb], tau)
                beta_s = irls_batch_only(X_all[:nb], y_all[:nb], tau)
                beta_b = irls_batch_only(X_all[:nb], y_all[:nb], tau)
                Nb_cum = nb
                for j in range(1, b):
                    Xs, ys = X_all[j*nb:(j+1)*nb], y_all[j*nb:(j+1)*nb]
                    Nb_cum += nb
                    beta_p, Jb = irls_online(Xs, ys, tau, beta_p, Jbar)
                    Jbar = Jbar + Jb
                    beta_s = sgd_online(Xs, ys, tau, beta_s,
                                         lr=2.0, nb_cum=Nb_cum)
                    beta_b = irls_batch_only(Xs, ys, tau)

                rmse_prop.append(np.linalg.norm(beta_p - beta0))
                rmse_sgd.append(np.linalg.norm(beta_s - beta0))
                rmse_batch.append(np.linalg.norm(beta_b - beta0))

            records.append({
                "DGP": dgp_name, "tau": tau,
                "RMSE_Proposed": np.mean(rmse_prop),
                "RMSE_SGD": np.mean(rmse_sgd),
                "RMSE_Batch": np.mean(rmse_batch),
            })
            print(f"  [{dgp_name}] τ={tau:.2f} | "
                  f"Proposed={np.mean(rmse_prop):.4f}  "
                  f"SGD={np.mean(rmse_sgd):.4f}  "
                  f"Batch={np.mean(rmse_batch):.4f}")

    return pd.DataFrame(records)


# ════════════════════════════════════════════════════════════════
#  §8  绘图
# ════════════════════════════════════════════════════════════════

def plot_exp1(df_a, df_b, save="fig1_online_vs_full.pdf"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    plt.subplots_adjust(wspace=0.32)
    tau_list = df_a["tau"].unique()

    # ── 左：固定 N 改批次数，RelEff vs b ──
    ax = axes[0]
    for i, tau in enumerate(tau_list):
        sub = df_a[df_a["tau"] == tau]
        ax.plot(sub["b"], sub["RelEff"], color=C[i], marker=M[i],
                label=f"τ={tau:.2f}")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("批次数 b（总样本量 N=1000 固定）")
    ax.set_ylabel("RMSE(Online) / RMSE(Full)")
    ax.set_title("相对效率 vs 批次数")
    ax.legend(framealpha=0.4)
    ax.set_ylim(0.95, 1.15)

    # ── 中：固定 N 改批次数，各自 RMSE（绝对值）──
    ax = axes[1]
    for i, tau in enumerate(tau_list):
        sub = df_a[df_a["tau"] == tau]
        ax.plot(sub["b"], sub["RMSE_online"], color=C[i], marker=M[i],
                label=f"Online τ={tau:.2f}")
        ax.plot(sub["b"], sub["RMSE_full"], color=C[i], ls=":", alpha=0.6)
    ax.set_xlabel("批次数 b（总样本量 N=1000 固定）")
    ax.set_ylabel("RMSE vs 真值 β₀")
    ax.set_title("RMSE 绝对值（虚线=全数据）")
    ax.legend(framealpha=0.4, fontsize=7.5)

    # ── 右：固定批次 b=10，改批量，RelEff vs n_b ──
    ax = axes[2]
    for i, tau in enumerate(tau_list):
        sub = df_b[df_b["tau"] == tau]
        ax.plot(sub["n_b"], sub["RelEff"], color=C[i], marker=M[i],
                label=f"τ={tau:.2f}")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("批量大小 n_b（批次数 b=10 固定）")
    ax.set_ylabel("RMSE(Online) / RMSE(Full)")
    ax.set_title("相对效率 vs 批量大小")
    ax.legend(framealpha=0.4)
    ax.set_ylim(0.95, 1.15)

    fig.suptitle("实验一：可更新估计 vs 全数据估计", fontsize=11, y=1.02)
    plt.savefig(save, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save}")


def plot_exp2(results, b_total, nb, tau_list=(0.25, 0.50, 0.75),
              save="fig2_vs_baselines.pdf"):
    fig, axes = plt.subplots(1, len(tau_list), figsize=(13, 4.2), sharey=False)
    plt.subplots_adjust(wspace=0.3)
    x = np.arange(1, b_total + 1) * nb

    method_style = {
        "Proposed":   dict(color=C[0], ls="-",  label="Proposed"),
        "SGD":        dict(color=C[1], ls="--", label="SGD（批次级）"),
        "Batch-only": dict(color=C[2], ls=":",  label="Batch-only"),
    }

    for ax, tau in zip(axes, tau_list):
        for method, sty in method_style.items():
            traj = results[(tau, method)]   # (n_rep, b_total)
            mu   = traj.mean(axis=0)
            sd   = traj.std(axis=0)
            ax.plot(x, mu, **sty)
            ax.fill_between(x, mu - sd, mu + sd,
                             color=sty["color"], alpha=0.12)
        ax.set_xlabel("累积样本量")
        ax.set_ylabel("RMSE vs 真值 β₀")
        ax.set_title(f"τ = {tau:.2f}")
        ax.legend(framealpha=0.4)

    fig.suptitle("实验二：与在线基线方法的比较（实线±1σ带）", fontsize=11, y=1.02)
    plt.savefig(save, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save}")


def plot_exp3(df, save="fig3_penalized.pdf"):
    configs = list(zip(df["p"], df["s"]))
    x = np.arange(len(configs))
    labels = [f"p={p}\ns={s}" for p, s in configs]
    methods = [("PenOnline", "Proposed Online", C[0]),
               ("FullSCAD",  "Full SCAD",       C[1]),
               ("FullLASSO", "Full LASSO",      C[3])]
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    plt.subplots_adjust(wspace=0.35)

    # ── 左：正确选择率 ──
    ax = axes[0]
    for k, (key, lab, col) in enumerate(methods):
        ax.bar(x + (k - 1) * width, df[f"ExactRate_{key}"],
               width, label=lab, color=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("完全正确选择率")
    ax.set_title("变量选择一致性")
    ax.set_ylim(0, 1.1)
    ax.legend(framealpha=0.4)

    # ── 中：活跃变量 RMSE ──
    ax = axes[1]
    for k, (key, lab, col) in enumerate(methods):
        ax.bar(x + (k - 1) * width, df[f"RMSE_act_{key}"],
               width, label=lab, color=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE（活跃变量）")
    ax.set_title("Oracle 估计精度")
    ax.legend(framealpha=0.4)

    # ── 右：非活跃变量 RMSE（稀疏性） ──
    ax = axes[2]
    for k, (key, lab, col) in enumerate(methods):
        ax.bar(x + (k - 1) * width, df[f"RMSE_inact_{key}"],
               width, label=lab, color=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE（非活跃变量）")
    ax.set_title("稀疏性：非活跃变量压零效果")
    ax.legend(framealpha=0.4)

    fig.suptitle("实验三：高维惩罚可更新估计 vs 全数据 SCAD / LASSO（τ=0.5）",
                 fontsize=11, y=1.02)
    plt.savefig(save, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save}")


def plot_exp4(df, save="fig4_hetero.pdf"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    plt.subplots_adjust(wspace=0.32)
    method_style = {
        "Proposed": dict(color=C[0], marker="o", ls="-",  label="Proposed"),
        "SGD":      dict(color=C[1], marker="s", ls="--", label="SGD"),
        "Batch":    dict(color=C[2], marker="^", ls=":",  label="Batch-only"),
    }

    for ax, dgp in zip(axes, ("Homo", "Hetero")):
        sub = df[df["DGP"] == dgp]
        ax.plot(sub["tau"], sub["RMSE_Proposed"], **method_style["Proposed"])
        ax.plot(sub["tau"], sub["RMSE_SGD"],      **method_style["SGD"])
        ax.plot(sub["tau"], sub["RMSE_Batch"],    **method_style["Batch"])
        ax.set_xlabel("期望分位水平 τ")
        ax.set_ylabel("RMSE vs 真值 β₀")
        ax.set_title(f"DGP: {'同方差' if dgp=='Homo' else '异方差'}")
        ax.legend(framealpha=0.4)

    fig.suptitle("实验四：异方差鲁棒性 —— τ 路径上的 RMSE", fontsize=11, y=1.02)
    plt.savefig(save, bbox_inches="tight")
    plt.close()
    print(f"  [saved] {save}")


# ════════════════════════════════════════════════════════════════
#  §9  主程序
# ════════════════════════════════════════════════════════════════

def main():
    print("╔══════════════════════════════════════════════════════════╗")
    print("║  第五章 数值实验（方法对比版）                           ║")
    print("╚══════════════════════════════════════════════════════════╝")

    # ── 实验一 ──────────────────────────────────────────────
    df1a, df1b = exp1_online_vs_full(
        tau_list=(0.25, 0.50, 0.75), n_rep=250, p=5, seed=0)

    # ── 实验二 ──────────────────────────────────────────────
    res2, b_total, nb = exp2_vs_baselines(
        tau_list=(0.25, 0.50, 0.75),
        b_total=20, nb=100, n_rep=200, p=5, seed=1)

    # ── 实验三 ──────────────────────────────────────────────
    df3 = exp3_penalized(
        tau=0.5,
        configs=((20, 5), (40, 8), (60, 10)),
        b=5, nb=200, n_rep=100, seed=2)

    # ── 实验四 ──────────────────────────────────────────────
    df4 = exp4_heteroskedasticity(
        tau_list=np.linspace(0.1, 0.9, 9),
        b=10, nb=100, n_rep=200, p=4, seed=3)

    # ── 汇总打印 ─────────────────────────────────────────────
    print("\n" + "═"*62)
    print("  汇总结果")
    print("═"*62)
    print("\n▶ 实验一（τ=0.5，固定 N=1000，改批次数）：")
    print(df1a[df1a["tau"] == 0.5][
        ["b", "N", "RMSE_online", "RMSE_full", "RelEff"]
    ].to_string(index=False))

    print("\n▶ 实验二（最终批次 RMSE，τ=0.5）：")
    for method in ("Proposed", "SGD", "Batch-only"):
        final = res2[(0.5, method)][:, -1].mean()
        print(f"   {method:12s}: {final:.4f}")

    print("\n▶ 实验三（高维惩罚，变量选择正确率）：")
    print(df3[["p", "s", "N",
               "ExactRate_PenOnline", "ExactRate_FullSCAD",
               "RMSE_act_PenOnline", "RMSE_act_FullSCAD"]
    ].to_string(index=False))

    print("\n▶ 实验四（异方差，τ=0.5 处 RMSE）：")
    for dgp in ("Homo", "Hetero"):
        sub = df4[(df4["DGP"] == dgp) & (df4["tau"].round(2) == 0.5)]
        if not sub.empty:
            row = sub.iloc[0]
            print(f"   [{dgp}] Proposed={row['RMSE_Proposed']:.4f}  "
                  f"SGD={row['RMSE_SGD']:.4f}  "
                  f"Batch={row['RMSE_Batch']:.4f}")

    # ── 保存 CSV ─────────────────────────────────────────────
    df1a.to_csv("exp1a_results.csv", index=False, encoding="utf-8-sig")
    df1b.to_csv("exp1b_results.csv", index=False, encoding="utf-8-sig")
    df3.to_csv("exp3_penalized_results.csv", index=False, encoding="utf-8-sig")
    df4.to_csv("exp4_hetero_results.csv", index=False, encoding="utf-8-sig")

    # ── 绘图 ─────────────────────────────────────────────────
    print("\n  生成图表...")
    plot_exp1(df1a, df1b)
    plot_exp2(res2, b_total, nb)
    plot_exp3(df3)
    plot_exp4(df4)

    print("\n✓ 全部完成。")


if __name__ == "__main__":
    main()
