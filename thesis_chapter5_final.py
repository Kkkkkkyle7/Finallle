from __future__ import annotations

"""
第五章最终代码（模拟实验 + FI-2010 实证）

功能概览
--------
1. 模拟实验
   - Exp1: 可更新估计 vs 全数据估计（固定总样本量改批次数 / 固定批次数改批量）
   - Exp2: 与在线基线比较（Proposed / SGD / Batch-only）
   - Exp3: 高维惩罚（Penalized Online / Full SCAD / Full LASSO）
   - Exp4: 异方差鲁棒性
2. FI-2010 实证
   - 官方目录结构读取（Auction/NoAuction, Zscore/MinMax, CF_1~CF_9）
   - 连续型中间价变动目标构造
   - 无惩罚：F-ER vs R-ER
   - 惩罚：F-PER vs R-PER（支持固定 lambda 或基于 BIC 的 lambda 选择）
3. 输出
   - 控制台 JSON 摘要
   - CSV 结果文件
   - PDF 图表文件（模拟实验）

依赖
----
numpy, pandas, matplotlib
"""

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

plt.rcParams['font.sans-serif']=['STHeiti']
plt.rcParams['axes.unicode_minus']=False


# =========================
# 0. 绘图与排版设置
# =========================
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 160,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.8,
    "lines.markersize": 5,
})

C = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
M = ["o", "s", "^", "D", "v", "P"]

# =========================
# 1. 基础工具函数
# =========================
def omega(r: np.ndarray, tau: float) -> np.ndarray:
    return np.where(r >= 0.0, tau, 1.0 - tau)


def psi(r: np.ndarray, tau: float) -> np.ndarray:
    return omega(r, tau) * r


def als_loss_vec(r: np.ndarray, tau: float) -> np.ndarray:
    return 0.5 * omega(r, tau) * (r ** 2)


def expectile_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    return float(np.mean(als_loss_vec(y_true - y_pred, tau)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def soft_threshold(z: float, lam: float) -> float:
    if z > lam:
        return z - lam
    if z < -lam:
        return z + lam
    return 0.0


def scad_deriv(t: np.ndarray, lam: float, a: float = 3.7) -> np.ndarray:
    t = np.abs(np.asarray(t, dtype=float))
    out = np.zeros_like(t)
    mask1 = t <= lam
    mask2 = (t > lam) & (t <= a * lam)
    out[mask1] = lam
    out[mask2] = (a * lam - t[mask2]) / (a - 1.0)
    return out


def xtwx(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    return X.T @ (X * w[:, None])


def summarize_numeric_records(records: List[Dict[str, object]]) -> Dict[str, object]:
    if not records:
        return {}
    numeric_keys = [
        k for k, v in records[0].items()
        if isinstance(v, (int, float, np.integer, np.floating))
    ]
    out: Dict[str, object] = {}
    for k in numeric_keys:
        vals = np.array([float(r[k]) for r in records], dtype=float)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


# =========================
# 2. 无惩罚求解器
# =========================
def irls_full(
    X: np.ndarray,
    y: np.ndarray,
    tau: float,
    max_iter: int = 500,
    tol: float = 1e-9,
    kappa: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """全数据期望分位回归 IRLS。"""
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    for _ in range(max_iter):
        r = y - X @ beta
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        A = xtwx(X, w) + kappa * np.eye(p)
        b = X.T @ (w * y)
        beta_new = np.linalg.solve(A, b)
        rel = np.linalg.norm(beta_new - beta) / max(1.0, np.linalg.norm(beta))
        beta = beta_new
        if rel < tol:
            break

    r = y - X @ beta
    w = np.clip(omega(r, tau), 1e-12, 1.0)
    J = xtwx(X, w)
    return beta, J


def irls_online(
    Xb: np.ndarray,
    yb: np.ndarray,
    tau: float,
    beta_prev: np.ndarray,
    J_bar: np.ndarray,
    max_iter: int = 200,
    tol: float = 1e-9,
    kappa: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """第三章对应：可更新 IRLS。"""
    p = Xb.shape[1]
    beta = beta_prev.copy()

    for _ in range(max_iter):
        r = yb - Xb @ beta
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        A = J_bar + xtwx(Xb, w) + kappa * np.eye(p)
        c = J_bar @ beta_prev + Xb.T @ (w * yb)
        beta_new = np.linalg.solve(A, c)
        rel = np.linalg.norm(beta_new - beta) / max(1.0, np.linalg.norm(beta))
        beta = beta_new
        if rel < tol:
            break

    r = yb - Xb @ beta
    w = np.clip(omega(r, tau), 1e-12, 1.0)
    Jb = xtwx(Xb, w)
    return beta, Jb


def sgd_online(
    Xb: np.ndarray,
    yb: np.ndarray,
    tau: float,
    beta_prev: np.ndarray,
    lr: float = 2.0,
    nb_cum: int = 1,
) -> np.ndarray:
    """批次级 SGD 基线。"""
    step = lr / np.sqrt(max(1, nb_cum))
    r = yb - Xb @ beta_prev
    grad = -(Xb.T @ psi(r, tau)) / len(yb)
    return beta_prev - step * grad


def irls_batch_only(
    Xb: np.ndarray,
    yb: np.ndarray,
    tau: float,
    max_iter: int = 200,
    tol: float = 1e-9,
    kappa: float = 1e-8,
) -> np.ndarray:
    """仅用当前批次估计，作为 naive 基线。"""
    beta, _ = irls_full(Xb, yb, tau=tau, max_iter=max_iter, tol=tol, kappa=kappa)
    return beta


# =========================
# 3. 惩罚求解器（SCAD / LASSO）
# =========================
def solve_weighted_lasso_qp(
    A: np.ndarray,
    c: np.ndarray,
    l1_weights: np.ndarray,
    beta_init: Optional[np.ndarray] = None,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> np.ndarray:
    """
    求解：min 0.5 β^T A β - c^T β + sum_k l1_weights[k] |β_k|
    使用坐标下降。
    """
    p = len(c)
    beta = np.zeros(p) if beta_init is None else beta_init.copy()

    for _ in range(max_iter):
        beta_old = beta.copy()
        for k in range(p):
            z = c[k] - (A[k, :] @ beta - A[k, k] * beta[k])
            beta[k] = soft_threshold(z, l1_weights[k]) / max(A[k, k], 1e-12)
        rel = np.linalg.norm(beta - beta_old) / max(1.0, np.linalg.norm(beta_old))
        if rel < tol:
            break
    return beta


def penalized_full(
    X: np.ndarray,
    y: np.ndarray,
    tau: float,
    lam: float,
    penalty: str = "scad",
    max_outer: int = 20,
    max_cd: int = 500,
    tol: float = 1e-8,
    kappa: float = 1e-8,
    a: float = 3.7,
) -> np.ndarray:
    """全数据 SCAD / LASSO 期望分位回归（LLA + 坐标下降）。"""
    n, p = X.shape
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)

    for _ in range(max_outer):
        beta_old = beta.copy()
        r = y - X @ beta_old
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        A = xtwx(X, w) / n + kappa * np.eye(p)
        c = X.T @ (w * y) / n

        if penalty.lower() == "scad":
            l1_weights = scad_deriv(beta_old, lam, a=a)
        elif penalty.lower() == "lasso":
            l1_weights = np.full(p, lam)
        else:
            raise ValueError("penalty must be 'scad' or 'lasso'.")

        beta = solve_weighted_lasso_qp(A, c, l1_weights, beta_init=beta_old, tol=tol, max_iter=max_cd)
        rel = np.linalg.norm(beta - beta_old) / max(1.0, np.linalg.norm(beta_old))
        if rel < tol:
            break
    return beta


def penalized_online(
    Xb: np.ndarray,
    yb: np.ndarray,
    tau: float,
    beta_prev: np.ndarray,
    J_bar: np.ndarray,
    zeta_prev: np.ndarray,
    nb_prev: int,
    lam: float,
    max_outer: int = 15,
    max_cd: int = 400,
    tol: float = 1e-8,
    kappa: float = 1e-8,
    a: float = 3.7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    第四章对应：SCAD 惩罚可更新估计。
    目标函数等价于代理二次项 + 当前批次损失 + 历史惩罚导数修正。
    """
    nb, p = Xb.shape
    N = nb_prev + nb
    beta = beta_prev.copy()

    for _ in range(max_outer):
        beta_old = beta.copy()
        r = yb - Xb @ beta_old
        w = np.clip(omega(r, tau), 1e-12, 1.0)

        A = (J_bar + xtwx(Xb, w)) / N + kappa * np.eye(p)
        c = (J_bar @ beta_prev + Xb.T @ (w * yb)) / N + (nb_prev / N) * zeta_prev
        l1_weights = scad_deriv(beta_old, lam, a=a)
        beta = solve_weighted_lasso_qp(A, c, l1_weights, beta_init=beta_old, tol=tol, max_iter=max_cd)
        rel = np.linalg.norm(beta - beta_old) / max(1.0, np.linalg.norm(beta_old))
        if rel < tol:
            break

    r = yb - Xb @ beta
    w = np.clip(omega(r, tau), 1e-12, 1.0)
    Jb = xtwx(Xb, w)
    zeta = scad_deriv(beta, lam, a=a) * np.sign(beta)
    return beta, Jb, zeta


def bic_full(X: np.ndarray, y: np.ndarray, tau: float, lam_grid: Sequence[float], penalty: str = "scad") -> Tuple[np.ndarray, float]:
    n = len(y)
    best_beta = None
    best_lam = float(lam_grid[0])
    best_bic = np.inf
    for lam in lam_grid:
        beta = penalized_full(X, y, tau=tau, lam=float(lam), penalty=penalty)
        obj = max(np.mean(als_loss_vec(y - X @ beta, tau)), 1e-300)
        df = int(np.sum(np.abs(beta) > 1e-6))
        bic = np.log(obj) + df * np.log(n) / n
        if bic < best_bic:
            best_bic, best_beta, best_lam = bic, beta, float(lam)
    return best_beta, best_lam


def bic_online(
    Xb: np.ndarray,
    yb: np.ndarray,
    tau: float,
    beta_hat: np.ndarray,
    beta_prev: np.ndarray,
    J_bar: np.ndarray,
    zeta_prev: np.ndarray,
    nb_prev: int,
) -> float:
    nb = len(yb)
    N = nb_prev + nb
    r = yb - Xb @ beta_hat
    loss = np.sum(als_loss_vec(r, tau))
    delta = beta_hat - beta_prev
    obj = max((0.5 * delta @ J_bar @ delta + loss - nb_prev * (zeta_prev @ delta)) / N, 1e-300)
    df = int(np.sum(np.abs(beta_hat) > 1e-6))
    return float(np.log(obj) + df * np.log(N) / N)


def fit_penalized_online_with_bic(
    batches: List[Tuple[np.ndarray, np.ndarray]],
    tau: float,
    lam_grid: Sequence[float],
    max_outer: int = 15,
    max_cd: int = 400,
    tol: float = 1e-8,
    kappa: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
    """按批次递推，并在每一步用在线 BIC 选 λ。"""
    X0, y0 = batches[0]
    p = X0.shape[1]
    zero_beta = np.zeros(p)
    zero_J = np.zeros((p, p))
    zero_z = np.zeros(p)

    best_beta = None
    best_lam = float(lam_grid[0])
    best_bic = np.inf
    for lam in lam_grid:
        beta, _, _ = penalized_online(
            X0, y0, tau=tau,
            beta_prev=zero_beta, J_bar=zero_J, zeta_prev=zero_z,
            nb_prev=0, lam=float(lam),
            max_outer=max_outer, max_cd=max_cd, tol=tol, kappa=kappa,
        )
        bic = bic_online(X0, y0, tau, beta, zero_beta, zero_J, zero_z, nb_prev=0)
        if bic < best_bic:
            best_bic, best_beta, best_lam = bic, beta, float(lam)

    beta = best_beta
    r = y0 - X0 @ beta
    w = np.clip(omega(r, tau), 1e-12, 1.0)
    Jbar = xtwx(X0, w)
    zeta = scad_deriv(beta, best_lam) * np.sign(beta)
    lam_path = [best_lam]
    nb_prev = len(y0)

    for Xb, yb in batches[1:]:
        best_beta = None
        best_lam = float(lam_grid[0])
        best_bic = np.inf
        for lam in lam_grid:
            beta_cand, _, _ = penalized_online(
                Xb, yb, tau=tau,
                beta_prev=beta, J_bar=Jbar, zeta_prev=zeta,
                nb_prev=nb_prev, lam=float(lam),
                max_outer=max_outer, max_cd=max_cd, tol=tol, kappa=kappa,
            )
            bic = bic_online(Xb, yb, tau, beta_cand, beta, Jbar, zeta, nb_prev=nb_prev)
            if bic < best_bic:
                best_bic, best_beta, best_lam = bic, beta_cand, float(lam)

        beta = best_beta
        r = yb - Xb @ beta
        w = np.clip(omega(r, tau), 1e-12, 1.0)
        Jbar = Jbar + xtwx(Xb, w)
        zeta = scad_deriv(beta, best_lam) * np.sign(beta)
        lam_path.append(best_lam)
        nb_prev += len(yb)

    return beta, Jbar, zeta, lam_path


# =========================
# 4. 数据生成
# =========================
def make_data(n: int, p: int, beta0: np.ndarray, hetero: bool = True, rng: Optional[np.random.Generator] = None) -> Tuple[np.ndarray, np.ndarray]:
    if rng is None:
        rng = np.random.default_rng()
    X = rng.standard_normal((n, p))
    sigma = (1.0 + 0.5 * np.abs(X[:, 0])) if hetero else np.ones(n)
    y = X @ beta0 + rng.normal(0.0, sigma)
    return X, y


def make_stream_batches(X: np.ndarray, y: np.ndarray, nb: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    batches: List[Tuple[np.ndarray, np.ndarray]] = []
    n = len(y)
    for start in range(0, n, nb):
        end = min(start + nb, n)
        batches.append((X[start:end], y[start:end]))
    return batches


def lowdim_beta(p: int = 8) -> np.ndarray:
    beta = np.zeros(p)
    beta[:4] = np.array([1.2, -1.0, 0.8, 0.5])
    return beta


def highdim_beta(p: int = 100) -> np.ndarray:
    beta = np.zeros(p)
    beta[:8] = np.array([1.5, -1.2, 1.0, -0.8, 0.8, -0.6, 0.5, -0.4])
    return beta


def toeplitz_cov(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    return rho ** np.abs(np.subtract.outer(idx, idx))


def generate_expectile_zero_error(n: int, tau: float, rng: np.random.Generator, q: float = 0.7, b: float = 1.0) -> np.ndarray:
    a = ((1.0 - tau) * (1.0 - q) / (tau * q)) * b
    u = rng.random(n)
    return np.where(u < q, a, -b)


def generate_gaussian_design(n: int, p: int, rho: float, rng: np.random.Generator) -> np.ndarray:
    Sigma = toeplitz_cov(p, rho)
    return rng.multivariate_normal(np.zeros(p), Sigma, size=n)


def lowdim_sigma(X: np.ndarray) -> np.ndarray:
    return 0.6 + 0.3 * np.abs(X[:, 0]) + 0.2 * np.abs(X[:, 1])


def highdim_sigma(X: np.ndarray) -> np.ndarray:
    return 0.8 + 0.2 * np.abs(X[:, 0]) + 0.15 * np.abs(X[:, 1])


def generate_stream_data(
    total_batches: int,
    batch_size: int,
    p: int,
    tau: float,
    rho: float,
    beta0: np.ndarray,
    sigma_fn,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    batches: List[Tuple[np.ndarray, np.ndarray]] = []
    for _ in range(total_batches):
        X = generate_gaussian_design(batch_size, p, rho, rng)
        sigma = sigma_fn(X)
        eps = generate_expectile_zero_error(batch_size, tau, rng)
        y = X @ beta0 + sigma * eps
        batches.append((X, y))
    return batches


def stack_batches(batches: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    X = np.vstack([x for x, _ in batches])
    y = np.concatenate([yy for _, yy in batches])
    return X, y


# =========================
# 5. 模拟实验
# =========================
def exp1_online_vs_full(
    tau_list: Sequence[float] = (0.25, 0.50, 0.75),
    n_rep: int = 300,
    p: int = 5,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    beta0 = np.array([1.5, -1.0, 0.8, -0.5, 0.3])
    N_fixed, b_fixed = 1000, 10

    records_a = []
    for tau in tau_list:
        for b in [2, 5, 10, 20, 50]:
            nb = N_fixed // b
            rmse_o, rmse_f = [], []
            for _ in range(n_rep):
                X_all, y_all = make_data(nb * b, p, beta0, rng=rng)
                beta_f, _ = irls_full(X_all, y_all, tau)
                batches = make_stream_batches(X_all, y_all, nb)
                beta_o, Jbar = irls_full(batches[0][0], batches[0][1], tau)
                for Xb, yb in batches[1:]:
                    beta_o, Jb = irls_online(Xb, yb, tau, beta_o, Jbar)
                    Jbar = Jbar + Jb
                rmse_o.append(np.linalg.norm(beta_o - beta0))
                rmse_f.append(np.linalg.norm(beta_f - beta0))
            records_a.append({
                "tau": float(tau), "b": int(b), "N": int(nb * b),
                "RMSE_online": float(np.mean(rmse_o)),
                "RMSE_full": float(np.mean(rmse_f)),
                "RelEff": float(np.mean(rmse_o) / np.mean(rmse_f)),
            })

    records_b = []
    for tau in tau_list:
        for nb in [30, 60, 100, 200, 500]:
            N = nb * b_fixed
            rmse_o, rmse_f = [], []
            for _ in range(n_rep):
                X_all, y_all = make_data(N, p, beta0, rng=rng)
                beta_f, _ = irls_full(X_all, y_all, tau)
                batches = make_stream_batches(X_all, y_all, nb)
                beta_o, Jbar = irls_full(batches[0][0], batches[0][1], tau)
                for Xb, yb in batches[1:]:
                    beta_o, Jb = irls_online(Xb, yb, tau, beta_o, Jbar)
                    Jbar = Jbar + Jb
                rmse_o.append(np.linalg.norm(beta_o - beta0))
                rmse_f.append(np.linalg.norm(beta_f - beta0))
            records_b.append({
                "tau": float(tau), "b": int(b_fixed), "N": int(N), "n_b": int(nb),
                "RMSE_online": float(np.mean(rmse_o)),
                "RMSE_full": float(np.mean(rmse_f)),
                "RelEff": float(np.mean(rmse_o) / np.mean(rmse_f)),
            })

    return pd.DataFrame(records_a), pd.DataFrame(records_b)


def exp2_vs_baselines(
    tau_list: Sequence[float] = (0.25, 0.50, 0.75),
    b_total: int = 20,
    nb: int = 100,
    n_rep: int = 200,
    p: int = 5,
    seed: int = 1,
):
    rng = np.random.default_rng(seed)
    beta0 = np.array([1.5, -1.0, 0.8, -0.5, 0.3])
    results = {}

    for tau in tau_list:
        traj_prop = np.zeros((n_rep, b_total))
        traj_sgd = np.zeros((n_rep, b_total))
        traj_batch = np.zeros((n_rep, b_total))

        for rep in range(n_rep):
            X_all, y_all = make_data(nb * b_total, p, beta0, rng=rng)
            batches = make_stream_batches(X_all, y_all, nb)

            X0, y0 = batches[0]
            beta_prop, Jbar = irls_full(X0, y0, tau)
            beta_sgd = irls_batch_only(X0, y0, tau)
            beta_batch = irls_batch_only(X0, y0, tau)
            traj_prop[rep, 0] = np.linalg.norm(beta_prop - beta0)
            traj_sgd[rep, 0] = np.linalg.norm(beta_sgd - beta0)
            traj_batch[rep, 0] = np.linalg.norm(beta_batch - beta0)

            nb_cum = nb
            for j, (Xb, yb) in enumerate(batches[1:], start=1):
                nb_cum += len(yb)
                beta_prop, Jb = irls_online(Xb, yb, tau, beta_prop, Jbar)
                Jbar = Jbar + Jb
                beta_sgd = sgd_online(Xb, yb, tau, beta_sgd, lr=2.0, nb_cum=nb_cum)
                beta_batch = irls_batch_only(Xb, yb, tau)
                traj_prop[rep, j] = np.linalg.norm(beta_prop - beta0)
                traj_sgd[rep, j] = np.linalg.norm(beta_sgd - beta0)
                traj_batch[rep, j] = np.linalg.norm(beta_batch - beta0)

        results[(tau, "Proposed")] = traj_prop
        results[(tau, "SGD")] = traj_sgd
        results[(tau, "Batch-only")] = traj_batch

    return results, b_total, nb


def exp3_penalized(
    tau: float = 0.5,
    configs: Sequence[Tuple[int, int]] = ((20, 5), (40, 8), (60, 10)),
    b: int = 5,
    nb: int = 200,
    n_rep: int = 120,
    seed: int = 2,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    lam_grid_online = np.array([0.05, 0.09, 0.14, 0.20, 0.28, 0.40, 0.55])
    lam_grid_full = np.array([0.01, 0.02, 0.04, 0.07, 0.11, 0.16, 0.22])

    records = []
    for p, s in configs:
        beta0 = np.zeros(p)
        beta0[:s] = np.linspace(2.0, 0.4, s)
        active = set(range(s))
        N = nb * b

        metrics = {m: {"exact": [], "rmse_act": [], "rmse_inact": []} for m in ("PenOnline", "FullSCAD", "FullLASSO")}

        for _ in range(n_rep):
            X_all, y_all = make_data(N, p, beta0, rng=rng)
            batches = make_stream_batches(X_all, y_all, nb)

            beta_pen, _, _, _ = fit_penalized_online_with_bic(batches, tau=tau, lam_grid=lam_grid_online)
            beta_fscad, _ = bic_full(X_all, y_all, tau=tau, lam_grid=lam_grid_full, penalty="scad")
            beta_flasso, _ = bic_full(X_all, y_all, tau=tau, lam_grid=lam_grid_full, penalty="lasso")

            for name, beta_hat in [("PenOnline", beta_pen), ("FullSCAD", beta_fscad), ("FullLASSO", beta_flasso)]:
                est = set(np.where(np.abs(beta_hat) > 1e-6)[0])
                tp = len(est & active)
                fp = len(est - active)
                exact = 1 if (tp == s and fp == 0) else 0
                metrics[name]["exact"].append(exact)
                metrics[name]["rmse_act"].append(float(np.linalg.norm(beta_hat[:s] - beta0[:s])))
                metrics[name]["rmse_inact"].append(float(np.linalg.norm(beta_hat[s:])))

        row = {"p": p, "s": s, "N": N}
        for name in ("PenOnline", "FullSCAD", "FullLASSO"):
            row[f"ExactRate_{name}"] = float(np.mean(metrics[name]["exact"]))
            row[f"RMSE_act_{name}"] = float(np.mean(metrics[name]["rmse_act"]))
            row[f"RMSE_inact_{name}"] = float(np.mean(metrics[name]["rmse_inact"]))
        records.append(row)

    return pd.DataFrame(records)


def exp4_heteroskedasticity(
    tau_list: Sequence[float] = tuple(np.linspace(0.1, 0.9, 9)),
    b: int = 10,
    nb: int = 100,
    n_rep: int = 200,
    p: int = 4,
    seed: int = 3,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    beta0 = np.array([1.5, -1.0, 0.8, -0.5])
    records = []

    for hetero in (False, True):
        dgp_name = "Hetero" if hetero else "Homo"
        for tau in tau_list:
            rmse_prop, rmse_sgd, rmse_batch = [], [], []
            for _ in range(n_rep):
                X_all, y_all = make_data(nb * b, p, beta0, hetero=hetero, rng=rng)
                batches = make_stream_batches(X_all, y_all, nb)
                X0, y0 = batches[0]
                beta_p, Jbar = irls_full(X0, y0, tau)
                beta_s = irls_batch_only(X0, y0, tau)
                beta_b = irls_batch_only(X0, y0, tau)
                nb_cum = nb
                for Xb, yb in batches[1:]:
                    nb_cum += len(yb)
                    beta_p, Jb = irls_online(Xb, yb, tau, beta_p, Jbar)
                    Jbar = Jbar + Jb
                    beta_s = sgd_online(Xb, yb, tau, beta_s, lr=2.0, nb_cum=nb_cum)
                    beta_b = irls_batch_only(Xb, yb, tau)
                rmse_prop.append(np.linalg.norm(beta_p - beta0))
                rmse_sgd.append(np.linalg.norm(beta_s - beta0))
                rmse_batch.append(np.linalg.norm(beta_b - beta0))
            records.append({
                "DGP": dgp_name,
                "tau": float(tau),
                "RMSE_Proposed": float(np.mean(rmse_prop)),
                "RMSE_SGD": float(np.mean(rmse_sgd)),
                "RMSE_Batch": float(np.mean(rmse_batch)),
            })
    return pd.DataFrame(records)


# =========================
# 6. 模拟实验绘图
# =========================
def plot_exp1(df_a: pd.DataFrame, df_b: pd.DataFrame, save: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    plt.subplots_adjust(wspace=0.32)
    tau_list = df_a["tau"].unique()

    ax = axes[0]
    for i, tau in enumerate(tau_list):
        sub = df_a[df_a["tau"] == tau]
        ax.plot(sub["b"], sub["RelEff"], color=C[i], marker=M[i], label=f"τ={tau:.2f}")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("批次数 b（总样本量 N 固定）")
    ax.set_ylabel("RMSE(Online) / RMSE(Full)")
    ax.set_title("相对效率 vs 批次数")
    ax.legend(framealpha=0.4)

    ax = axes[1]
    for i, tau in enumerate(tau_list):
        sub = df_a[df_a["tau"] == tau]
        ax.plot(sub["b"], sub["RMSE_online"], color=C[i], marker=M[i], label=f"Online τ={tau:.2f}")
        ax.plot(sub["b"], sub["RMSE_full"], color=C[i], ls=":", alpha=0.6)
    ax.set_xlabel("批次数 b（总样本量 N 固定）")
    ax.set_ylabel("RMSE vs 真值 β₀")
    ax.set_title("RMSE 绝对值（虚线=全数据）")
    ax.legend(framealpha=0.4, fontsize=7.5)

    ax = axes[2]
    for i, tau in enumerate(tau_list):
        sub = df_b[df_b["tau"] == tau]
        ax.plot(sub["n_b"], sub["RelEff"], color=C[i], marker=M[i], label=f"τ={tau:.2f}")
    ax.axhline(1.0, color="gray", ls="--", lw=1)
    ax.set_xlabel("批量大小 n_b（批次数固定）")
    ax.set_ylabel("RMSE(Online) / RMSE(Full)")
    ax.set_title("相对效率 vs 批量大小")
    ax.legend(framealpha=0.4)

    fig.suptitle("实验一：可更新估计 vs 全数据估计", fontsize=11, y=1.02)
    plt.savefig(save, bbox_inches="tight")
    plt.close()


def plot_exp2(results, b_total: int, nb: int, tau_list: Sequence[float], save: Path) -> None:
    fig, axes = plt.subplots(1, len(tau_list), figsize=(13, 4.2))
    plt.subplots_adjust(wspace=0.3)
    x = np.arange(1, b_total + 1) * nb
    style = {
        "Proposed": dict(color=C[0], ls="-", label="Proposed"),
        "SGD": dict(color=C[1], ls="--", label="SGD"),
        "Batch-only": dict(color=C[2], ls=":", label="Batch-only"),
    }

    for ax, tau in zip(axes, tau_list):
        for method, sty in style.items():
            traj = results[(tau, method)]
            mu = traj.mean(axis=0)
            sd = traj.std(axis=0)
            ax.plot(x, mu, **sty)
            ax.fill_between(x, mu - sd, mu + sd, color=sty["color"], alpha=0.12)
        ax.set_xlabel("累积样本量")
        ax.set_ylabel("RMSE vs 真值 β₀")
        ax.set_title(f"τ = {tau:.2f}")
        ax.legend(framealpha=0.4)

    fig.suptitle("实验二：与在线基线方法的比较", fontsize=11, y=1.02)
    plt.savefig(save, bbox_inches="tight")
    plt.close()


def plot_exp3(df: pd.DataFrame, save: Path) -> None:
    configs = list(zip(df["p"], df["s"]))
    x = np.arange(len(configs))
    labels = [f"p={p}\ns={s}" for p, s in configs]
    methods = [("PenOnline", "Proposed Online", C[0]), ("FullSCAD", "Full SCAD", C[1]), ("FullLASSO", "Full LASSO", C[3])]
    width = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    plt.subplots_adjust(wspace=0.35)
    ax = axes[0]
    for k, (key, lab, col) in enumerate(methods):
        ax.bar(x + (k - 1) * width, df[f"ExactRate_{key}"], width, label=lab, color=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("完全正确选择率"); ax.set_title("变量选择一致性"); ax.legend(framealpha=0.4)

    ax = axes[1]
    for k, (key, lab, col) in enumerate(methods):
        ax.bar(x + (k - 1) * width, df[f"RMSE_act_{key}"], width, label=lab, color=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE（活跃变量）"); ax.set_title("活跃变量估计精度"); ax.legend(framealpha=0.4)

    ax = axes[2]
    for k, (key, lab, col) in enumerate(methods):
        ax.bar(x + (k - 1) * width, df[f"RMSE_inact_{key}"], width, label=lab, color=col, alpha=0.85)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("RMSE（非活跃变量）"); ax.set_title("稀疏性表现"); ax.legend(framealpha=0.4)

    fig.suptitle("实验三：高维惩罚方法比较", fontsize=11, y=1.02)
    plt.savefig(save, bbox_inches="tight")
    plt.close()


def plot_exp4(df: pd.DataFrame, save: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    plt.subplots_adjust(wspace=0.32)
    style = {
        "Proposed": dict(color=C[0], marker="o", ls="-", label="Proposed"),
        "SGD": dict(color=C[1], marker="s", ls="--", label="SGD"),
        "Batch": dict(color=C[2], marker="^", ls=":", label="Batch-only"),
    }
    for ax, dgp in zip(axes, ("Homo", "Hetero")):
        sub = df[df["DGP"] == dgp]
        ax.plot(sub["tau"], sub["RMSE_Proposed"], **style["Proposed"])
        ax.plot(sub["tau"], sub["RMSE_SGD"], **style["SGD"])
        ax.plot(sub["tau"], sub["RMSE_Batch"], **style["Batch"])
        ax.set_xlabel("期望分位水平 τ")
        ax.set_ylabel("RMSE vs 真值 β₀")
        ax.set_title("同方差" if dgp == "Homo" else "异方差")
        ax.legend(framealpha=0.4)
    fig.suptitle("实验四：异方差鲁棒性", fontsize=11, y=1.02)
    plt.savefig(save, bbox_inches="tight")
    plt.close()


# =========================
# 7. FI-2010 官方 benchmark 读取与实证
# =========================
SUPPORTED_SUFFIX = {".txt", ".csv", ".data", ".npy", ".npz"}


def _load_single_matrix(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        arr = data[list(data.keys())[0]]
    elif suffix in {".txt", ".csv", ".data"}:
        try:
            arr = np.loadtxt(path, delimiter=",")
            if arr.ndim == 1:
                arr = np.loadtxt(path)
        except Exception:
            arr = np.loadtxt(path)
    else:
        raise ValueError(f"Unsupported file type: {path}")

    arr = np.asarray(arr, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Loaded array must be 2D, got shape={arr.shape} from {path}")

    # 官方文件常见格式是 [features, samples]，这里统一转成 [samples, features]
    if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 200:
        arr = arr.T
    return arr


def _find_official_fi2010_file(root: Path, market: str, normalization: str, fold: int, is_train: bool) -> Path:
    if normalization.lower() == "zscore":
        norm_token = "ZScore"
    elif normalization.lower() == "minmax":
        norm_token = "MinMax"
    else:
        raise ValueError("normalization must be 'zscore' or 'minmax'.")

    prefix = "Train" if is_train else "Test"
    filename = f"{prefix}_Dst_{market}_{norm_token}_CF_{fold}.txt"
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Cannot find FI-2010 official file: {filename} under {root}")
    return sorted(matches, key=lambda x: len(str(x)))[0]


def load_fi2010_official_split(fi2010_root: str, market: str = "NoAuction", normalization: str = "zscore", fold: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    root = Path(fi2010_root)
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {fi2010_root}")
    train_file = _find_official_fi2010_file(root, market, normalization, fold, True)
    test_file = _find_official_fi2010_file(root, market, normalization, fold, False)
    train_mat = _load_single_matrix(train_file)
    test_mat = _load_single_matrix(test_file)
    if train_mat.shape[1] < 40 or test_mat.shape[1] < 40:
        raise ValueError(f"FI-2010 files should have at least 40 feature columns, got train={train_mat.shape}, test={test_mat.shape}")
    return train_mat, test_mat


def build_fi2010_regression_target(matrix: np.ndarray, horizon: int = 10, log_return: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    if horizon <= 0:
        raise ValueError("horizon must be positive.")
    if matrix.shape[0] <= horizon:
        raise ValueError("Not enough rows to create horizon target.")

    X_raw = matrix[:, :40]
    ask1 = X_raw[:, 0]
    bid1 = X_raw[:, 2]
    mid = 0.5 * (ask1 + bid1)
    if log_return and np.all(mid > 0):
        y = np.log(mid[horizon:]) - np.log(mid[:-horizon])
    else:
        y = mid[horizon:] - mid[:-horizon]
    X = X_raw[:-horizon, :]
    return X, y


def make_lagged_design(X: np.ndarray, y: np.ndarray, window: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    if window <= 1:
        return X.copy(), y.copy()
    n, p = X.shape
    if n <= window:
        raise ValueError("Not enough observations for chosen window.")
    X_lagged = []
    y_new = []
    for t in range(window - 1, n):
        X_lagged.append(X[t - window + 1:t + 1, :].reshape(-1))
        y_new.append(y[t])
    return np.asarray(X_lagged, dtype=float), np.asarray(y_new, dtype=float)


def standardize_train_test(X_train: np.ndarray, X_test: np.ndarray, y_train: np.ndarray, y_test: np.ndarray):
    x_mean = X_train.mean(axis=0)
    x_std = X_train.std(axis=0, ddof=0)
    x_std[x_std < 1e-12] = 1.0
    y_mean = y_train.mean()
    y_std = y_train.std(ddof=0)
    if y_std < 1e-12:
        y_std = 1.0
    return (
        (X_train - x_mean) / x_std,
        (X_test - x_mean) / x_std,
        (y_train - y_mean) / y_std,
        (y_test - y_mean) / y_std,
    )


def to_batches(X: np.ndarray, y: np.ndarray, batch_size: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    out = []
    n = len(y)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        out.append((X[start:end], y[start:end]))
    return out


def _run_fi2010_single_fold(
    fi2010_root: str,
    tau: float,
    horizon: int,
    window: int,
    batch_size: int,
    market: str,
    normalization: str,
    fold: int,
    penalized: bool,
    lam_grid: Sequence[float],
) -> Dict[str, object]:
    train_mat, test_mat = load_fi2010_official_split(fi2010_root, market=market, normalization=normalization, fold=fold)
    X_train_raw, y_train_raw = build_fi2010_regression_target(train_mat, horizon=horizon)
    X_test_raw, y_test_raw = build_fi2010_regression_target(test_mat, horizon=horizon)
    X_train, y_train = make_lagged_design(X_train_raw, y_train_raw, window=window)
    X_test, y_test = make_lagged_design(X_test_raw, y_test_raw, window=window)
    X_train, X_test, y_train, y_test = standardize_train_test(X_train, X_test, y_train, y_test)
    batches = to_batches(X_train, y_train, batch_size=batch_size)

    if not penalized:
        t0 = time.perf_counter(); beta_full, _ = irls_full(X_train, y_train, tau=tau); t1 = time.perf_counter()
        t2 = time.perf_counter(); beta_renew, _ = irls_online_sequence(batches, tau=tau); t3 = time.perf_counter()
        pred_full = X_test @ beta_full
        pred_renew = X_test @ beta_renew
        return {
            "fold": fold,
            "task": "FI2010_unpenalized_expectile",
            "tau": tau,
            "horizon": horizon,
            "window": window,
            "normalization": normalization,
            "market": market,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "p": int(X_train.shape[1]),
            "EXPECTILE_LOSS_FULL": expectile_loss(y_test, pred_full, tau),
            "EXPECTILE_LOSS_RENEW": expectile_loss(y_test, pred_renew, tau),
            "RMSE_FULL": rmse(y_test, pred_full),
            "RMSE_RENEW": rmse(y_test, pred_renew),
            "MAE_FULL": mae(y_test, pred_full),
            "MAE_RENEW": mae(y_test, pred_renew),
            "DIRACC_FULL": directional_accuracy(y_test, pred_full),
            "DIRACC_RENEW": directional_accuracy(y_test, pred_renew),
            "TIME_FULL": t1 - t0,
            "TIME_RENEW": t3 - t2,
        }
    else:
        t0 = time.perf_counter(); beta_full, lam_full = bic_full(X_train, y_train, tau=tau, lam_grid=lam_grid, penalty="scad"); t1 = time.perf_counter()
        t2 = time.perf_counter(); beta_renew, _, _, lam_path = fit_penalized_online_with_bic(batches, tau=tau, lam_grid=lam_grid); t3 = time.perf_counter()
        pred_full = X_test @ beta_full
        pred_renew = X_test @ beta_renew
        return {
            "fold": fold,
            "task": "FI2010_penalized_expectile",
            "tau": tau,
            "horizon": horizon,
            "window": window,
            "normalization": normalization,
            "market": market,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "p": int(X_train.shape[1]),
            "lam_full": float(lam_full),
            "lam_path_last": float(lam_path[-1]),
            "EXPECTILE_LOSS_FULL": expectile_loss(y_test, pred_full, tau),
            "EXPECTILE_LOSS_RENEW": expectile_loss(y_test, pred_renew, tau),
            "RMSE_FULL": rmse(y_test, pred_full),
            "RMSE_RENEW": rmse(y_test, pred_renew),
            "MAE_FULL": mae(y_test, pred_full),
            "MAE_RENEW": mae(y_test, pred_renew),
            "DIRACC_FULL": directional_accuracy(y_test, pred_full),
            "DIRACC_RENEW": directional_accuracy(y_test, pred_renew),
            "TIME_FULL": t1 - t0,
            "TIME_RENEW": t3 - t2,
            "NNZ_FULL": int(np.sum(np.abs(beta_full) > 1e-6)),
            "NNZ_RENEW": int(np.sum(np.abs(beta_renew) > 1e-6)),
        }


def irls_online_sequence(batches: List[Tuple[np.ndarray, np.ndarray]], tau: float) -> Tuple[np.ndarray, np.ndarray]:
    X0, y0 = batches[0]
    beta, Jbar = irls_full(X0, y0, tau=tau)
    for Xb, yb in batches[1:]:
        beta, Jb = irls_online(Xb, yb, tau=tau, beta_prev=beta, J_bar=Jbar)
        Jbar = Jbar + Jb
    return beta, Jbar


def run_fi2010_application(
    fi2010_root: str,
    tau: float = 0.75,
    horizon: int = 10,
    window: int = 1,
    batch_size: int = 5000,
    market: str = "NoAuction",
    normalization: str = "zscore",
    fold: str = "all",
    penalized: bool = False,
    lam_grid: Optional[Sequence[float]] = None,
) -> Dict[str, object]:
    if lam_grid is None:
        lam_grid = [0.01, 0.02, 0.03, 0.05, 0.08]
    fold_list = list(range(1, 10)) if str(fold).lower() == "all" else [int(fold)]
    records = [
        _run_fi2010_single_fold(
            fi2010_root=fi2010_root,
            tau=tau,
            horizon=horizon,
            window=window,
            batch_size=batch_size,
            market=market,
            normalization=normalization,
            fold=f,
            penalized=penalized,
            lam_grid=lam_grid,
        )
        for f in fold_list
    ]
    if len(records) == 1:
        return records[0]
    summary = summarize_numeric_records(records)
    summary.update({
        "task": records[0]["task"],
        "tau": tau,
        "horizon": horizon,
        "window": window,
        "normalization": normalization,
        "market": market,
        "folds": fold_list,
        "p_meaning": "训练后特征维数（若使用 window>1，则为40*window）",
    })
    return summary


# =========================
# 8. 批量运行封装
# =========================
def run_simulation_suite(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    df1a, df1b = exp1_online_vs_full(tau_list=(0.25, 0.50, 0.75), n_rep=250, p=5, seed=0)
    res2, b_total, nb = exp2_vs_baselines(tau_list=(0.25, 0.50, 0.75), b_total=20, nb=100, n_rep=200, p=5, seed=1)
    df3 = exp3_penalized(tau=0.5, configs=((20, 5), (40, 8), (60, 10)), b=5, nb=200, n_rep=100, seed=2)
    df4 = exp4_heteroskedasticity(tau_list=np.linspace(0.1, 0.9, 9), b=10, nb=100, n_rep=200, p=4, seed=3)

    df1a.to_csv(output_dir / "exp1a_results.csv", index=False, encoding="utf-8-sig")
    df1b.to_csv(output_dir / "exp1b_results.csv", index=False, encoding="utf-8-sig")
    df3.to_csv(output_dir / "exp3_penalized_results.csv", index=False, encoding="utf-8-sig")
    df4.to_csv(output_dir / "exp4_hetero_results.csv", index=False, encoding="utf-8-sig")

    plot_exp1(df1a, df1b, output_dir / "fig1_online_vs_full.pdf")
    plot_exp2(res2, b_total, nb, (0.25, 0.50, 0.75), output_dir / "fig2_vs_baselines.pdf")
    plot_exp3(df3, output_dir / "fig3_penalized.pdf")
    plot_exp4(df4, output_dir / "fig4_hetero.pdf")

    summary = {
        "exp1_tau_05": df1a[df1a["tau"] == 0.5].to_dict(orient="records"),
        "exp3": df3.to_dict(orient="records"),
    }
    (output_dir / "simulation_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def run_fi2010_suite(args, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    result = run_fi2010_application(
        fi2010_root=args.fi2010_root,
        tau=args.tau,
        horizon=args.horizon,
        window=args.window,
        batch_size=args.batch_size,
        market=args.market,
        normalization=args.normalization,
        fold=args.fold,
        penalized=args.penalized,
        lam_grid=[float(x) for x in args.lam_grid.split(",") if x.strip()],
    )
    out_file = output_dir / ("fi2010_penalized_summary.json" if args.penalized else "fi2010_unpenalized_summary.json")
    out_file.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


# =========================
# 9. CLI
# =========================
def main() -> None:
    parser = argparse.ArgumentParser(description="Thesis Chapter 5 final code: simulation + FI-2010")
    parser.add_argument("--run-simulation", action="store_true", help="运行模拟实验 Exp1~Exp4")
    parser.add_argument("--run-fi2010", action="store_true", help="运行 FI-2010 实证")
    parser.add_argument("--output-dir", type=str, default="chapter5_outputs", help="结果输出目录")

    # FI-2010 参数
    parser.add_argument("--fi2010-root", type=str, default="", help="BENCHMARKDATASETS 根目录")
    parser.add_argument("--tau", type=float, default=0.75)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--window", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=5000)
    parser.add_argument("--market", type=str, default="NoAuction")
    parser.add_argument("--normalization", type=str, default="zscore", choices=["zscore", "minmax"])
    parser.add_argument("--fold", type=str, default="all", help="可取 all 或 1~9")
    parser.add_argument("--penalized", action="store_true")
    parser.add_argument("--lam-grid", type=str, default="0.01,0.02,0.03,0.05,0.08", help="逗号分隔的 lambda 网格")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)

    if args.run_simulation:
        run_simulation_suite(output_dir)

    if args.run_fi2010:
        if not args.fi2010_root:
            raise ValueError("运行 FI-2010 实证时，必须提供 --fi2010-root")
        run_fi2010_suite(args, output_dir)

    if not args.run_simulation and not args.run_fi2010:
        print("没有指定任务。示例：")
        print("python thesis_chapter5_final.py --run-simulation")
        print("python thesis_chapter5_final.py --run-fi2010 --fi2010-root /path/to/BENCHMARKDATASETS --normalization zscore --market NoAuction --fold all --horizon 10 --window 1")
        print("python thesis_chapter5_final.py --run-fi2010 --fi2010-root /path/to/BENCHMARKDATASETS --normalization zscore --market NoAuction --fold all --horizon 10 --window 5 --penalized --lam-grid 0.01,0.02,0.03,0.05,0.08")


if __name__ == "__main__":
    main()
