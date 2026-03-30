from __future__ import annotations

import time
from typing import Dict, List, Tuple

import numpy as np

import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif']=['STHeiti']
plt.rcParams['axes.unicode_minus']=False

# =========================
# 1. 数据生成
# =========================
def toeplitz_cov(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    return rho ** np.abs(np.subtract.outer(idx, idx))


def make_weights(residual: np.ndarray, tau: float) -> np.ndarray:
    return np.where(residual >= 0.0, tau, 1.0 - tau)


def generate_expectile_zero_error(
    n: int,
    tau: float,
    rng: np.random.Generator,
    q: float = 0.7,
    b: float = 1.0,
) -> np.ndarray:
    """
    生成满足总体 e_tau(eps)=0 的双点分布误差：
        P(eps = a) = q, P(eps = -b) = 1-q,
    其中 a = ((1-tau)(1-q)/(tau q)) * b
    """
    a = ((1.0 - tau) * (1.0 - q) / (tau * q)) * b
    u = rng.random(n)
    return np.where(u < q, a, -b)


def lowdim_beta(p: int = 8) -> np.ndarray:
    beta = np.zeros(p, dtype=float)
    beta[:4] = np.array([1.2, -1.0, 0.8, 0.5], dtype=float)
    return beta


def highdim_beta(p: int = 100) -> np.ndarray:
    beta = np.zeros(p, dtype=float)
    beta[:8] = np.array([1.5, -1.2, 1.0, -0.8, 0.8, -0.6, 0.5, -0.4], dtype=float)
    return beta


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
    Sigma = toeplitz_cov(p, rho)
    batches: List[Tuple[np.ndarray, np.ndarray]] = []

    for _ in range(total_batches):
        X = rng.multivariate_normal(np.zeros(p), Sigma, size=batch_size)
        eps = generate_expectile_zero_error(batch_size, tau, rng)
        sigma = sigma_fn(X)
        y = X @ beta0 + sigma * eps
        batches.append((X, y))
    return batches


def stack_batches(batches: List[Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    X = np.vstack([x for x, _ in batches])
    y = np.concatenate([y for _, y in batches])
    return X, y


# =========================
# 2. 无惩罚：全数据 / 可更新 期望分位回归
# =========================
def fit_expectile_full(
    X: np.ndarray,
    y: np.ndarray,
    tau: float,
    tol: float = 1e-7,
    max_iter: int = 200,
    ridge: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    全数据 expectile 回归（IRLS）
    返回:
        beta_hat, J_hat
    """
    n, p = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]

    for _ in range(max_iter):
        residual = y - X @ beta
        w = make_weights(residual, tau)
        A = X.T @ (X * w[:, None]) + ridge * np.eye(p)
        b = X.T @ (w * y)
        beta_new = np.linalg.solve(A, b)

        rel_change = np.linalg.norm(beta_new - beta) / max(1.0, np.linalg.norm(beta))
        beta = beta_new
        if rel_change < tol:
            break

    final_w = make_weights(y - X @ beta, tau)
    J = X.T @ (X * final_w[:, None])
    return beta, J


def fit_expectile_renewable(
    batches: List[Tuple[np.ndarray, np.ndarray]],
    tau: float,
    tol: float = 1e-7,
    max_iter: int = 200,
    ridge: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    第三章：可更新 expectile 回归
    """
    X1, y1 = batches[0]
    beta, Jbar = fit_expectile_full(X1, y1, tau, tol, max_iter, ridge)

    for Xb, yb in batches[1:]:
        beta_prev = beta.copy()
        beta_curr = beta_prev.copy()

        for _ in range(max_iter):
            residual = yb - Xb @ beta_curr
            w = make_weights(residual, tau)

            A = Jbar + Xb.T @ (Xb * w[:, None]) + ridge * np.eye(Xb.shape[1])
            b = Jbar @ beta_prev + Xb.T @ (w * yb)

            beta_new = np.linalg.solve(A, b)
            rel_change = np.linalg.norm(beta_new - beta_curr) / max(1.0, np.linalg.norm(beta_curr))
            beta_curr = beta_new
            if rel_change < tol:
                break

        beta = beta_curr
        final_w = make_weights(yb - Xb @ beta, tau)
        Jbar = Jbar + Xb.T @ (Xb * final_w[:, None])

    return beta, Jbar


# =========================
# 3. SCAD 惩罚：辅助函数
# =========================
def soft_threshold(z: float, lam: float) -> float:
    if z > lam:
        return z - lam
    if z < -lam:
        return z + lam
    return 0.0


def scad_derivative(beta_abs: np.ndarray, lam: float, a: float = 3.7) -> np.ndarray:
    """
    SCAD 导函数
    """
    t = np.asarray(beta_abs)
    out = np.zeros_like(t)

    mask1 = t <= lam
    mask2 = (t > lam) & (t <= a * lam)

    out[mask1] = lam
    out[mask2] = (a * lam - t[mask2]) / (a - 1.0)
    return out


def solve_weighted_lasso_qp(
    A: np.ndarray,
    c: np.ndarray,
    l1_weights: np.ndarray,
    beta_init: np.ndarray | None = None,
    tol: float = 1e-6,
    max_iter: int = 1000,
) -> np.ndarray:
    """
    求解：
        min 0.5 * beta^T A beta - c^T beta + sum_k l1_weights[k] * |beta_k|
    使用坐标下降。
    """
    p = len(c)
    beta = np.zeros(p) if beta_init is None else beta_init.copy()

    for _ in range(max_iter):
        beta_old = beta.copy()

        for k in range(p):
            z = c[k] - (A[k, :] @ beta - A[k, k] * beta[k])
            beta[k] = soft_threshold(z, l1_weights[k]) / max(A[k, k], 1e-12)

        rel_change = np.linalg.norm(beta - beta_old) / max(1.0, np.linalg.norm(beta_old))
        if rel_change < tol:
            break

    return beta


# =========================
# 4. 高维：全数据 / 可更新 SCAD-Expectile
# =========================
def fit_scad_expectile_full(
    X: np.ndarray,
    y: np.ndarray,
    tau: float,
    lam: float,
    a: float = 3.7,
    tol: float = 1e-6,
    max_outer: int = 50,
    max_inner: int = 1000,
    ridge: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    第四章对应：全数据 SCAD-Expectile
    用 LLA + 坐标下降 求解
    """
    n, p = X.shape
    beta, _ = fit_expectile_full(X, y, tau, tol=1e-6, max_iter=100, ridge=ridge)

    for _ in range(max_outer):
        beta_old = beta.copy()

        residual = y - X @ beta_old
        w = make_weights(residual, tau)

        A = (X.T @ (X * w[:, None])) / n + ridge * np.eye(p)
        c = (X.T @ (w * y)) / n

        l1_weights = scad_derivative(np.abs(beta_old), lam, a=a)
        beta = solve_weighted_lasso_qp(
            A=A,
            c=c,
            l1_weights=l1_weights,
            beta_init=beta_old,
            tol=tol,
            max_iter=max_inner,
        )

        rel_change = np.linalg.norm(beta - beta_old) / max(1.0, np.linalg.norm(beta_old))
        if rel_change < tol:
            break

    final_w = make_weights(y - X @ beta, tau)
    J = X.T @ (X * final_w[:, None])
    zeta = scad_derivative(np.abs(beta), lam, a=a) * np.sign(beta)

    return beta, J, zeta


def fit_scad_expectile_renewable(
    batches: List[Tuple[np.ndarray, np.ndarray]],
    tau: float,
    lam: float,
    a: float = 3.7,
    tol: float = 1e-6,
    max_outer: int = 50,
    max_inner: int = 1000,
    ridge: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    第四章对应：可更新 SCAD-Expectile
    """
    X1, y1 = batches[0]
    beta, Jbar, zeta = fit_scad_expectile_full(
        X1, y1, tau, lam, a=a, tol=tol, max_outer=max_outer, max_inner=max_inner, ridge=ridge
    )
    N_prev = len(y1)

    for Xb, yb in batches[1:]:
        nb = len(yb)
        Nb = N_prev + nb

        beta_prev = beta.copy()
        zeta_prev = zeta.copy()
        beta = beta_prev.copy()

        for _ in range(max_outer):
            beta_old = beta.copy()

            residual = yb - Xb @ beta_old
            w = make_weights(residual, tau)

            A = (Jbar + Xb.T @ (Xb * w[:, None])) / Nb + ridge * np.eye(Xb.shape[1])
            c = (Jbar @ beta_prev + Xb.T @ (w * yb)) / Nb + (N_prev / Nb) * zeta_prev

            l1_weights = scad_derivative(np.abs(beta_old), lam, a=a)
            beta = solve_weighted_lasso_qp(
                A=A,
                c=c,
                l1_weights=l1_weights,
                beta_init=beta_old,
                tol=tol,
                max_iter=max_inner,
            )

            rel_change = np.linalg.norm(beta - beta_old) / max(1.0, np.linalg.norm(beta_old))
            if rel_change < tol:
                break

        final_w = make_weights(yb - Xb @ beta, tau)
        Jbar = Jbar + Xb.T @ (Xb * final_w[:, None])
        zeta = scad_derivative(np.abs(beta), lam, a=a) * np.sign(beta)
        N_prev = Nb

    return beta, Jbar, zeta


# =========================
# 5. 指标
# =========================
def estimation_error(beta_hat: np.ndarray, beta0: np.ndarray) -> float:
    return float(np.linalg.norm(beta_hat - beta0))


def prediction_error(beta_hat: np.ndarray, X_test: np.ndarray, beta0: np.ndarray) -> float:
    diff = X_test @ beta_hat - X_test @ beta0
    return float(np.mean(diff ** 2))


def support_metrics(beta_hat: np.ndarray, beta0: np.ndarray, threshold: float = 1e-6) -> Tuple[float, float]:
    A_hat = set(np.where(np.abs(beta_hat) > threshold)[0].tolist())
    A = set(np.where(np.abs(beta0) > 0.0)[0].tolist())
    A_c = set(range(len(beta0))) - A

    tpr = len(A_hat & A) / max(1, len(A))
    fpr = len(A_hat & A_c) / max(1, len(A_c))
    return float(tpr), float(fpr)


def summarize(records: List[Dict[str, float]]) -> Dict[str, float]:
    keys = records[0].keys()
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=float)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


# =========================
# 6. 低维实验
# =========================
def run_lowdim_experiment(
    R: int = 30,
    tau: float = 0.75,
    total_batches: int = 10,
    batch_size: int = 100,
    rho: float = 0.5,
    test_size: int = 2000,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    p = 8
    beta0 = lowdim_beta(p)
    records: List[Dict[str, float]] = []

    for rep in range(R):
        batches = generate_stream_data(
            total_batches=total_batches,
            batch_size=batch_size,
            p=p,
            tau=tau,
            rho=rho,
            beta0=beta0,
            sigma_fn=lowdim_sigma,
            seed=1000 + rep,
        )
        X, y = stack_batches(batches)

        test_batches = generate_stream_data(
            total_batches=1,
            batch_size=test_size,
            p=p,
            tau=tau,
            rho=rho,
            beta0=beta0,
            sigma_fn=lowdim_sigma,
            seed=9000 + rep,
        )
        X_test, _ = stack_batches(test_batches)

        t0 = time.perf_counter()
        beta_full, _ = fit_expectile_full(X, y, tau)
        t1 = time.perf_counter()

        t2 = time.perf_counter()
        beta_renew, _ = fit_expectile_renewable(batches, tau)
        t3 = time.perf_counter()

        records.append(
            {
                "EE_FER": estimation_error(beta_full, beta0),
                "EE_RER": estimation_error(beta_renew, beta0),
                "PE_FER": prediction_error(beta_full, X_test, beta0),
                "PE_RER": prediction_error(beta_renew, X_test, beta0),
                "TIME_FER": t1 - t0,
                "TIME_RER": t3 - t2,
            }
        )

    return records, summarize(records)


# =========================
# 7. 高维实验
# =========================
def run_highdim_experiment(
    R: int = 20,
    tau: float = 0.75,
    total_batches: int = 20,
    batch_size: int = 300,
    rho: float = 0.5,
    lam: float = 0.03,
    test_size: int = 3000,
) -> Tuple[List[Dict[str, float]], Dict[str, float]]:
    p = 100
    beta0 = highdim_beta(p)
    records: List[Dict[str, float]] = []

    for rep in range(R):
        batches = generate_stream_data(
            total_batches=total_batches,
            batch_size=batch_size,
            p=p,
            tau=tau,
            rho=rho,
            beta0=beta0,
            sigma_fn=highdim_sigma,
            seed=2000 + rep,
        )
        X, y = stack_batches(batches)

        test_batches = generate_stream_data(
            total_batches=1,
            batch_size=test_size,
            p=p,
            tau=tau,
            rho=rho,
            beta0=beta0,
            sigma_fn=highdim_sigma,
            seed=9900 + rep,
        )
        X_test, _ = stack_batches(test_batches)

        t0 = time.perf_counter()
        beta_full, _, _ = fit_scad_expectile_full(X, y, tau=tau, lam=lam, max_outer=25, max_inner=400)
        t1 = time.perf_counter()

        t2 = time.perf_counter()
        beta_renew, _, _ = fit_scad_expectile_renewable(
            batches, tau=tau, lam=lam, max_outer=25, max_inner=400
        )
        t3 = time.perf_counter()

        tpr_full, fpr_full = support_metrics(beta_full, beta0)
        tpr_renew, fpr_renew = support_metrics(beta_renew, beta0)

        records.append(
            {
                "EE_FPER": estimation_error(beta_full, beta0),
                "EE_RPER": estimation_error(beta_renew, beta0),
                "PE_FPER": prediction_error(beta_full, X_test, beta0),
                "PE_RPER": prediction_error(beta_renew, X_test, beta0),
                "TPR_FPER": tpr_full,
                "TPR_RPER": tpr_renew,
                "FPR_FPER": fpr_full,
                "FPR_RPER": fpr_renew,
                "TIME_FPER": t1 - t0,
                "TIME_RPER": t3 - t2,
                "NNZ_FPER": float(np.sum(np.abs(beta_full) > 1e-6)),
                "NNZ_RPER": float(np.sum(np.abs(beta_renew) > 1e-6)),
            }
        )

    return records, summarize(records)


# =========================
# 8. 主程序
# =========================
if __name__ == "__main__":
    print("=" * 70)
    print("低维：F-ER vs R-ER")
    print("=" * 70)
    low_records, low_summary = run_lowdim_experiment(
        R=20,
        tau=0.75,
        total_batches=10,
        batch_size=100,
        rho=0.5,
        test_size=2000,
    )
    for k, v in low_summary.items():
        print(f"{k:18s}: {v:.6f}")

    print("\n" + "=" * 70)
    print("高维：F-PER vs R-PER (SCAD)")
    print("=" * 70)
    high_records, high_summary = run_highdim_experiment(
        R=10,
        tau=0.75,
        total_batches=20,
        batch_size=300,
        rho=0.5,
        lam=0.03,
        test_size=3000,
    )
    for k, v in high_summary.items():
        print(f"{k:18s}: {v:.6f}")

    print("\n提示：")
    print("1) 低维部分对应第三章方法；高维部分对应第四章方法。")
    print("2) 若想更快看到结果，可先把 R 调小，例如低维 R=5、高维 R=3。")
    print("3) 若想做不同 tau 的实验，可将 tau 分别改为 0.25 / 0.50 / 0.75。")
