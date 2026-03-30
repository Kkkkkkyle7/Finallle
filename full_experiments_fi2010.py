from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


def toeplitz_cov(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    return rho ** np.abs(np.subtract.outer(idx, idx))


def make_weights(residual: np.ndarray, tau: float) -> np.ndarray:
    return np.where(residual >= 0.0, tau, 1.0 - tau)


def expectile_loss(y_true: np.ndarray, y_pred: np.ndarray, tau: float) -> float:
    r = y_true - y_pred
    w = make_weights(r, tau)
    return float(np.mean(0.5 * w * r * r))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.sign(y_true) == np.sign(y_pred)))


def generate_expectile_zero_error(
    n: int,
    tau: float,
    rng: np.random.Generator,
    q: float = 0.7,
    b: float = 1.0,
) -> np.ndarray:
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


def fit_expectile_full(
    X: np.ndarray,
    y: np.ndarray,
    tau: float,
    tol: float = 1e-7,
    max_iter: int = 200,
    ridge: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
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


def soft_threshold(z: float, lam: float) -> float:
    if z > lam:
        return z - lam
    if z < -lam:
        return z + lam
    return 0.0


def scad_derivative(beta_abs: np.ndarray, lam: float, a: float = 3.7) -> np.ndarray:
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
    n, p = X.shape
    beta, _ = fit_expectile_full(X, y, tau, tol=1e-6, max_iter=100, ridge=ridge)

    for _ in range(max_outer):
        beta_old = beta.copy()
        residual = y - X @ beta_old
        w = make_weights(residual, tau)
        A = (X.T @ (X * w[:, None])) / n + ridge * np.eye(p)
        c = (X.T @ (w * y)) / n
        l1_weights = scad_derivative(np.abs(beta_old), lam, a=a)
        beta = solve_weighted_lasso_qp(A=A, c=c, l1_weights=l1_weights, beta_init=beta_old, tol=tol, max_iter=max_inner)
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
    X1, y1 = batches[0]
    beta, Jbar, zeta = fit_scad_expectile_full(X1, y1, tau=tau, lam=lam, a=a, tol=tol, max_outer=max_outer, max_inner=max_inner, ridge=ridge)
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
            beta = solve_weighted_lasso_qp(A=A, c=c, l1_weights=l1_weights, beta_init=beta_old, tol=tol, max_iter=max_inner)
            rel_change = np.linalg.norm(beta - beta_old) / max(1.0, np.linalg.norm(beta_old))
            if rel_change < tol:
                break
        final_w = make_weights(yb - Xb @ beta, tau)
        Jbar = Jbar + Xb.T @ (Xb * final_w[:, None])
        zeta = scad_derivative(np.abs(beta), lam, a=a) * np.sign(beta)
        N_prev = Nb
    return beta, Jbar, zeta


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
    out: Dict[str, float] = {}
    for k in keys:
        vals = np.array([r[k] for r in records], dtype=float)
        out[f"{k}_mean"] = float(np.mean(vals))
        out[f"{k}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def run_lowdim_experiment(R: int = 20, tau: float = 0.75, total_batches: int = 10, batch_size: int = 100, rho: float = 0.5, test_size: int = 2000):
    p = 8
    beta0 = lowdim_beta(p)
    records = []
    for rep in range(R):
        batches = generate_stream_data(total_batches, batch_size, p, tau, rho, beta0, lowdim_sigma, seed=1000 + rep)
        X, y = stack_batches(batches)
        test_batches = generate_stream_data(1, test_size, p, tau, rho, beta0, lowdim_sigma, seed=9000 + rep)
        X_test, _ = stack_batches(test_batches)
        t0 = time.perf_counter(); beta_full, _ = fit_expectile_full(X, y, tau); t1 = time.perf_counter()
        t2 = time.perf_counter(); beta_renew, _ = fit_expectile_renewable(batches, tau); t3 = time.perf_counter()
        records.append({
            "EE_FER": estimation_error(beta_full, beta0),
            "EE_RER": estimation_error(beta_renew, beta0),
            "PE_FER": prediction_error(beta_full, X_test, beta0),
            "PE_RER": prediction_error(beta_renew, X_test, beta0),
            "TIME_FER": t1 - t0,
            "TIME_RER": t3 - t2,
        })
    return records, summarize(records)


def run_highdim_experiment(R: int = 10, tau: float = 0.75, total_batches: int = 20, batch_size: int = 300, rho: float = 0.5, lam: float = 0.03, test_size: int = 3000):
    p = 100
    beta0 = highdim_beta(p)
    records = []
    for rep in range(R):
        batches = generate_stream_data(total_batches, batch_size, p, tau, rho, beta0, highdim_sigma, seed=2000 + rep)
        X, y = stack_batches(batches)
        test_batches = generate_stream_data(1, test_size, p, tau, rho, beta0, highdim_sigma, seed=9900 + rep)
        X_test, _ = stack_batches(test_batches)
        t0 = time.perf_counter(); beta_full, _, _ = fit_scad_expectile_full(X, y, tau=tau, lam=lam, max_outer=25, max_inner=400); t1 = time.perf_counter()
        t2 = time.perf_counter(); beta_renew, _, _ = fit_scad_expectile_renewable(batches, tau=tau, lam=lam, max_outer=25, max_inner=400); t3 = time.perf_counter()
        tpr_full, fpr_full = support_metrics(beta_full, beta0)
        tpr_renew, fpr_renew = support_metrics(beta_renew, beta0)
        records.append({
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
        })
    return records, summarize(records)


SUPPORTED_SUFFIX = {".txt", ".csv", ".data", ".npy", ".npz"}


def _load_single_matrix(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        arr = np.load(path)
    elif suffix == ".npz":
        data = np.load(path)
        key = list(data.keys())[0]
        arr = data[key]
    elif suffix in {".txt", ".csv", ".data"}:
        # 先尝试逗号分隔，再尝试空白分隔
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

    # FI-2010 官方文本有时是 [features, samples]，这里自动转成 [samples, features]
    if arr.shape[0] <= 200 and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    return arr


def _find_official_fi2010_file(root: Path, market: str, normalization: str, fold: int, is_train: bool) -> Path:
    if normalization.lower() == 'zscore':
        norm_token = 'ZScore'
    elif normalization.lower() == 'minmax':
        norm_token = 'MinMax'
    else:
        raise ValueError("normalization must be either 'zscore' or 'minmax'.")

    prefix = 'Train' if is_train else 'Test'
    filename = f"{prefix}_Dst_{market}_{norm_token}_CF_{fold}.txt"

    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(f"Cannot find official FI-2010 file: {filename} under {root}")
    if len(matches) > 1:
        # 优先选择路径中同时包含 market 与 normalization 关键词的文件
        matches = sorted(matches, key=lambda x: len(str(x)))
    return matches[0]


def load_fi2010_official_split(fi2010_root: str, market: str = 'NoAuction', normalization: str = 'zscore', fold: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    root = Path(fi2010_root)
    if not root.exists():
        raise FileNotFoundError(f"Path not found: {fi2010_root}")

    train_file = _find_official_fi2010_file(root, market=market, normalization=normalization, fold=fold, is_train=True)
    test_file = _find_official_fi2010_file(root, market=market, normalization=normalization, fold=fold, is_train=False)

    train_mat = _load_single_matrix(train_file)
    test_mat = _load_single_matrix(test_file)

    if train_mat.shape[1] < 40 or test_mat.shape[1] < 40:
        raise ValueError(f"FI-2010 official files should have at least 40 feature columns, got train={train_mat.shape}, test={test_mat.shape}")

    return train_mat, test_mat


def build_fi2010_regression_target(matrix: np.ndarray, horizon: int = 10, use_midprice_diff: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    if horizon <= 0:
        raise ValueError('horizon must be positive.')
    if matrix.shape[0] <= horizon:
        raise ValueError('Not enough rows to create horizon target.')

    # 默认使用前40列 LOB 特征，并用一档 ask/bid 价格构造 mid-price
    X_raw = matrix[:, :40]
    ask1 = X_raw[:, 0]
    bid1 = X_raw[:, 2]
    mid = 0.5 * (ask1 + bid1)

    if use_midprice_diff:
        y = mid[horizon:] - mid[:-horizon]
    else:
        if np.all(mid > 0):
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
        raise ValueError('Not enough observations for the chosen window.')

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

    X_train_s = (X_train - x_mean) / x_std
    X_test_s = (X_test - x_mean) / x_std
    y_train_s = (y_train - y_mean) / y_std
    y_test_s = (y_test - y_mean) / y_std
    return X_train_s, X_test_s, y_train_s, y_test_s


def to_batches(X: np.ndarray, y: np.ndarray, batch_size: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    batches = []
    n = len(y)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batches.append((X[start:end], y[start:end]))
    return batches


def _run_fi2010_single_fold(
    fi2010_root: str,
    tau: float = 0.75,
    horizon: int = 10,
    window: int = 1,
    batch_size: int = 5000,
    penalized: bool = False,
    lam: float = 0.03,
    normalization: str = 'zscore',
    market: str = 'NoAuction',
    fold: int = 1,
) -> Dict[str, object]:
    train_mat, test_mat = load_fi2010_official_split(
        fi2010_root=fi2010_root, market=market, normalization=normalization, fold=fold
    )

    X_train_raw, y_train_raw = build_fi2010_regression_target(train_mat, horizon=horizon, use_midprice_diff=True)
    X_test_raw, y_test_raw = build_fi2010_regression_target(test_mat, horizon=horizon, use_midprice_diff=True)

    X_train, y_train = make_lagged_design(X_train_raw, y_train_raw, window=window)
    X_test, y_test = make_lagged_design(X_test_raw, y_test_raw, window=window)

    X_train, X_test, y_train, y_test = standardize_train_test(X_train, X_test, y_train, y_test)
    train_batches = to_batches(X_train, y_train, batch_size=batch_size)

    if not penalized:
        t0 = time.perf_counter(); beta_full, _ = fit_expectile_full(X_train, y_train, tau=tau); t1 = time.perf_counter()
        t2 = time.perf_counter(); beta_renew, _ = fit_expectile_renewable(train_batches, tau=tau); t3 = time.perf_counter()
        pred_full = X_test @ beta_full
        pred_renew = X_test @ beta_renew
        return {
            'fold': fold,
            'task': 'FI2010_unpenalized_expectile',
            'tau': tau,
            'horizon': horizon,
            'window': window,
            'normalization': normalization,
            'market': market,
            'n_train': int(len(y_train)),
            'n_test': int(len(y_test)),
            'p': int(X_train.shape[1]),
            'EXPECTILE_LOSS_FULL': expectile_loss(y_test, pred_full, tau),
            'EXPECTILE_LOSS_RENEW': expectile_loss(y_test, pred_renew, tau),
            'RMSE_FULL': rmse(y_test, pred_full),
            'RMSE_RENEW': rmse(y_test, pred_renew),
            'MAE_FULL': mae(y_test, pred_full),
            'MAE_RENEW': mae(y_test, pred_renew),
            'DIRACC_FULL': directional_accuracy(y_test, pred_full),
            'DIRACC_RENEW': directional_accuracy(y_test, pred_renew),
            'TIME_FULL': t1 - t0,
            'TIME_RENEW': t3 - t2,
        }
    else:
        t0 = time.perf_counter(); beta_full, _, _ = fit_scad_expectile_full(X_train, y_train, tau=tau, lam=lam, max_outer=25, max_inner=400); t1 = time.perf_counter()
        t2 = time.perf_counter(); beta_renew, _, _ = fit_scad_expectile_renewable(train_batches, tau=tau, lam=lam, max_outer=25, max_inner=400); t3 = time.perf_counter()
        pred_full = X_test @ beta_full
        pred_renew = X_test @ beta_renew
        return {
            'fold': fold,
            'task': 'FI2010_penalized_expectile',
            'tau': tau,
            'horizon': horizon,
            'window': window,
            'normalization': normalization,
            'market': market,
            'n_train': int(len(y_train)),
            'n_test': int(len(y_test)),
            'p': int(X_train.shape[1]),
            'lam': lam,
            'EXPECTILE_LOSS_FULL': expectile_loss(y_test, pred_full, tau),
            'EXPECTILE_LOSS_RENEW': expectile_loss(y_test, pred_renew, tau),
            'RMSE_FULL': rmse(y_test, pred_full),
            'RMSE_RENEW': rmse(y_test, pred_renew),
            'MAE_FULL': mae(y_test, pred_full),
            'MAE_RENEW': mae(y_test, pred_renew),
            'DIRACC_FULL': directional_accuracy(y_test, pred_full),
            'DIRACC_RENEW': directional_accuracy(y_test, pred_renew),
            'TIME_FULL': t1 - t0,
            'TIME_RENEW': t3 - t2,
            'NNZ_FULL': int(np.sum(np.abs(beta_full) > 1e-6)),
            'NNZ_RENEW': int(np.sum(np.abs(beta_renew) > 1e-6)),
        }


def _mean_summary(records: List[Dict[str, object]]) -> Dict[str, object]:
    keys = [k for k in records[0].keys() if isinstance(records[0][k], (int, float, np.floating))]
    out: Dict[str, object] = {}
    for k in keys:
        vals = np.array([float(r[k]) for r in records], dtype=float)
        out[f'{k}_mean'] = float(np.mean(vals))
        out[f'{k}_std'] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return out


def run_fi2010_application(
    fi2010_root: str,
    tau: float = 0.75,
    horizon: int = 10,
    window: int = 1,
    batch_size: int = 5000,
    penalized: bool = False,
    lam: float = 0.03,
    normalization: str = 'zscore',
    market: str = 'NoAuction',
    fold: str = 'all',
) -> Dict[str, object]:
    if str(fold).lower() == 'all':
        fold_list = list(range(1, 10))
    else:
        fold_list = [int(fold)]

    records = [
        _run_fi2010_single_fold(
            fi2010_root=fi2010_root, tau=tau, horizon=horizon, window=window,
            batch_size=batch_size, penalized=penalized, lam=lam,
            normalization=normalization, market=market, fold=f
        )
        for f in fold_list
    ]

    if len(records) == 1:
        return records[0]

    summary = _mean_summary(records)
    summary.update({
        'task': records[0]['task'],
        'tau': tau,
        'horizon': horizon,
        'window': window,
        'normalization': normalization,
        'market': market,
        'folds': fold_list,
        'p_meaning': '训练后特征维数（若使用 window>1，则为40*window）',
    })
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description='Chapter 5 experiments: simulation + official FI-2010')
    parser.add_argument('--run-simulation', action='store_true')
    parser.add_argument('--run-fi2010', action='store_true')
    parser.add_argument('--fi2010-root', type=str, default='')
    parser.add_argument('--tau', type=float, default=0.75)
    parser.add_argument('--horizon', type=int, default=10)
    parser.add_argument('--window', type=int, default=1)
    parser.add_argument('--batch-size', type=int, default=5000)
    parser.add_argument('--penalized', action='store_true')
    parser.add_argument('--lam', type=float, default=0.03)
    parser.add_argument('--normalization', type=str, default='zscore', choices=['zscore', 'minmax'])
    parser.add_argument('--market', type=str, default='NoAuction')
    parser.add_argument('--fold', type=str, default='all')
    args = parser.parse_args()

    if args.run_simulation:
        print('=' * 70)
        print('低维：F-ER vs R-ER')
        print('=' * 70)
        _, low_summary = run_lowdim_experiment(R=20, tau=args.tau)
        print(json.dumps(low_summary, indent=2, ensure_ascii=False))

        print('\n' + '=' * 70)
        print('高维：F-PER vs R-PER (SCAD)')
        print('=' * 70)
        _, high_summary = run_highdim_experiment(R=10, tau=args.tau)
        print(json.dumps(high_summary, indent=2, ensure_ascii=False))

    if args.run_fi2010:
        if not args.fi2010_root:
            raise ValueError('运行 FI-2010 实证时，必须提供 --fi2010-root')
        result = run_fi2010_application(
            fi2010_root=args.fi2010_root,
            tau=args.tau,
            horizon=args.horizon,
            window=args.window,
            batch_size=args.batch_size,
            penalized=args.penalized,
            lam=args.lam,
            normalization=args.normalization,
            market=args.market,
            fold=args.fold,
        )
        print('\n' + '=' * 70)
        print('FI-2010 实证结果')
        print('=' * 70)
        print(json.dumps(result, indent=2, ensure_ascii=False))

    if not args.run_simulation and not args.run_fi2010:
        print('没有指定任务。示例：')
        print('python full_experiments_fi2010.py --run-simulation')
        print('python full_experiments_fi2010.py --run-fi2010 --fi2010-root /path/to/BENCHMARKDATASETS --normalization zscore --market NoAuction --fold all --horizon 10')
        print('python full_experiments_fi2010.py --run-fi2010 --fi2010-root /path/to/BENCHMARKDATASETS --normalization zscore --market NoAuction --fold 1 --horizon 10 --window 5 --penalized --lam 0.03')


if __name__ == '__main__':
    main()
