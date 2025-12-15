
# ========== 2. 定义  fitness 函数 ==========

from Factor_torch import  _rolling_windows_2d, _clamp_window
import torch
import math
from typing import Optional, List


def adf_stationarity_score(
    series: torch.Tensor,
    lag: int = 1,
    threshold: float = -2.86,  # 默认 5% 显著性临界值
):
    """
    向量化 ADF 平稳性得分计算。
    支持输入 shape:
        (T,)   → 单个时间序列
        (T, N) → N 组时间序列并行计算

    返回:
        score          – [N]，score 越大越平稳（= threshold - t_stat）
        is_stationary  – [N]，是否判定平稳 (t_stat <= threshold)
        t_stat         – [N]，ADF t 统计量
        phi_hat        – [N]，y_{t-1} 系数估计
        stderr_phi     – [N]，y_{t-1} 系数标准误
    """
    y = torch.as_tensor(series, dtype=torch.float64)
    if y.ndim == 1:
        y = y.unsqueeze(-1)  # (T, 1)

    # 去除含 NaN/Inf 的行（所有列需同时有效）
    mask = torch.isfinite(y).all(dim=1)
    if mask.sum().item() < int(len(y)*0.9):
        return 0.0

    y = y[mask]
    T, N = y.shape


    if lag < 0:
        raise ValueError("lag must be >= 0")
    if T <= lag + 2:
        raise ValueError(f"series too short for lag={lag}")

    dy = y[1:] - y[:-1]   # (T-1, N)
    y_lag = y[:-1]        # (T-1, N)

    Y = dy[lag:]          # (n, N), n = T-1-lag
    n = Y.shape[0]

    # 构造设计矩阵 X ∈ ℝ^{n × p × N}
    X_parts = [
        torch.ones((n, 1, N), dtype=torch.float64, device=y.device),         # 截距
        y_lag[lag:].unsqueeze(1),                                            # y_{t-1}
    ]
    for i in range(1, lag + 1):
        start = lag - i
        end = -i if i > 0 else None
        X_parts.append(dy[start:end].unsqueeze(1))                           # Δy_{t-i}

    X = torch.cat(X_parts, dim=1)                                           # (n, p, N)
    p = X.shape[1]

    X_series = X.permute(2, 0, 1)                                           # (N, n, p)
    Y_series = Y.t().unsqueeze(-1)                                          # (N, n, 1)

    Xt = X_series.transpose(1, 2)                                           # (N, p, n)
    XtX = torch.matmul(Xt, X_series)                                        # (N, p, p)
    XtY = torch.matmul(Xt, Y_series)                                        # (N, p, 1)

    XtX_inv = torch.linalg.pinv(XtX)                                        # (N, p, p)
    beta = torch.matmul(XtX_inv, XtY)                                       # (N, p, 1)

    pred = torch.matmul(X_series, beta).squeeze(-1)                         # (N, n)
    resid = Y_series.squeeze(-1) - pred                                     # (N, n)

    sigma2 = (resid ** 2).sum(dim=1) / (n - p)
    diag_XtX_inv = XtX_inv.diagonal(dim1=-2, dim2=-1)                       # (N, p)
    stderr = torch.sqrt(torch.clamp_min(sigma2.unsqueeze(-1) * diag_XtX_inv, 0.0))

    phi_hat = beta[:, 1, 0]
    stderr_phi = stderr[:, 1]
    t_stat = phi_hat / (stderr_phi + 1e-12)

    score = threshold - t_stat
    is_stationary = t_stat <= threshold

    if series.ndim == 1:
        score = score.item()
        is_stationary = bool(is_stationary.item())
        t_stat = t_stat.item()
        phi_hat = phi_hat.item()
        stderr_phi = stderr_phi.item()

    return score

def _rolling_metric(
    X: torch.Tensor,
    Y: torch.Tensor,
    base_fn,
    *,
    window: int = 240,
    step: Optional[int] = None,
    invalid_check=None,
) -> float:
    """Apply base_fn over rolling windows and return the mean score."""
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError("_rolling_metric 期望 X, Y 都是 torch.Tensor")
    if X.shape != Y.shape:
        raise ValueError(f"X.shape={tuple(X.shape)} 与 Y.shape={tuple(Y.shape)} 不一致")

    T = X.shape[0]
    if window is None or window <= 0:
        window = 240
    window = _clamp_window(T, window)
    
    if T < window:
        return float(base_fn(X, Y))

    step = window if step is None else step
    
    # 使用 unfold 生成所有窗口
    X_windows = _rolling_windows_2d(X, window)
    Y_windows = _rolling_windows_2d(Y, window)
    
    # 每隔 step 取一个窗口
    num_windows = X_windows.shape[0]
    indices = list(range(0, num_windows, step))
    
    values: List[float] = []
    for idx in indices:
        sub_X = X_windows[idx].transpose(0, 1)
        sub_Y = Y_windows[idx].transpose(0, 1)
        
        val = float(base_fn(sub_X, sub_Y))
        if invalid_check and invalid_check(val):
            continue
        if not math.isfinite(val):
            continue
        values.append(val)

    if not values:
        return float(base_fn(X, Y))
    return float(sum(values) / len(values))


# ========== IC 相关指标（带符号版本）==========

def _ic_pearson_raw(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    返回原始的 Pearson 相关系数（带符号）。
    X, Y: [T, N] Tensor
    """
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError("_ic_pearson_raw 期望 X, Y 都是 torch.Tensor")

    if X.shape != Y.shape:
        raise ValueError(f"X.shape={tuple(X.shape)} 与 Y.shape={tuple(Y.shape)} 不一致")

    mask = torch.isfinite(X) & torch.isfinite(Y)
    if mask.sum().item() < int(len(X)*0.9):
        return 0.0

    x = X[mask].view(-1).double()
    yv = Y[mask].view(-1).double()

    x = x - x.mean()
    yv = yv - yv.mean()

    denom = x.norm() * yv.norm()
    if denom <= 0:
        return 0.0

    ic = (x * yv).sum() / denom
    return float(ic.item())


def _ic_spearman_raw(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    返回原始的 Spearman 秩相关系数（带符号）。
    X, Y: [T, N] Tensor
    """
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError("_ic_spearman_raw 期望 X, Y 都是 torch.Tensor")
    
    if X.shape != Y.shape:
        raise ValueError(f"X.shape={tuple(X.shape)} 与 Y.shape={tuple(Y.shape)} 不一致")
    
    mask = torch.isfinite(X) & torch.isfinite(Y)
    if mask.sum().item() < int(len(X)*0.9):
        return 0.0
    
    x = X[mask].view(-1).double()
    yv = Y[mask].view(-1).double()
    
    if len(x) < 3:
        return 0.0
    
    x_rank = torch.argsort(torch.argsort(x)).double()
    y_rank = torch.argsort(torch.argsort(yv)).double()
    
    x_rank = x_rank - x_rank.mean()
    y_rank = y_rank - y_rank.mean()
    
    denom = x_rank.norm() * y_rank.norm()
    if denom <= 0:
        return 0.0
    
    ic = (x_rank * y_rank).sum() / denom
    return float(ic.item())


def _ic_mix_raw(X: torch.Tensor, Y: torch.Tensor) -> float:
    """混合 IC（带符号）"""
    return (_ic_spearman_raw(X, Y) + _ic_pearson_raw(X, Y)) / 2


# ========== 准确率相关指标（带符号版本）==========

def _accuracy_raw(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    返回原始的方向准确率（带符号）。
    返回值范围 [-0.5, 0.5]，正值表示预测方向正确，负值表示反向。
    """
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError("_accuracy_raw 期望 X, Y 都是 torch.Tensor")
    if X.shape != Y.shape:
        raise ValueError(f"X.shape={tuple(X.shape)} 与 Y.shape={tuple(Y.shape)} 不一致")

    mask = torch.isfinite(X) & torch.isfinite(Y)
    if mask.sum().item() < int(X.numel() * 0.9):
        return 0.0
    
    x = X[mask].view(-1)
    y = Y[mask].view(-1)
    if x.numel() < 10:
        return 0.0

    labels = y > 0
    if labels.sum().item() == 0 or labels.sum().item() == labels.numel():
        return 0.0

    # ================= 建议的修改 =================
    # 1. 对因子值 x 进行标准化 (z-score)
    #    使其均值为 0, 标准差为 1。
    #    (增加 1e-6 是为了防止除以零)
    x_mean = torch.mean(x)
    x_std = torch.std(x) + 1e-6
    x_standardized = (x - x_mean) / x_std

    # 2. 使用 0 作为阈值，而不是全局均值
    #    现在 preds 的含义是 "因子值是否高于其平均水平"
    #    这个判断对于趋势性因子(因子1)和均值回归因子(因子2)都更公平
    preds = x_standardized > 0
    # ================= 修改结束 =================

    # 你的原始代码:
    # preds = x > torch.mean(x)

    total = labels.numel()
    correct = (preds == labels).sum().item()
    acc = correct / max(total, 1)

    # 保留符号：acc - 0.5 可能为正或负
    return float(acc - 0.5)


def _direction_accuracy_raw(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    返回平衡准确率（带符号），即 (TPR + TNR) / 2 - 0.5。
    """
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError("_direction_accuracy_raw 期望 X, Y 都是 torch.Tensor")
    if X.shape != Y.shape:
        raise ValueError(f"X.shape={tuple(X.shape)} 与 Y.shape={tuple(Y.shape)} 不一致")

    mask = torch.isfinite(X) & torch.isfinite(Y)
    if mask.sum().item() < int(X.numel() * 0.9):
        return 0.0

    x = X[mask].view(-1)
    y = Y[mask].view(-1)
    if x.numel() < 10:
        return 0.0

    labels = y > 0
    if labels.sum().item() == 0 or labels.sum().item() == labels.numel():
        return 0.0

    x_mean = torch.mean(x)
    x_std = torch.std(x) + 1e-6
    x_standardized = (x - x_mean) / x_std
    preds = x_standardized > 0

    pos_cnt = labels.sum().item()
    neg_cnt = (~labels).sum().item()
    if pos_cnt == 0 or neg_cnt == 0:
        return 0.0

    tp = (preds & labels).sum().item()
    tn = ((~preds) & (~labels)).sum().item()

    tpr = tp / pos_cnt
    tnr = tn / neg_cnt
    balanced = 0.5 * (tpr + tnr)

    return float(balanced - 0.5)

# ========== 下行波动率 相关指标（带符号版本）==========

def _down_std_raw(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> float:
    """
    使用下行波动率（Downside Volatility）作为风险指标，返回值越低越好。
    """
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError("_down_std_raw 期望 X, Y 都是 torch.Tensor")
    if X.shape != Y.shape:
        raise ValueError(f"X.shape={tuple(X.shape)} 与 Y.shape={tuple(Y.shape)} 不一致")

    mask = torch.isfinite(X) & torch.isfinite(Y)

    if mask.sum().item() < int(X.numel() * 0.9):
        return -1

    x = X[mask].view(-1)
    y = Y[mask].view(-1)
    if x.numel() < 10:
        return -1 

    mean_signal = x.mean()
    direction = torch.where(x < mean_signal, 1.0, -1.0)
    rets = direction * y

    if not torch.isfinite(rets).any():
        return -1

    downside = rets[rets < 0]
    if downside.numel() == 0:
        return -1

    downside_std = downside.std(unbiased=False)
    if downside_std.abs() < eps or not torch.isfinite(downside_std):
        return -1

    # 返回负值，使得优化目标倾向于更小的下行波动率
    return float(-downside_std.item())


# ========== 统一方向判定 ==========

def _determine_direction(X: torch.Tensor, Y: torch.Tensor) -> float:
    """
    根据全局 IC 确定因子方向。
    返回 1.0 或 -1.0
    """
    global_ic = _ic_pearson_raw(X, Y)
    return 1.0 if global_ic >= 0 else -1.0


# ========== IC 公开接口（方向统一）==========

def ic_pearson(X: torch.Tensor, Y: torch.Tensor) -> float:
    """带方向校正的 Pearson IC"""
    direction = _determine_direction(X, Y)
    return abs(direction * _ic_pearson_raw(X, Y))


def ic_spearman(X: torch.Tensor, Y: torch.Tensor) -> float:
    """带方向校正的 Spearman IC"""
    direction = _determine_direction(X, Y)
    return abs(direction * _ic_spearman_raw(X, Y))


def ic_mix(X: torch.Tensor, Y: torch.Tensor, beta: float = -0.00) -> float:
    """带方向校正的混合 IC"""
    direction = _determine_direction(X, Y)
    return abs(direction * _ic_mix_raw(X, Y))


def ic_pearson_roll(
    X: torch.Tensor,
    Y: torch.Tensor,
    window: int = 240,
    step: Optional[int] = 240,
) -> float:
    """滚动 Pearson IC，使用全局方向"""
    direction = _determine_direction(X, Y)
    return abs(direction * _rolling_metric(X, Y, _ic_pearson_raw, window=window, step=step))


def ic_spearman_roll(
    X: torch.Tensor,
    Y: torch.Tensor,
    window: int = 5000,
    step: Optional[int] = 240,
) -> float:
    """滚动 Spearman IC，使用全局方向"""
    direction = _determine_direction(X, Y)
    return abs(direction * _rolling_metric(X, Y, _ic_spearman_raw, window=window, step=step))


def ic_mix_roll(
    X: torch.Tensor,
    Y: torch.Tensor,
    window: int = 240,
    step: Optional[int] = None,
) -> float:
    """滚动混合 IC，使用全局方向"""
    direction = _determine_direction(X, Y)
    return abs(direction * _rolling_metric(X, Y, _ic_mix_raw, window=window, step=step))


# ========== 准确率公开接口（方向统一）==========

def accuracy(X: torch.Tensor, Y: torch.Tensor) -> float:
    """带方向校正的准确率"""
    direction = _determine_direction(X, Y)
    return abs(direction * _accuracy_raw(X, Y))


def accuracy_roll(
    X: torch.Tensor,
    Y: torch.Tensor,
    window: int = 500,
    step: Optional[int] = 240,
) -> float:
    """滚动准确率，使用全局方向"""
    direction = _determine_direction(X, Y)
    
    def _safe_accuracy(x, y):
        val = _accuracy_raw(x, y)
        return val 
    
    result = _rolling_metric(
        X, Y, _safe_accuracy, 
        window=window, step=step,
        invalid_check=lambda v: not math.isfinite(v)
    )
    return abs(direction * result)


def direction_accuracy(X: torch.Tensor, Y: torch.Tensor) -> float:
    """带方向校正的平衡准确率"""
    direction = _determine_direction(X, Y)
    return abs(direction * _direction_accuracy_raw(X, Y))


def direction_accuracy_zscore(X: torch.Tensor, Y: torch.Tensor) -> float:
    """带方向校正的平衡准确率"""
    if adf_stationarity_score(X) < 0:
        return 0.0
    X = TS_RZSCORE_KCLIP(X, w = 100)
    direction = _determine_direction(X, Y)
    return abs(direction * _direction_accuracy_raw(X, Y))


def _lag_tensor(x: torch.Tensor, lag: int) -> torch.Tensor:
    if lag <= 0:
        return x
    if x.shape[0] <= lag:
        repeat = x[:1].clone()
        return repeat.repeat(x.shape[0], *[1 for _ in x.shape[1:]])
    prefix = x[:lag]
    return torch.cat([prefix, x[:-lag]], dim=0)


def direction_accuracy_ewm(
    X: torch.Tensor,
    Y: torch.Tensor,
    b1: float = 0.3,
    b2: float = 0.2,
) -> float:
    """带方向校正的 EWM 平衡准确率"""
    if adf_stationarity_score(X) < 0:
        return 0.0
    if not isinstance(X, torch.Tensor) or not isinstance(Y, torch.Tensor):
        raise TypeError("direction_accuracy_ewm 期望 X, Y 都是 torch.Tensor")
    if X.shape != Y.shape:
        raise ValueError(f"X.shape={tuple(X.shape)} 与 Y.shape={tuple(Y.shape)} 不一致")

    if adf_stationarity_score(X) < 0:
        return 0.0


    if X.shape[0] < 3:
        return direction_accuracy(X, Y)

    denom = 1.0 + float(b1) + float(b2)
    lag1 = _lag_tensor(X, 1)
    lag2 = _lag_tensor(X, 2)
    smooth = (X + float(b1) * lag1 + float(b2) * lag2) / denom

    direction = _determine_direction(smooth, Y)
    return abs(direction * _direction_accuracy_raw(smooth, Y))


def direction_accuracy_roll(
    X: torch.Tensor,
    Y: torch.Tensor,
    window: int = 500,
    step: Optional[int] = 240,
) -> float:
    """滚动平衡准确率，使用全局方向"""
    direction = _determine_direction(X, Y)

    result = _rolling_metric(
        X, Y, _direction_accuracy_raw,
        window=window, step=step,
    )
    return abs(direction * result)


# ========== down_std 公开接口（方向统一）==========

def down_std(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> float:
    """下行波动率（Downside Volatility），返回值越低越好"""
    _ = _determine_direction(X, Y)  # 维持与其它接口一致的调用方式
    return _down_std_raw(X, Y, eps)


def down_std_roll(
    X: torch.Tensor,
    Y: torch.Tensor,
    window: int = 5000,
    step: Optional[int] = 240,
) -> float:
    """滚动下行波动率，返回值越低越好"""
    _ = _determine_direction(X, Y)
    return _rolling_metric(
        X, Y, lambda a, b: _down_std_raw(a, b,),
        window=window, step=step,
        invalid_check=lambda v: not math.isfinite(v)
    )


# ========== 组合指标 ==========

def ic_mix_avg(X: torch.Tensor, Y: torch.Tensor) -> float:
    """全局和滚动混合 IC 的平均值（方向一致）"""
    if adf_stationarity_score(X) < 0:
        return 0.0
    return (ic_mix(X, Y) + ic_mix_roll(X, Y)) / 2


def acc_avg(X: torch.Tensor, Y: torch.Tensor) -> float:
    """全局和滚动准确率的平均值（方向一致）"""
    if adf_stationarity_score(X) < 0:
        return 0.0
    return (accuracy(X, Y)+accuracy_roll(X,Y))/2


def down_std_avg(X: torch.Tensor, Y: torch.Tensor) -> float:
    """全局与滚动下行波动率的平均"""
    if adf_stationarity_score(X) < 0:
        return -1
    return (down_std(X, Y)) 


def direction_accuracy_avg(X: torch.Tensor, Y: torch.Tensor) -> float:
    """全局和滚动准确率的平均值（方向一致）"""
    if adf_stationarity_score(X) < 0:
        return 0.0
    return ((direction_accuracy(X, Y)+accuracy(X, Y))/2) 

def two_stage_fitness(X: torch.Tensor, Y: torch.Tensor) -> float:
    """全局和滚动准确率的平均值（方向一致）"""
    acc = direction_accuracy_avg(X,Y) + down_std_avg(X,Y)
    return acc


# ========== fitness 字典 ==========

fitness_dict = {
    'ic': {"fn": ic_mix, "args": ()},
    'ic_roll': {"fn": ic_mix_roll, "args": ()},
    'ic_avg': {"fn": ic_mix_avg, "args": ()},
    'acc': {"fn": accuracy, "args": ()},
    'acc_roll': {"fn": accuracy_roll, "args": ()},
    'acc_avg': {"fn": acc_avg, "args": ()},
    'acc_dir': {"fn": direction_accuracy, "args": ()},
    'acc_dir_roll': {"fn": direction_accuracy_roll, "args": ()},
    'acc_dir_zscore': {"fn": direction_accuracy_zscore, "args": ()},
    'acc_dir_ewm': {"fn": direction_accuracy_ewm, "args": ()},
    'down_std': {"fn": down_std, "args": ()},
    'down_std_roll': {"fn": down_std_roll, "args": ()},
    'down_std_avg': {"fn": down_std_avg, "args": ()},
    'two_stage': {"fn": two_stage_fitness, "args": ()},
}