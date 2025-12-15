import torch
import torch.nn.functional as F
# from test_Factor_torch_jit import _ts_ewm_jit, _zigzag_core_jit

"""
算子定义
"""

# ============ 全局默认参数配置 ============
# CUSUM 变点检测默认参数
DEFAULT_CUSUM_K = 0.5  # CUSUM 参考值（标准化单位）
DEFAULT_CUSUM_H = 5.0  # CUSUM 阈值（标准化单位）

# ============ CUDA兼容性辅助函数 ============
def _make_nan_tensor(tensor: torch.Tensor, shape: tuple) -> torch.Tensor:
    """
    创建与输入张量相同设备和数据类型的NaN张量
    """
    return torch.full(shape, float('nan'), dtype=tensor.dtype, device=tensor.device)

def _get_nan_value(tensor: torch.Tensor) -> float:
    """
    获取与张量兼容的NaN值
    """
    return float('nan')  # 对于padding操作，这个值会被自动转换到正确的设备


def _clamp_window(T: int, w: int) -> int:
    """Clamp rolling window size into the valid range [1, length]."""
    w = int(w)
    if w < 1: w = 1
    if w > T: w = T
    return w 

def required_valid(T: int, w: int) -> int:
    return max(int(w - w // 2), 1)

def _rolling_windows_2d(x: torch.Tensor, window: int) -> torch.Tensor:
    return x.unfold(dimension=0,size=window,step=1) 

def _pad_front_nan_2d(T:int, N:int, w:int, tail:torch.Tensor) -> torch.Tensor:
    if w<=1:
        return tail
    out = tail.new_full((T,N),float('nan'))
    out[w-1:]=tail
    return out

def _required_valid(window: int) -> int:
    """Minimum valid samples needed inside a window (>= half window)."""
    if window <= 1:
        return 1
    return int(window - window // 2)

def _ffill(x: torch.Tensor) -> torch.Tensor:
    """
    Forward fill NaNs in a 2D tensor along the first dimension.
    """
    mask = ~torch.isnan(x)
    idx = torch.where(mask, torch.arange(x.shape[0], device=x.device, dtype=torch.long).unsqueeze(1), 0)
    idx = torch.cummax(idx, dim=0).values
    return x[idx, torch.arange(x.shape[1], device=x.device)]

# ---------------- (D,D)->D ---------------- #

def ADD(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a+b'''
    return torch.add(a, b)

def SUB(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a-b'''
    return torch.sub(a, b)

def MUL(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a*b'''
    return torch.mul(a, b)

def DIV(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a/b'''
    out = torch.div(a, b)
    # out = out.masked_fill_(b==0, float('nan'))
    return out

def MOD(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a%b,负数行为与 Python % 一致（随分母符号）'''
    out = torch.remainder(a, b)
    # out = out.masked_fill_(b==0, float('nan'))
    return out

def MAX(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''maximum(a, b)'''
    return torch.maximum(a, b)

def MIN(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''minimum(a, b)'''
    return torch.minimum(a, b)

def HYPOT(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''sqrt(a^2 + b^2), 欧式距离算子'''
    return torch.hypot(a, b)

def COPYSIGN(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''abs(a)*sign(b)'''
    return torch.copysign(a, b)

def EQ(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a==b'''
    return torch.eq(a, b).type_as(a)

def GT(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a>b'''
    return (a > b).type_as(a)

def GE(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a>=b'''
    return (a >= b).type_as(a)

def LT(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a<b'''
    return (a < b).type_as(a)

def LE(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    '''a<=b'''
    return (a <= b).type_as(a)


# ---------------- (D)->D ---------------- #
def SQRT(a: torch.Tensor) -> torch.Tensor:
    '''sqrt(a),负数变为nan'''
    return torch.sqrt(a)

def SQUARE(a: torch.Tensor) -> torch.Tensor:
    '''square(a)'''
    return torch.mul(a, a)

def ABS(a: torch.Tensor) -> torch.Tensor:
    '''abs(a)'''
    return torch.abs(a)

def NEG(a: torch.Tensor) -> torch.Tensor:
    '''-a'''
    return -a

def SIGN(a: torch.Tensor) -> torch.Tensor:
    '''sign(a), get 1/0/-1/nan'''
    return torch.sign(a)

def SIN(a: torch.Tensor) -> torch.Tensor:
    '''sin(a)'''
    return torch.sin(a)

def COS(a: torch.Tensor) -> torch.Tensor:
    '''cos(a)'''
    return torch.cos(a)

def TAN(a: torch.Tensor) -> torch.Tensor:
    '''tan(a)'''
    return torch.tan(a)

def SINH(a: torch.Tensor) -> torch.Tensor:
    '''sinh(a)'''
    return torch.sinh(a)

def COSH(a: torch.Tensor) -> torch.Tensor:
    '''cosh(a)'''
    return torch.cosh(a)

def TANH(a: torch.Tensor) -> torch.Tensor:
    '''tanh(a), 输出范围：[-1, 1]'''
    return torch.tanh(a)

def ASIN(a: torch.Tensor) -> torch.Tensor:
    '''asin(a), 定义域：[-1, 1]'''
    return torch.asin(a)

def ACOS(a: torch.Tensor) -> torch.Tensor:
    '''acos(a), 定义域：[-1, 1]'''
    return torch.acos(a)

def ATAN(a: torch.Tensor) -> torch.Tensor:
    '''atan(a)'''
    return torch.atan(a)

def ASINH(a: torch.Tensor) -> torch.Tensor:
    '''asinh(a), 定义域：(-inf, +inf)，遇nan保持nan'''
    return torch.asinh(a)  # torch 自处理 nan

def ACOSH(a: torch.Tensor) -> torch.Tensor:
    '''acosh(a), 定义域：[1, +inf)，a<1 时返回nan'''
    return torch.acosh(a)

def ATANH(a: torch.Tensor) -> torch.Tensor:
    """atanh(a)，定义域：(-1, 1)；a==±1 -> ±inf；|a|>1 -> nan"""
    return torch.atanh(a)

def EXP(a: torch.Tensor) -> torch.Tensor:
    '''exp(a), a太大时inf, nan保留'''
    return torch.exp(a)

def EXPM1(a: torch.Tensor) -> torch.Tensor:
    '''expm1(a) = exp(a)-1，数值稳定，nan自动传播'''
    return torch.expm1(a)

def LOG(a: torch.Tensor) -> torch.Tensor:
    """log(a)，定义域：(0, +inf)；a==0 -> -inf；a<0 -> nan"""
    return torch.log(a)

def LOG1P(a: torch.Tensor) -> torch.Tensor:
    """log(1+a)，定义域：(-1, +inf)；a==-1 -> -inf；a<-1 -> nan"""
    return torch.log1p(a)

def RECIPROCAL(a: torch.Tensor) -> torch.Tensor:
    """1/a；a==0 -> ±inf；nan 传播"""
    return 1.0 / a

def RELU(a: torch.Tensor) -> torch.Tensor:
    '''x<0, 0; x>=0, x'''
    return torch.relu(a)

def SOFTPLUS(a: torch.Tensor) -> torch.Tensor:
    """softplus(a)=log(1+exp(a))，平滑 ReLU；其导数为 sigmoid"""
    return F.softplus(a)

def SIGMOID(a: torch.Tensor) -> torch.Tensor:
    '''sigmoid(a) = 1 / (1 + exp(-a)), nan 自动传播'''
    return torch.sigmoid(a)

def FLOOR(a: torch.Tensor) -> torch.Tensor:
    '''floor(a), nan 自动传播'''
    return torch.floor(a)

def CEIL(a: torch.Tensor) -> torch.Tensor:
    '''ceil(a), nan 自动传播'''
    return torch.ceil(a)

def ROUND(a: torch.Tensor) -> torch.Tensor:
    '''round(a), nan 自动传播'''
    return torch.round(a)

def ROUND_HALF_UP(a: torch.Tensor) -> torch.Tensor:
    """金融常用四舍五入"""
    return torch.floor(a + 0.5)


# -------------- (D,C)->D （时序差分；忽略 NaN；不足有效样本 -> NaN） ------------- #
def TS_LAG(x: torch.Tensor, k: int = 1) -> torch.Tensor:
    """
    时序滞后：y[t] = x[t-k]
    x: [T, N]
    前 k 行补 NaN
    """
    assert x.dim() == 2, "TS_LAG expects [T, N]"
    assert x.is_floating_point(), "TS_LAG requires floating tensor (NaN fill)"
    
    T, N = x.shape
    if T == 0:
        return x.clone()
    
    k = 1 if k < 1 else (T if k > T else k)
    if k >= T:
        return _make_nan_tensor(x, (T, N))

    return F.pad(x[:-k], pad=(0, 0, k, 0), value=_get_nan_value(x))


def TS_DIFF(x: torch.Tensor, k: int = 1) -> torch.Tensor:
    """
    差分：y[t] = x[t] - x[t-k]
    x: [T, N]
    前 k 行补 NaN
    """
    lag = TS_LAG(x, k)
    return SUB(x, lag)

def TS_PCTCHG(x: torch.Tensor, k: int = 1) -> torch.Tensor:
    """
    百分比变化：y[t] = (x[t] - x[t-k]) / x[t-k]
    x: [T, N]
    前 k 行补 NaN
    """
    lag = TS_LAG(x, k)
    return DIV(SUB(x, lag), lag)

def TS_LOGDIFF(x: torch.Tensor, k: int = 1) -> torch.Tensor:
    """
    对数差分：y[t] = log(x[t]) - log(x[t-k])
    x: [T, N]
    前 k 行补 NaN
    """
    y = LOG(x)
    return TS_DIFF(y, k)


# ------------- (D,C)->D （按列滚动；不特别处理 NaN/Inf；前 w-1 → NaN） -------------
def TS_SUM(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动求和（极速版，窗口大小 w，不处理 NaN/Inf，直接自然传播）
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_SUM expects [T, N]"
    assert a.is_floating_point(), "TS_SUM expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w == 1:
        return a.clone()

    # 确保连续（有时能显著提速）
    if not a.is_contiguous():
        a = a.contiguous()

    win = a.unfold(dimension=0, size=w, step=1)             # [T-w+1, N, w] 视图
    tail = win.sum(dim=-1)                                  # [T-w+1, N]
    return F.pad(tail, (0, 0, w-1, 0), value=_get_nan_value(a))  # [T, N]

def TS_MEAN(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动求均值（极速版，窗口大小 w，不处理 NaN/Inf，直接自然传播）
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MEAN expects [T, N]"
    assert a.is_floating_point(), "TS_MEAN expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w == 1:
        return a.clone()

    # 确保连续（有时能显著提速）
    if not a.is_contiguous():
        a = a.contiguous()

    win = a.unfold(dimension=0, size=w, step=1)             # [T-w+1, N, w] 视图
    inv_w = 1.0 / float(w)
    tail = win.sum(dim=-1) * inv_w                          # [T-w+1, N]
    return F.pad(tail, (0, 0, w-1, 0), value=_get_nan_value(a))  # [T, N]

def TS_MAX(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动求最大值（极速版，窗口大小 w，不处理 NaN/Inf，直接自然传播）
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MAX expects [T, N]"
    assert a.is_floating_point(), "TS_MAX expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w == 1:
        return a.clone()

    # 确保连续（有时能显著提速）
    if not a.is_contiguous():
        a = a.contiguous()

    win = a.unfold(dimension=0, size=w, step=1)             # [T-w+1, N, w] 视图
    tail = win.amax(dim=-1)                                 # [T-w+1, N]
    return F.pad(tail, (0, 0, w-1, 0), value=_get_nan_value(a))  # [T, N]

def TS_MIN(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动求最小值（极速版，窗口大小 w，不处理 NaN/Inf，直接自然传播）
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MIN expects [T, N]"
    assert a.is_floating_point(), "TS_MIN expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w == 1:
        return a.clone()

    # 确保连续（有时能显著提速）
    if not a.is_contiguous():
        a = a.contiguous()

    win = a.unfold(dimension=0, size=w, step=1)             # [T-w+1, N, w] 视图
    tail = win.amin(dim=-1)                                 # [T-w+1, N]
    return F.pad(tail, (0, 0, w-1, 0), value=_get_nan_value(a))  # [T, N]

def TS_MEDIAN(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动中位数（极速版，不处理 NaN/Inf）
    输入: a [T,N] float
    输出: [T,N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MEDIAN expects [T, N]"
    assert a.is_floating_point(), "TS_MEDIAN expects float tensor (NaN fill)"
    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w == 1:
        return a.clone()
    
    if not a.is_contiguous():
        a = a.contiguous()

    win = a.unfold(dimension=0, size=w, step=1)   # [T-w+1, N, w]
    k = (w + 1) // 2                               # 第 k 小（1-based）
    lo = win.kthvalue(k, dim=-1).values            # 下中位

    if (w & 1) == 1:
        tail = lo                                  # 奇数窗：直接下中位
    else:
        hi = win.kthvalue(k + 1, dim=-1).values    # 上中位
        tail = 0.5 * (lo + hi)                     # 偶数窗：两者平均

    return F.pad(tail, (0, 0, w-1, 0), value=float('nan'))

def TS_VAR(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动求方差（快速版；用均值与平方均值计算）
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行为 NaN
    公式: Var = E[x^2] - (E[x])^2
    """
    assert a.dim() == 2, "TS_VAR expects [T, N]"
    assert a.is_floating_point(), "TS_VAR expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w == 1:
        return a.new_zeros((T, N))

    m1  = TS_MEAN(a, w)              # E[x]
    m2  = TS_MEAN(SQUARE(a), w)      # E[x^2]
    var = m2 - SQUARE(m1)            # 可能出现极小负数（数值误差）
    return torch.clamp_min(var, 0.0) # 保证非负；NaN 会自然保留


def TS_COV(a: torch.Tensor, b: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动协方差：cov_t(a, b) = mean(a*b) - mean(a)*mean(b)
    不处理 NaN/Inf，按自然传播。
    输出 [T, N]，前 w-1 行填 NaN。
    """
    assert a.dim() == 2 and b.dim() == 2, "TS_COV expects [T,N] inputs"
    assert a.shape == b.shape, f"TS_COV shape mismatch: a{tuple(a.shape)}, b{tuple(b.shape)}"
    assert a.is_floating_point() and b.is_floating_point(), "TS_COV expects float tensors"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else int(w))
    if w == 1:
        return a.new_zeros((T, N))

    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()

    Aw = a.unfold(dimension=0, size=w, step=1)  # [T-w+1, N, w]
    Bw = b.unfold(dimension=0, size=w, step=1)

    mean_a = Aw.mean(dim=-1)
    mean_b = Bw.mean(dim=-1)
    mean_ab = (Aw * Bw).mean(dim=-1)

    cov_tail = mean_ab - mean_a * mean_b
    return _pad_front_nan_2d(T, N, w, cov_tail)


def TS_STD(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动求标准差（快速版；基于 TS_VAR）
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行为 NaN
    """
    assert a.dim() == 2, "TS_STD expects [T, N]"
    assert a.is_floating_point(), "TS_STD expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w == 1:
        return a.new_zeros((T, N))

    var = TS_VAR(a, w)
    return SQRT(var)


def TS_ZSCORE(x: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动 Z-Score (p-pmean)/std.
    与`ts_zscore`行为一致:
    1. 输入中的 NaN 被视为 0.
    2. zscore 值被限制在 [-12, 12] 区间.
    3. 结果中的 NaN (通常是由于窗口期不足) 被填充为 0.
    4. 标准差使用 ddof=1 (Bessel's correction)
    
    输入: x [T, N] float
    参数: w: 窗口大小
    输出: [T, N]，前 w-1 行填 0
    """
    assert x.dim() == 2, "TS_ZSCORE expects [T, N]"
    assert x.is_floating_point(), "TS_ZSCORE expects float tensor"

    T, N = x.shape
    if T == 0:
        return x.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w <= 1:
        # 当窗口<=1, std为0, zscore无意义, 按约定填充0.
        return torch.zeros_like(x)
        
    # 1. 输入中的 NaN 被视为 0.
    x_no_nan = torch.nan_to_num(x, nan=0.0)

    mean = TS_MEAN(x_no_nan, w)
    
    # 修正 ddof=1, 与 pandas.std() 一致
    var_pop = TS_VAR(x_no_nan, w)
    var_sample = var_pop * (w / (w - 1))
    std = SQRT(var_sample)
    
    # (x - mean) / std. std=0时产生inf.
    zscore = DIV(SUB(x_no_nan, mean), std)
    
    # 2. zscore 值被限制在 [-12, 12] 区间.
    bound = 12.0
    # clamp 会自动处理 inf.
    zscore = torch.clamp(zscore, -bound, bound)
    
    # 3. 结果中的 NaN (通常是由于窗口期不足或 0/0) 被填充为 0.
    # clamp(nan) is nan, so we need to fill it.
    zscore = torch.nan_to_num(zscore, nan=0.0)

    return zscore

def TS_PAD_ZSCORE(x: torch.Tensor, w: int) -> torch.Tensor:
    """
    Computes z-score, pads values between -3 and 3 to NaN, and then forward fills.
    """
    assert x.dim() == 2, "TS_PAD_ZSCORE expects [T, N]"
    assert x.is_floating_point(), "TS_PAD_ZSCORE expects float tensor"

    zscore = TS_ZSCORE(x, w)

    # Set values between -3 and 3 to NaN
    padded_zscore = torch.where((zscore > -3) & (zscore < 3), float('nan'), zscore)

    # Forward fill
    filled_zscore = _ffill(padded_zscore)
    
    # ffill might leave NaNs at the beginning if the first elements are NaN
    # Let's fill them with 0
    filled_zscore = torch.nan_to_num(filled_zscore, nan=0.0)

    return filled_zscore

def TS_PAD_ZSCORE_dx(x: torch.Tensor, w: int) -> torch.Tensor:
    """
    Computes z-score of x ($Z_t^{(x)}$) and z-score of dx ($Z_t^{(dx)}$).
    If $|Z_t^{(dx)}| < 3$, it forward fills $Z_t^{(x)}$ with the last value where $|Z_t^{(dx)}| \ge 3$.
    Otherwise, it uses $Z_t^{(x)}$.
    """
    assert x.dim() == 2, "TS_PAD_ZSCORE_dx expects [T, N]"
    assert x.is_floating_point(), "TS_PAD_ZSCORE_dx expects float tensor"

    # Calculate Z_t^(x)
    zx = TS_ZSCORE(x, w)

    # Calculate dX_t
    dx = TS_DIFF(x, 1)

    # Calculate Z_t^(dx)
    zdx = TS_ZSCORE(dx, w)

    # Apply conditional logic
    result_with_nan = torch.where(zdx.abs() < 3, float('nan'), zx)

    # Forward fill the NaNs
    filled_result = _ffill(result_with_nan)
    
    # Fill remaining NaNs (if any at the very beginning) with 0
    final_result = torch.nan_to_num(filled_result, nan=0.0)

    return final_result

def TS_PP_MEAN(x: torch.Tensor, w: int) -> torch.Tensor:
    """p/p_mean"""
    assert x.dim() == 2, "TS_PP_MEAN expects [T, N]"
    x_no_nan = torch.nan_to_num(x, nan=0.0)
    mean = TS_MEAN(x_no_nan, w)
    result = DIV(x_no_nan, ABS(mean))
    bound = 10.5
    result = torch.clamp(result, -bound, bound)
    return torch.nan_to_num(result, nan=0.0, posinf=bound, neginf=-bound)

def TS_MINMAX(x: torch.Tensor, w: int) -> torch.Tensor:
    """(x-mean)/(max-min)"""
    assert x.dim() == 2, "TS_MINMAX expects [T, N]"
    x_no_nan = torch.nan_to_num(x, nan=0.0)
    mean = TS_MEAN(x_no_nan, w)
    rolling_min = TS_MIN(x_no_nan, w)
    rolling_max = TS_MAX(x_no_nan, w)
    
    denominator = SUB(rolling_max, rolling_min)
    
    result = DIV(SUB(x_no_nan, mean), denominator)
    result = MUL(result, torch.tensor(10.0, device=x.device, dtype=x.dtype))
    
    result = torch.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
    return result

def TS_SHORTLONG(x: torch.Tensor, w: int) -> torch.Tensor:
    """pshortmean / plongmean"""
    L_RATIO = 1.5
    long_window = int(w * L_RATIO)
    
    assert x.dim() == 2, "TS_SHORTLONG expects [T, N]"
    x_no_nan = torch.nan_to_num(x, nan=0.0)
    
    short_mean = TS_MEAN(x_no_nan, w)
    long_mean = TS_MEAN(x_no_nan, long_window)
    
    result = DIV(short_mean, ABS(long_mean))
    
    bound = 10.0
    result = torch.clamp(result, -bound, bound)
    
    return torch.nan_to_num(result, nan=0.0, posinf=bound, neginf=-bound)

def TS_RANK(x: torch.Tensor, w: int) -> torch.Tensor:
    """
    Computes the rank of the current value in a rolling window as a percentile.
    """
    assert x.dim() == 2 and x.is_floating_point(), "TS_RANK expects [T, N]"
    T, N = x.shape
    w = _clamp_window(T, w)
    if w <= 1:
        return torch.ones_like(x)

    x_no_nan = torch.nan_to_num(x, nan=0.0)
    
    win = x_no_nan.unfold(dimension=0, size=w, step=1)
    
    last_val = win[..., -1].unsqueeze(-1)
    
    rank = (win <= last_val).sum(dim=-1).type_as(x) / w
    
    padded_rank = F.pad(rank, (0, 0, w - 1, 0), value=float('nan'))
    
    return torch.nan_to_num(padded_rank, nan=0.0)

# def TS_EWM(x: torch.Tensor, span: int) -> torch.Tensor:
#     """
#     Exponential Moving Average (JIT accelerated).
#     Wrapper for the JIT-compiled core function.
#     """
#     assert x.dim() == 2, "TS_EWM expects [T, N]"
#     # JIT function is strict about types, ensure span is float.
#     return _ts_ewm_jit(x, float(span))


# def TS_EWM_SHORTLONG(x: torch.Tensor, w: int) -> torch.Tensor:
#     """pshort_ewm / plong_ewm"""
#     L_RATIO = 1.5
#     long_window = int(w * L_RATIO)
    
#     assert x.dim() == 2, "TS_EWM_SHORTLONG expects [T, N]"
    
#     short_ewm = TS_EWM(x, w)
#     long_ewm = TS_EWM(x, long_window)
    
#     result = DIV(short_ewm, ABS(long_ewm))
    
#     bound = 10.0
#     result = torch.clamp(result, -bound, bound)
    
#     # Handle NaNs from initial period and potential division by zero
#     return torch.nan_to_num(result, nan=0.0, posinf=bound, neginf=-bound)


# # ----------- (D,D,C)->D：按列滚动相关系数 ----------- #

def TS_CORR(a: torch.Tensor, b: torch.Tensor, window: int) -> torch.Tensor:
    """
    滚动相关：对每列独立计算；忽略 NaN；required_valid = w - (w//2)；ddof=0。
    """
    T, N = a.shape; w = _clamp_window(T, window); rv = _required_valid(w)

    Aw = _rolling_windows_2d(a, w)   # [T-w+1, N, w]
    Bw = _rolling_windows_2d(b, w)
    mask = (~torch.isnan(Aw)) & (~torch.isnan(Bw))

    cnt = mask.sum(dim=-1).clamp(min=1)            # [T-w+1, N]
    enough = mask.sum(dim=-1) >= rv

    Av = torch.where(mask, Aw, torch.zeros_like(Aw))
    Bv = torch.where(mask, Bw, torch.zeros_like(Bw))

    Sx  = Av.sum(dim=-1)
    Sy  = Bv.sum(dim=-1)
    Sxx = (Av * Av).sum(dim=-1)
    Syy = (Bv * Bv).sum(dim=-1)
    Sxy = (Av * Bv).sum(dim=-1)

    mx = Sx / cnt
    my = Sy / cnt

    varx = Sxx / cnt - mx * mx
    vary = Syy / cnt - my * my
    cov  = Sxy / cnt - mx * my

    denom = torch.sqrt(varx.clamp(min=0)) * torch.sqrt(vary.clamp(min=0))
    corr_tail = cov / denom
    corr_tail = torch.where(enough & (denom > 0), corr_tail, corr_tail.new_full(corr_tail.shape, 0))
    return _pad_front_nan_2d(T, N, w, corr_tail)

def TS_BETA(a: torch.Tensor, b: torch.Tensor, w: int) -> torch.Tensor:
    """
    TS_BETA(a, b, w):
      在窗口 w 内回归 b ~ alpha + beta * a 的 OLS 斜率：
        beta_t = cov_t(a, b) / var_t(a)
      不处理 NaN/Inf。
      输出维度 [T,N]，前 w-1 行 NaN。
    """
    assert a.dim() == 2 and b.dim() == 2, "TS_BETA expects [T,N] inputs"
    assert a.shape == b.shape, f"TS_BETA shape mismatch: a{tuple(a.shape)}, b{tuple(b.shape)}"
    assert a.is_floating_point() and b.is_floating_point(), "TS_BETA expects float tensors"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else int(w))
    if w == 1:
        # 窗口=1 时 var=0，beta 没意义，这里统一返回 NaN
        return a.new_full((T, N), float("nan"))
    
    cov = TS_COV(a, b, w)   # [T,N]
    var = TS_VAR(a, w)      # 注意：这里改成 var(a)
    return DIV(cov, var)

def TS_ALPHA(a: torch.Tensor, b: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动 OLS 截距估计：在窗口 w 内回归 b ~ alpha + beta * a 的 alpha_t
      alpha_t = mean_t(b) - beta_t * mean_t(a)

    输入/输出同 TS_BETA
    """
    assert a.dim() == 2 and b.dim() == 2, "TS_ALPHA expects [T,N] inputs"
    assert a.shape == b.shape, f"TS_ALPHA shape mismatch: a{tuple(a.shape)}, b{tuple(b.shape)}"
    assert a.is_floating_point() and b.is_floating_point(), "TS_ALPHA expects float tensors"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else int(w))
    if w == 1:
        # 与 TS_BETA 保持一致，窗口=1 时统一 NaN
        return a.new_full((T, N), float("nan"))

    ma = TS_MEAN(a, w)      # [T,N]
    mb = TS_MEAN(b, w)      # [T,N]
    cov = TS_COV(a, b, w)   # [T,N]
    var = TS_VAR(a, w)      # [T,N]
    beta = DIV(cov, var)
    alpha = SUB(mb, MUL(beta, ma))
    return alpha


def TS_RESID(a: torch.Tensor, b: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动 OLS 残差：在窗口 w 内回归 b ~ alpha + beta * a 的残差
      resid_t = b_t - (alpha_t + beta_t * a_t)

    注意：
      - 这里不再调用 TS_ALPHA / TS_BETA，避免重复计算 beta；
        在本函数内部一次性算出 ma, mb, cov, var → alpha, beta。
    """
    assert a.dim() == 2 and b.dim() == 2, "TS_RESID expects [T,N] inputs"
    assert a.shape == b.shape, f"TS_RESID shape mismatch: a{tuple(a.shape)}, b{tuple(b.shape)}"
    assert a.is_floating_point() and b.is_floating_point(), "TS_RESID expects float tensors"

    T, N = a.shape
    if T == 0:
        return b.clone()

    w = 1 if w < 1 else (T if w > T else int(w))
    if w == 1:
        # 窗口=1 时 alpha/beta 没意义，这里统一 NaN
        return b.new_full((T, N), float("nan"))

    ma = TS_MEAN(a, w)      # [T,N]
    mb = TS_MEAN(b, w)      # [T,N]
    cov = TS_COV(a, b, w)   # [T,N]
    var = TS_VAR(a, w)      # [T,N]

    beta = DIV(cov, var)
    alpha = SUB(mb, MUL(beta, ma))

    # 残差：当前点 b_t 减去拟合值
    resid = SUB(b, ADD(alpha, MUL(beta, a)))
    return resid



import math 

def TS_BANDPASS(x: torch.Tensor, w: int = 5) -> torch.Tensor:
    """
    简单双窗口带通过滤：输出为短期均线减去长期均线

    参数：
        x: [T, N] 序列
        w: 短期窗口长度（默认 5）

    返回：
        [T, N]，前 max(short, long)-1 行为 NaN
    """
    assert x.dim() == 2, "TS_BANDPASS expects [T, N]"
    assert x.is_floating_point(), "TS_BANDPASS expects float tensor"

    T, N = x.shape
    if T == 0:
        return x.clone()

    ratio = 2.0
    short_w = int(max(1, min(w, T)))
    if short_w <= 1:
        return _make_nan_tensor(x, (T, N))

    long_w = int(max(short_w + 1, min(int(math.ceil(short_w * float(ratio))), T)))
    if long_w <= short_w:
        long_w = min(T, short_w + 1)
        if long_w <= short_w:
            return _make_nan_tensor(x, (T, N))

    short_ma = TS_MEAN(x, short_w)
    long_ma = TS_MEAN(x, long_w)
    return SUB(short_ma, long_ma)


def TS_MONO(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口单调性检测：计算一阶差分符号的标准化单调性指标
    输入: a [T, N] float
    参数：
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN，值域 [-1, 1]
    
    算法：
    1. 标准化价格到 [0, 1] 范围
    2. 计算一阶差分和符号
    3. 单调上升因子 = (正坡度数量 - 负坡度数量) / 总坡度数量
    4. 结果值域 [-1, 1]，1表示完全单调上升，-1表示完全单调下降
    """
    assert a.dim() == 2, "TS_MONO expects [T, N]"
    assert a.is_floating_point(), "TS_MONO expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 2:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_MIN 和 TS_MAX 进行标准化
    win_min = TS_MIN(a, w)  # [T, N]
    win_max = TS_MAX(a, w)  # [T, N]
    
    # 标准化到 [0, 1] 范围
    range_val = win_max - win_min
    range_val = torch.clamp_min(range_val, 1e-12)  # 防止除零
    normalized_a = (a - win_min) / range_val
    
    # 复用 TS_DIFF 计算一阶差分
    diff_a = TS_DIFF(normalized_a, 1)  # [T, N]
    
    # 计算符号
    signs = torch.sign(diff_a)  # [T, N]
    
    # 在滚动窗口内统计正负号数量
    if not signs.is_contiguous():
        signs = signs.contiguous()
    
    signs_win = signs.unfold(dimension=0, size=w-1, step=1)  # [T-w+2, N, w-1]
    
    # 统计正负号数量
    M = w - 1  # 差分数量
    N_pos = (signs_win > 0).sum(dim=-1).float()  # [T-w+2, N]
    N_neg = (signs_win < 0).sum(dim=-1).float()  # [T-w+2, N]
    
    # 计算单调性因子：(N_pos - N_neg) / M
    mono_factor = (N_pos - N_neg) / M  # [T-w+2, N]
    
    required_padding = T - mono_factor.shape[0]
    return F.pad(mono_factor, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_SPREAD(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口扩散度：计算窗口内极值相对于最后一个值的扩散程度
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    
    算法：spread = TS_MAX + TS_MIN - 2 * last_value_in_window
    解释：衡量窗口内价格相对于当前价格的扩散程度
    """
    assert a.dim() == 2, "TS_SPREAD expects [T, N]"
    assert a.is_floating_point(), "TS_SPREAD expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 2:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_MIN 和 TS_MAX
    win_min = TS_MIN(a, w)  # [T, N]
    win_max = TS_MAX(a, w)  # [T, N]
    
    # 获取窗口最后一个值（即当前值）
    # 对于窗口大小w，当前值就是a本身
    last_value = a  # [T, N]
    
    # 计算扩散度：max + min - 2 * last
    spread = win_max + win_min - 2 * last_value
    
    return spread


def TS_SPIKEUP_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分最大值变点检测：计算一阶差分最大值前均值 - 一阶差分最大值后均值
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w 行填 NaN
    """
    assert a.dim() == 2, "TS_SPIKEUP_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKEUP_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_DIFF 计算一阶差分
    diff_a = TS_DIFF(a, 1)  # [T, N]
    
    # 复用 TS_MAX_DIFF 但基于一阶差分
    # 需要调整窗口大小，因为一阶差分后长度减少1
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))

    # 对一阶差分应用类似 TS_MAX_DIFF 的逻辑
    if not diff_a.is_contiguous():
        diff_a = diff_a.contiguous()
    
    # 展开一阶差分窗口: [T-diff_win+1, N, diff_win]
    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    
    # 找到一阶差分最大值位置
    max_val, max_idx = win.max(dim=-1)  # [T-diff_win+1, N]
    
    # 计算一阶差分最大值前后均值差
    result = _compute_mean_diff(win, max_idx, diff_win)
    
    # 动态计算需要填充的行数以保持与输入相同的形状
    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_EXTREME_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口极值距当前值最远的点：取 abs(max/current-1) 与 abs(min/current-1) 中较大者对应的位置，计算前后均值差
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_EXTREME_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_EXTREME_DIFF expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 2:
        return _make_nan_tensor(a, (T, N))

    if not a.is_contiguous():
        a = a.contiguous()

    win = a.unfold(dimension=0, size=w, step=1)  # [T-w+1, N, w]
    max_vals, max_idx = win.max(dim=-1)
    min_vals, min_idx = win.min(dim=-1)

    current = win[..., -1]
    denom = current.abs() + 1e-12
    ratio_max = (max_vals - current).abs() / denom
    ratio_min = (min_vals - current).abs() / denom

    use_max = ratio_max >= ratio_min
    chosen_idx = torch.where(use_max, max_idx, min_idx)

    result = _compute_mean_diff(win, chosen_idx, w)
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_EXTREME_SLOPE_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口极值距当前值最远的点：取 abs(max/current-1) 与 abs(min/current-1) 中较大者，计算前后斜率差
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_EXTREME_SLOPE_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_EXTREME_SLOPE_DIFF expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 2:
        return _make_nan_tensor(a, (T, N))

    if not a.is_contiguous():
        a = a.contiguous()

    win = a.unfold(dimension=0, size=w, step=1)
    max_vals, max_idx = win.max(dim=-1)
    min_vals, min_idx = win.min(dim=-1)

    current = win[..., -1]
    denom = current.abs() + 1e-12
    ratio_max = (max_vals - current).abs() / denom
    ratio_min = (min_vals - current).abs() / denom

    use_max = ratio_max >= ratio_min
    chosen_idx = torch.where(use_max, max_idx, min_idx)

    result = _compute_slope_diff(win, chosen_idx, w)
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_EXTREME_VAR_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口极值距当前值最远的点：取 abs(max/current-1) 与 abs(min/current-1) 中较大者，计算前后方差差
    输入: a [T, N] float
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_EXTREME_VAR_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_EXTREME_VAR_DIFF expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 2:
        return _make_nan_tensor(a, (T, N))

    if not a.is_contiguous():
        a = a.contiguous()

    win = a.unfold(dimension=0, size=w, step=1)
    max_vals, max_idx = win.max(dim=-1)
    min_vals, min_idx = win.min(dim=-1)

    current = win[..., -1]
    denom = current.abs() + 1e-12
    ratio_max = (max_vals - current).abs() / denom
    ratio_min = (min_vals - current).abs() / denom

    use_max = ratio_max >= ratio_min
    chosen_idx = torch.where(use_max, max_idx, min_idx)

    result = _compute_var_diff(win, chosen_idx, w)
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_SPIKEUP_SLOPE_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分最大值变点检测：计算一阶差分最大值前后斜率差
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w 行填 NaN
    """
    assert a.dim() == 2, "TS_SPIKEUP_SLOPE_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKEUP_SLOPE_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_DIFF 计算一阶差分
    diff_a = TS_DIFF(a, 1)  # [T, N]
    
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))
    
    if not diff_a.is_contiguous():
        diff_a = diff_a.contiguous()
    
    # 展开一阶差分窗口: [T-diff_win+1, N, diff_win]
    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    
    # 找到一阶差分最大值位置
    max_val, max_idx = win.max(dim=-1)  # [T-diff_win+1, N]
    
    # 计算斜率差
    result = _compute_slope_diff(win, max_idx, diff_win)
    
    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_SPIKEUP_VAR_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分最大值变点检测：计算一阶差分最大值前后方差差
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w 行填 NaN
    """
    assert a.dim() == 2, "TS_SPIKEUP_VAR_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKEUP_VAR_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_DIFF 计算一阶差分
    diff_a = TS_DIFF(a, 1)  # [T, N]
    
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))
    
    if not diff_a.is_contiguous():
        diff_a = diff_a.contiguous()
    
    # 展开一阶差分窗口: [T-diff_win+1, N, diff_win]
    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    
    # 找到一阶差分最大值位置
    max_val, max_idx = win.max(dim=-1)  # [T-diff_win+1, N]
    
    # 计算方差差
    result = _compute_var_diff(win, max_idx, diff_win)
    
    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_SPIKE_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分绝对值最大值变点检测：计算对应位置前均值 - 后均值
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w 行填 NaN
    """
    assert a.dim() == 2, "TS_SPIKE_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKE_DIFF expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))

    diff_a = TS_DIFF(a, 1)
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))

    diff_a = diff_a.contiguous()
    diff_abs = diff_a.abs().contiguous()

    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    win_abs = diff_abs.unfold(dimension=0, size=diff_win, step=1)

    _, spike_idx = win_abs.max(dim=-1)
    result = _compute_mean_diff(win, spike_idx, diff_win)

    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_SPIKE_SLOPE_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分绝对值最大值变点检测：计算对应位置前后斜率差
    输入: a [T, N] float
    """
    assert a.dim() == 2, "TS_SPIKE_SLOPE_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKE_SLOPE_DIFF expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))

    diff_a = TS_DIFF(a, 1)
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))

    diff_a = diff_a.contiguous()
    diff_abs = diff_a.abs().contiguous()

    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    win_abs = diff_abs.unfold(dimension=0, size=diff_win, step=1)

    _, spike_idx = win_abs.max(dim=-1)
    result = _compute_slope_diff(win, spike_idx, diff_win)

    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_SPIKE_VAR_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分绝对值最大值变点检测：计算对应位置前后方差差
    输入: a [T, N] float
    """
    assert a.dim() == 2, "TS_SPIKE_VAR_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKE_VAR_DIFF expects float tensor (NaN fill)"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))

    diff_a = TS_DIFF(a, 1)
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))

    diff_a = diff_a.contiguous()
    diff_abs = diff_a.abs().contiguous()

    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    win_abs = diff_abs.unfold(dimension=0, size=diff_win, step=1)

    _, spike_idx = win_abs.max(dim=-1)
    result = _compute_var_diff(win, spike_idx, diff_win)

    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_SPIKEDOWN_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分最小值变点检测：计算一阶差分最小值前均值 - 一阶差分最小值后均值
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w 行填 NaN
    """
    assert a.dim() == 2, "TS_SPIKEDOWN_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKEDOWN_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_DIFF 计算一阶差分
    diff_a = TS_DIFF(a, 1)  # [T, N]
    
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))
    
    if not diff_a.is_contiguous():
        diff_a = diff_a.contiguous()
    
    # 展开一阶差分窗口: [T-diff_win+1, N, diff_win]
    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    
    # 找到一阶差分最小值位置
    min_val, min_idx = win.min(dim=-1)  # [T-diff_win+1, N]
    
    # 计算一阶差分最小值前后均值差
    result = _compute_mean_diff(win, min_idx, diff_win)
    
    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_SPIKEDOWN_SLOPE_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分最小值变点检测：计算一阶差分最小值前后斜率差
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w 行填 NaN
    """
    assert a.dim() == 2, "TS_SPIKEDOWN_SLOPE_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKEDOWN_SLOPE_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_DIFF 计算一阶差分
    diff_a = TS_DIFF(a, 1)  # [T, N]
    
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))
    
    if not diff_a.is_contiguous():
        diff_a = diff_a.contiguous()
    
    # 展开一阶差分窗口: [T-diff_win+1, N, diff_win]
    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    
    # 找到一阶差分最小值位置
    min_val, min_idx = win.min(dim=-1)  # [T-diff_win+1, N]
    
    # 计算斜率差
    result = _compute_slope_diff(win, min_idx, diff_win)
    
    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_SPIKEDOWN_VAR_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口一阶差分最小值变点检测：计算一阶差分最小值前后方差差
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w 行填 NaN
    """
    assert a.dim() == 2, "TS_SPIKEDOWN_VAR_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_SPIKEDOWN_VAR_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_DIFF 计算一阶差分
    diff_a = TS_DIFF(a, 1)  # [T, N]
    
    diff_win = w - 1
    if diff_win < 2:
        return _make_nan_tensor(a, (T, N))
    
    if not diff_a.is_contiguous():
        diff_a = diff_a.contiguous()
    
    # 展开一阶差分窗口: [T-diff_win+1, N, diff_win]
    win = diff_a.unfold(dimension=0, size=diff_win, step=1)
    
    # 找到一阶差分最小值位置
    min_val, min_idx = win.min(dim=-1)  # [T-diff_win+1, N]
    
    # 计算方差差
    result = _compute_var_diff(win, min_idx, diff_win)
    
    required_padding = T - result.shape[0]
    return F.pad(result, (0, 0, required_padding, 0), value=_get_nan_value(a))


def TS_CURVERATE(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口曲率计算：计算窗口内价格序列的二阶导数（曲率）
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    
    算法：
    1. 计算一阶差分：diff1 = a[t] - a[t-1]
    2. 计算二阶差分：diff2 = diff1[t] - diff1[t-1] = a[t] - 2*a[t-1] + a[t-2]
    3. 曲率 = 二阶差分的绝对值
    解释：衡量价格变化的加速度，正值表示上升趋势加速，负值表示下降趋势加速
    """
    assert a.dim() == 2, "TS_CURVERATE expects [T, N]"
    assert a.is_floating_point(), "TS_CURVERATE expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    # 复用 TS_DIFF 计算一阶差分
    diff1 = TS_DIFF(a, 1)  # [T, N]
    
    # 复用 TS_DIFF 计算二阶差分（一阶差分的差分）
    diff2 = TS_DIFF(diff1, 1)  # [T, N]
    
    # 曲率就是二阶差分，表示价格变化的加速度
    curvature = diff2
    
    return curvature



def TS_CP_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动变点检测：计算变点前均值 - 变点后均值（CUSUM 方法）
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_CP_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_CP_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 使用全局默认参数
    cp_idx = _detect_changepoint(win, w, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)  # [T-w+1, N]
    
    # 计算均值差
    result = _compute_mean_diff(win, cp_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_CP_SLOPE_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动变点检测：计算(最后点到变点的斜率) - (变点到第一点的斜率)
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_CP_SLOPE_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_CP_SLOPE_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 使用全局默认参数
    cp_idx = _detect_changepoint(win, w, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)  # [T-w+1, N]
    
    # 计算斜率差
    result = _compute_slope_diff(win, cp_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_CP_VAR_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动变点检测：计算(变点后一阶差分的方差) - (变点前一阶差分的方差)
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    
    算法：
    - before_var = Var(diff(win[0:cp_idx]))
    - after_var = Var(diff(win[cp_idx:]))
    - 返回 after_var - before_var
    """
    assert a.dim() == 2, "TS_CP_VAR expects [T, N]"
    assert a.is_floating_point(), "TS_CP_VAR expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 使用全局默认参数
    cp_idx = _detect_changepoint(win, w, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)  # [T-w+1, N]
    
    # 计算方差差
    result = _compute_var_diff(win, cp_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_MAX_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口最大值变点检测：计算最大值前均值 - 最大值后均值
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MAX_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_MAX_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 2:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 找到最大值位置
    max_val, max_idx = win.max(dim=-1)  # [out_len, N]
    
    # 计算最大值前后均值差
    result = _compute_mean_diff(win, max_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_MAX_SLOPE_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口最大值变点检测：计算(最后点到最大值的斜率) - (最大值到第一点的斜率)
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MAX_SLOPE_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_MAX_SLOPE_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 找到最大值位置
    max_val, max_idx = win.max(dim=-1)  # [out_len, N]
    
    # 计算斜率差
    result = _compute_slope_diff(win, max_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_MAX_VAR_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口最大值变点检测：计算(最大值后一阶差分的方差) - (最大值前一阶差分的方差)
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MAX_VAR_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_MAX_VAR_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 找到最大值位置
    max_val, max_idx = win.max(dim=-1)  # [out_len, N]
    
    # 计算方差差
    result = _compute_var_diff(win, max_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_MIN_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口最小值变点检测：计算最小值前均值 - 最小值后均值
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MIN_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_MIN_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 2:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 找到最小值位置
    min_val, min_idx = win.min(dim=-1)  # [out_len, N]
    
    # 计算最小值前后均值差
    result = _compute_mean_diff(win, min_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_MIN_SLOPE_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口最小值变点检测：计算(最后点到最小值的斜率) - (最小值到第一点的斜率)
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MIN_SLOPE_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_MIN_SLOPE_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 找到最小值位置
    min_val, min_idx = win.min(dim=-1)  # [out_len, N]
    
    # 计算斜率差
    result = _compute_slope_diff(win, min_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_MIN_VAR_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动窗口最小值变点检测：计算(最小值后一阶差分的方差) - (最小值前一阶差分的方差)
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_MIN_VAR_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_MIN_VAR_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 找到最小值位置
    min_val, min_idx = win.min(dim=-1)  # [out_len, N]
    
    # 计算方差差
    result = _compute_var_diff(win, min_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_CP_VAR_DIFF(a: torch.Tensor, w: int) -> torch.Tensor:
    """
    滚动变点检测：计算(变点后一阶差分的方差) - (变点前一阶差分的方差)
    输入: a [T, N] float
    参数:
        w: 窗口大小
    输出: [T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2, "TS_CP_VAR_DIFF expects [T, N]"
    assert a.is_floating_point(), "TS_CP_VAR_DIFF expects float tensor (NaN fill)"
    
    T, N = a.shape
    if T == 0:
        return a.clone()
    
    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))
    
    if not a.is_contiguous():
        a = a.contiguous()
    
    # 展开窗口: [T-w+1, N, w]
    win = a.unfold(dimension=0, size=w, step=1)
    
    # 使用全局默认参数
    cp_idx = _detect_changepoint(win, w, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)  # [T-w+1, N]
    
    # 计算方差差
    result = _compute_var_diff(win, cp_idx, w)
    
    # 前 w-1 行填充 NaN
    return F.pad(result, (0, 0, w-1, 0), value=_get_nan_value(a))


def TS_CP_VAR_DIFF_CONDITIONAL(a: torch.Tensor, b: torch.Tensor, w: int) -> torch.Tensor:
    """
    条件变点方差差：使用 b 的变点位置，计算 a 的前后方差差

    参数：
        a, b: [T, N] 浮点张量，形状一致
        w: 滚动窗口长度

    返回：[T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2 and b.dim() == 2, "TS_CP_VAR_DIFF_CONDITIONAL expects [T, N] inputs"
    assert a.shape == b.shape, f"shape mismatch: a{tuple(a.shape)}, b{tuple(b.shape)}"
    assert a.is_floating_point() and b.is_floating_point(), "inputs must be float tensors"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))

    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()

    win_a = a.unfold(dimension=0, size=w, step=1)  # [T-w+1, N, w]
    win_b = b.unfold(dimension=0, size=w, step=1)

    cp_idx = _detect_changepoint(win_b, w, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)
    result = _compute_var_diff(win_a, cp_idx, w)

    return F.pad(result, (0, 0, w - 1, 0), value=_get_nan_value(a))


def TS_CP_DIFF_CONDITIONAL(a: torch.Tensor, b: torch.Tensor, w: int) -> torch.Tensor:
    """
    条件变点均值差：使用 b 的变点位置，计算 a 的前后均值差

    返回：[T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2 and b.dim() == 2, "TS_CP_DIFF_CONDITIONAL expects [T, N] inputs"
    assert a.shape == b.shape, f"shape mismatch: a{tuple(a.shape)}, b{tuple(b.shape)}"
    assert a.is_floating_point() and b.is_floating_point(), "inputs must be float tensors"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 2:
        return _make_nan_tensor(a, (T, N))

    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()

    win_a = a.unfold(dimension=0, size=w, step=1)
    win_b = b.unfold(dimension=0, size=w, step=1)

    cp_idx = _detect_changepoint(win_b, w, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)
    result = _compute_mean_diff(win_a, cp_idx, w)

    return F.pad(result, (0, 0, w - 1, 0), value=_get_nan_value(a))


def TS_CP_SLOPE_DIFF_CONDITIONAL(a: torch.Tensor, b: torch.Tensor, w: int) -> torch.Tensor:
    """
    条件变点斜率差：使用 b 的变点位置，计算 a 的前后斜率差

    返回：[T, N]，前 w-1 行填 NaN
    """
    assert a.dim() == 2 and b.dim() == 2, "TS_CP_SLOPE_DIFF_CONDITIONAL expects [T, N] inputs"
    assert a.shape == b.shape, f"shape mismatch: a{tuple(a.shape)}, b{tuple(b.shape)}"
    assert a.is_floating_point() and b.is_floating_point(), "inputs must be float tensors"

    T, N = a.shape
    if T == 0:
        return a.clone()

    w = 1 if w < 1 else (T if w > T else w)
    if w < 3:
        return _make_nan_tensor(a, (T, N))

    if not a.is_contiguous():
        a = a.contiguous()
    if not b.is_contiguous():
        b = b.contiguous()

    win_a = a.unfold(dimension=0, size=w, step=1)
    win_b = b.unfold(dimension=0, size=w, step=1)

    cp_idx = _detect_changepoint(win_b, w, DEFAULT_CUSUM_K, DEFAULT_CUSUM_H)
    result = _compute_slope_diff(win_a, cp_idx, w)

    return F.pad(result, (0, 0, w - 1, 0), value=_get_nan_value(a))


# ============ ZigZag Operators ============

# def TS_ZIGZAG_STATE(high: torch.Tensor, low: torch.Tensor, close: torch.Tensor, threshold: int) -> torch.Tensor:
#     """
#     Computes ZigZag trend state.
#     +1 for uptrend, -1 for downtrend.
#     threshold: integer from 1 to 100, representing percentage.
#     """
#     threshold_pct = float(threshold) / 100.0
#     # JIT core returns (trend, pivots), we only need trend here.
#     trend, _ = _zigzag_core_jit(high, low, close, threshold_pct)
#     return trend

# def TS_ZIGZAG_RELATIVE(high: torch.Tensor, low: torch.Tensor, close: torch.Tensor, threshold: int) -> torch.Tensor:
#     """
#     Computes current price relative to the last ZigZag pivot.
#     (close - pivot) / pivot
#     threshold: integer from 1 to 100, representing percentage.
#     """
#     threshold_pct = float(threshold) / 100.0
#     _, pivots = _zigzag_core_jit(high, low, close, threshold_pct)
    
#     # Avoid division by zero
#     pivots_safe = torch.where(pivots == 0, torch.tensor(1.0, device=pivots.device), pivots)
    
#     relative_pos = (close - pivots_safe) / pivots_safe
#     return relative_pos


# ============ 辅助函数 ============

def _detect_changepoint(win: torch.Tensor, w: int, k: float, h: float) -> torch.Tensor:
    """
    CUSUM 变点检测
    输入: win [out_len, N, w]
    输出: cp_idx [out_len, N] 变点位置索引
    """
    out_len, N, _ = win.shape
    device = win.device
    dtype = win.dtype
    
    # 使用前半段估计基准
    mid = max(1, w // 2)
    front_half = win[:, :, :mid]  # [out_len, N, mid]
    
    # 计算基准均值和标准差
    mu0 = front_half.mean(dim=-1, keepdim=True)  # [out_len, N, 1]
    sigma0 = front_half.std(dim=-1, keepdim=True, unbiased=False)  # [out_len, N, 1]
    
    # 处理标准差过小的情况：使用 MAD
    small_sigma = sigma0 < 1e-12
    if small_sigma.any():
        mad = torch.abs(front_half - mu0).median(dim=-1, keepdim=True).values * 1.4826
        sigma0 = torch.where(small_sigma, mad, sigma0)
        sigma0 = torch.clamp_min(sigma0, 1e-6)
    
    # 标准化整个窗口
    z = (win - mu0) / sigma0  # [out_len, N, w]
    
    # 计算双侧 CUSUM（完全向量化，无循环）
    z_shifted = z - k  # [out_len, N, w]
    z_neg_shifted = -z - k
    
    # 使用累积计算
    s_pos = torch.clamp_min(z_shifted, 0.0)  # 初始化
    s_neg = torch.clamp_min(z_neg_shifted, 0.0)
    
    # 迭代累积（由于依赖前值，这部分仍需循环，但已是最优）
    for i in range(1, w):
        s_pos[:, :, i] = torch.clamp_min(s_pos[:, :, i-1] + z_shifted[:, :, i], 0.0)
        s_neg[:, :, i] = torch.clamp_min(s_neg[:, :, i-1] + z_neg_shifted[:, :, i], 0.0)
    
    # 找到最大 CUSUM 位置
    max_s_pos, idx_pos = s_pos.max(dim=-1)  # [out_len, N]
    max_s_neg, idx_neg = s_neg.max(dim=-1)  # [out_len, N]
    
    # 选择较大的那个方向
    use_pos = max_s_pos >= max_s_neg
    cp_idx = torch.where(use_pos, idx_pos, idx_neg)  # [out_len, N]
    
    return cp_idx


def _compute_mean_diff(win: torch.Tensor, cp_idx: torch.Tensor, w: int) -> torch.Tensor:
    """
    计算变点前后均值差：before_mean - after_mean
    输入: 
        win [out_len, N, w]
        cp_idx [out_len, N]
    输出: [out_len, N]
    """
    out_len, N, _ = win.shape
    device = win.device
    dtype = win.dtype
    
    # 计算累积和用于快速求均值
    cumsum = torch.cat([
        torch.zeros((out_len, N, 1), dtype=dtype, device=device),
        win.cumsum(dim=-1)
    ], dim=-1)  # [out_len, N, w+1]
    
    idx_expanded = cp_idx.unsqueeze(-1)  # [out_len, N, 1]
    
    # 使用 gather 获取对应累积和
    sum_before = torch.gather(cumsum, 2, idx_expanded).squeeze(-1)  # [out_len, N]
    sum_after = cumsum[:, :, -1] - torch.gather(cumsum, 2, idx_expanded + 1).squeeze(-1)
    
    # 计算均值（处理边界情况）
    cnt_before = cp_idx.clamp(min=1).float()
    cnt_after = (w - cp_idx).clamp(min=1).float()
    
    before_mean = sum_before / cnt_before
    after_mean = sum_after / cnt_after
    
    return before_mean - after_mean


def _compute_slope_diff(win: torch.Tensor, cp_idx: torch.Tensor, w: int) -> torch.Tensor:
    """
    计算斜率差：after_slope - before_slope
    输入: 
        win [out_len, N, w]
        cp_idx [out_len, N]
    输出: [out_len, N]
    """
    out_len, N, _ = win.shape
    idx_expanded = cp_idx.unsqueeze(-1)  # [out_len, N, 1]
    
    # 获取关键点的值
    first_val = win[:, :, 0]  # [out_len, N]
    last_val = win[:, :, -1]  # [out_len, N]
    cp_val = torch.gather(win, 2, idx_expanded).squeeze(-1)  # [out_len, N]
    
    # 计算斜率（防止除零）
    # before_slope = (cp_val - first_val) / cp_idx
    # after_slope = (last_val - cp_val) / (w-1 - cp_idx)
    
    cp_idx_float = cp_idx.float()
    dist_before = cp_idx_float.clamp(min=1.0)  # 防止除零
    dist_after = (w - 1 - cp_idx_float).clamp(min=1.0)
    
    before_slope = (cp_val - first_val) / dist_before
    after_slope = (last_val - cp_val) / dist_after
    
    return after_slope - before_slope


def _compute_var_diff(win: torch.Tensor, cp_idx: torch.Tensor, w: int) -> torch.Tensor:
    """
    计算一阶差分方差差：after_var - before_var
    输入: 
        win [out_len, N, w]
        cp_idx [out_len, N]
    输出: [out_len, N]
    """
    out_len, N, _ = win.shape
    device = win.device
    dtype = win.dtype
    
    # 计算一阶差分
    diff = win[:, :, 1:] - win[:, :, :-1]  # [out_len, N, w-1]
    
    # 为每个位置计算前后方差
    # 使用向量化方式：先计算所有可能的累积统计量
    
    # 累积和与累积平方和
    diff_cumsum = torch.cat([
        torch.zeros((out_len, N, 1), dtype=dtype, device=device),
        diff.cumsum(dim=-1)
    ], dim=-1)  # [out_len, N, w]
    
    diff_sq_cumsum = torch.cat([
        torch.zeros((out_len, N, 1), dtype=dtype, device=device),
        (diff * diff).cumsum(dim=-1)
    ], dim=-1)  # [out_len, N, w]
    
    idx_expanded = cp_idx.unsqueeze(-1)  # [out_len, N, 1]
    
    # before: diff[0:cp_idx]
    sum_before = torch.gather(diff_cumsum, 2, idx_expanded).squeeze(-1)
    sum_sq_before = torch.gather(diff_sq_cumsum, 2, idx_expanded).squeeze(-1)
    cnt_before = cp_idx.clamp(min=1).float()
    
    # after: diff[cp_idx:]
    sum_after = diff_cumsum[:, :, -1] - torch.gather(diff_cumsum, 2, idx_expanded).squeeze(-1)
    sum_sq_after = diff_sq_cumsum[:, :, -1] - torch.gather(diff_sq_cumsum, 2, idx_expanded).squeeze(-1)
    cnt_after = (w - 1 - cp_idx).clamp(min=1).float()
    
    # 计算方差: Var = E[x^2] - (E[x])^2
    mean_before = sum_before / cnt_before
    mean_sq_before = sum_sq_before / cnt_before
    var_before = torch.clamp_min(mean_sq_before - mean_before * mean_before, 0.0)
    
    mean_after = sum_after / cnt_after
    mean_sq_after = sum_sq_after / cnt_after
    var_after = torch.clamp_min(mean_sq_after - mean_after * mean_after, 0.0)
    
    return var_after - var_before


