from typing import Dict, Iterable, Union, Callable, Tuple, List, Set
import inspect, warnings
import Factor_torch as ops

class FunctionRegistry:
    """
    - funcs: dict[str, callable]，算子名 -> 实现函数
    - sigs:  dict[str, tuple[str, ...]]，算子名 -> 位型签名（如 ('D','D','C')）
      * 'D' 表示“数据/张量位”，'C' 表示“常数/窗口等超参位”
    - check_arity: 是否校验“实现形参个数是否能容纳签名长度”（默认 True）
    - arity_warn_only: 不匹配时仅告警（True）或直接抛错（False）
    """
    def __init__(self, funcs: dict, sigs: dict,
                 *,
                 check_arity: bool = True,
                 arity_warn_only: bool = True):
        self.funcs = dict(funcs)
        self.sigs  = {k: tuple(v) for k, v in sigs.items()}
        self.check_arity = check_arity
        self.arity_warn_only = arity_warn_only
        self._validate()

    # ---- 公共接口 ----
    def get_signature(self, name: str):
        return self.sigs[name]

    def get_impl(self, name: str):
        return self.funcs[name]

    def names(self):
        return list(self.funcs.keys())

    # ---- 内部校验 ----
    def _validate(self):
        # 1) 键集合一致
        key_f = set(self.funcs.keys())
        key_s = set(self.sigs.keys())
        if key_f != key_s:
            only_f = key_f - key_s
            only_s = key_s - key_f
            msg = []
            if only_f:
                msg.append(f"实现中多出的算子: {sorted(only_f)}")
            if only_s:
                msg.append(f"签名中多出的算子: {sorted(only_s)}")
            raise ValueError("FunctionRegistry 键集合不一致: " + "; ".join(msg))

        # 2) 签名 token 合法性
        for name, sig in self.sigs.items():
            if not all(t in ("D", "C") for t in sig):
                raise ValueError(f"签名仅允许 'D'/'C'，发现{name}: {sig}")

        # 3) 形参个数与签名长度（可选）
        if not self.check_arity:
            return

        for name in sorted(self.funcs.keys()):
            impl = self.funcs[name]
            expected = len(self.sigs[name])

            try:
                fn_sig = inspect.signature(impl)
            except (TypeError, ValueError):
                # 内建/C 扩展可能拿不到签名，跳过
                continue

            params = list(fn_sig.parameters.values())
            has_var = any(p.kind in (inspect.Parameter.VAR_POSITIONAL,
                                     inspect.Parameter.VAR_KEYWORD)
                          for p in params)

            # 位置参数槽位（包含 position-only 与 position-or-keyword）
            pos_params = [p for p in params if p.kind in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD
            )]
            required_pos = sum(1 for p in pos_params
                               if p.default is inspect._empty)
            total_pos = len(pos_params)

            ok = True
            err_msg = ""

            if not has_var:
                # 没有 *args：需要 expected 落在 [required_pos, total_pos] 区间内
                if expected < required_pos:
                    ok = False
                    err_msg = (f"{name}: 实现至少需要 {required_pos} 个位置形参，"
                               f"但签名长度为 {expected}（位型: {self.sigs[name]}）")
                elif expected > total_pos:
                    ok = False
                    err_msg = (f"{name}: 实现仅有 {total_pos} 个位置形参，"
                               f"不足以接受签名长度 {expected}（位型: {self.sigs[name]}）")
                elif expected != total_pos:
                    # 在可接受区间但不完全相等：给提示（例如实现里有默认值 window=20）
                    msg = (f"{name}: 形参槽位({total_pos})与签名长度({expected})不完全相等，"
                           "但可通过默认值兼容；请确认这是有意设计。")
                    if self.arity_warn_only:
                        warnings.warn(msg)
                    else:
                        ok = False
                        err_msg = msg
            else:
                # 有 *args/**kwargs：放宽，但若固定位置槽位过少仍提醒
                if total_pos < expected:
                    msg = (f"{name}: 使用了可变参数，但固定位置槽位({total_pos}) < 签名长度({expected})；"
                           "确保调用时按位置提供的参数与签名一致。")
                    if self.arity_warn_only:
                        warnings.warn(msg)
                    else:
                        ok = False
                        err_msg = msg

            if not ok:
                if self.arity_warn_only:
                    warnings.warn(err_msg)
                else:
                    raise TypeError(err_msg)

def _build_registry_from_groups(
    groups: Dict[Tuple[str, ...], Iterable[Union[str, Callable]]],
    *,
    namespace_for_strings=ops,      # 若组里写了字符串名，从这里取同名实现
    strict_name_match: bool = True  # 字符串名与实现 __name__ 不一致时是否报错
):
    """把 {sig_tuple: [fn 或 'NAME', ...]} 展开为 (function_signatures, function_map)，并构建注册表。"""
    # 合法性检查 + 展开
    function_signatures: Dict[str, Tuple[str, ...]] = {}
    function_map: Dict[str, Callable] = {}

    for sig_tuple, items in groups.items():
        sig = tuple(sig_tuple)
        if not all(t in ("D", "C") for t in sig):
            raise ValueError(f"非法签名 token: {sig}（仅支持 'D'/'C'）")

        for item in items:
            if callable(item):
                fn = item
                name = getattr(fn, "__name__", None)
                if not name:
                    raise TypeError(f"无法从函数对象获取名称：{fn}")
            elif isinstance(item, str):
                if not hasattr(namespace_for_strings, item):
                    raise AttributeError(f"在 {namespace_for_strings} 中找不到名为 '{item}' 的实现")
                fn = getattr(namespace_for_strings, item)
                if not callable(fn):
                    raise TypeError(f"'{item}' 不是可调用对象")
                name = item
                if strict_name_match and getattr(fn, "__name__", None) != name:
                    raise ValueError(f"名称不一致：声明 '{name}', 实现 __name__='{getattr(fn,'__name__',None)}'")
            else:
                raise TypeError(f"不支持的条目类型：{type(item)}，应为函数或字符串")

            if name in function_map:
                raise ValueError(f"重复的算子名：{name}（在多个分组中出现）")

            function_map[name] = fn
            function_signatures[name] = sig

    # 构建注册表（沿用你已有的 FunctionRegistry）
    registry = FunctionRegistry(
        funcs=function_map,
        sigs=function_signatures,
        check_arity=True,
        arity_warn_only=False
    )
    return registry, function_signatures, function_map


# 只维护这一处：每组一个“位型签名” -> 若干函数（可用函数对象，或完全相同的字符串名）
SIG_GROUPS: Dict[Tuple[str, ...], List[Union[str, Callable]]] = {
    # (D,D)->D
    ("D","D"): [
        ops.ADD, ops.SUB, ops.MUL, ops.DIV,
        ops.MOD, ops.MAX, ops.MIN,
        ops.HYPOT, ops.COPYSIGN,
        ops.EQ, ops.GT, # ops.GE, ops.LT, ops.LE,
    ],

    # (D)->D
    ("D",): [
        ops.SQRT, ops.SQUARE, ops.ABS, ops.NEG, ops.SIGN,
        ops.SIN, ops.COS, # ops.TAN,
        # ops.SINH, ops.COSH,
        # ops.ATAN, ops.ASIN, ops.ACOS
        # ops.ASINH, ops.ACOSH, ops.ATANH,
        ops.EXP, # ops.EXPM1, 
        ops.LOG,
         ops.LOG1P,
        ops.RECIPROCAL, 
        ops.RELU,ops.SIGMOID,
        ops.FLOOR,
        ops.TANH, 
    ],

    # (D,C)->D
    ("D","C"): [
        # 不含滚动窗口
        ops.TS_LAG, ops.TS_DIFF, ops.TS_PCTCHG, ops.TS_LOGDIFF,

        # 含滚动窗口
        ops.TS_SUM, ops.TS_MEAN, ops.TS_MEDIAN,
        ops.TS_MAX, ops.TS_MIN, 
        ops.TS_VAR, ops.TS_STD, ops.TS_ZSCORE, ops.TS_PAD_ZSCORE, ops.TS_PAD_ZSCORE_dx, ops.TS_PP_MEAN, ops.TS_MINMAX, ops.TS_SHORTLONG, ops.TS_RANK,
        
        # 变点检测算子
        ops.TS_CP_DIFF, ops.TS_CP_SLOPE_DIFF, ops.TS_CP_VAR_DIFF,
        
        # 极值变点检测算子
        ops.TS_MAX_DIFF, ops.TS_MAX_SLOPE_DIFF, ops.TS_MAX_VAR_DIFF,
        ops.TS_MIN_DIFF, ops.TS_MIN_SLOPE_DIFF, ops.TS_MIN_VAR_DIFF,
        ops.TS_EXTREME_DIFF, ops.TS_EXTREME_SLOPE_DIFF, ops.TS_EXTREME_VAR_DIFF,
        
        # 一阶差分极值变点检测算子
        ops.TS_SPIKEUP_DIFF, ops.TS_SPIKEUP_SLOPE_DIFF, ops.TS_SPIKEUP_VAR_DIFF,
        ops.TS_SPIKEDOWN_DIFF, ops.TS_SPIKEDOWN_SLOPE_DIFF, ops.TS_SPIKEDOWN_VAR_DIFF,
        ops.TS_SPIKE_DIFF, ops.TS_SPIKE_SLOPE_DIFF, ops.TS_SPIKE_VAR_DIFF,

        # 其他算子
        ops.TS_MONO, ops.TS_SPREAD, ops.TS_CURVERATE,
        ops.TS_BANDPASS,

    ],

    ("D","D","C"): [
        ops.TS_CORR,
        ops.TS_CP_VAR_DIFF_CONDITIONAL,
        ops.TS_CP_SLOPE_DIFF_CONDITIONAL,
        ops.TS_CP_DIFF_CONDITIONAL,
        ops.TS_RESID,
        ops.TS_BETA,
        ops.TS_ALPHA,
    ],

}

# 生成注册表 + 导出 signatures / map（保持旧变量名以兼容其它模块）
FUNCTION_REGISTER, function_signatures, function_map = _build_registry_from_groups(SIG_GROUPS)

# Define operator categories
CORE_OPS_NAMES: Set[str] = set(function_map.keys())

NORM_OPS_NAMES: Set[str] = {
    "TS_ZSCORE",
    "TS_PAD_ZSCORE",
    "TS_SHORTLONG",
}