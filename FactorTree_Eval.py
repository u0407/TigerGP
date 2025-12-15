import inspect
from collections import OrderedDict
from typing import Dict, Callable, Any, Optional, Union, Tuple

import torch
from FactorTree_Base import Node, FactorTreeEngine


"""
评估系统专门用于量化因子的计算和适应度评估：


"""

class _SLRUCache:
    """
    简单双段 LRU，用于缓存 fitness 结果：
    - key: str（例如 'ADD(open,close)|ic'）
    - value: Any（这里一般是 float）
    """
    def __init__(self, max_entries: int = 10_000, protected_ratio: float = 0.8) -> None:
        assert 0.0 < protected_ratio < 1.0
        self.cap_total = int(max_entries)
        self.cap_protected = max(1, int(self.cap_total * protected_ratio))
        self.cap_probation = max(1, self.cap_total - self.cap_protected)
        self._probation: "OrderedDict[str, Any]" = OrderedDict()
        self._protected: "OrderedDict[str, Any]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._probation) + len(self._protected)

    def clear(self) -> None:
        self._probation.clear()
        self._protected.clear()

    def get(self, key: str) -> Optional[Any]:
        t = self._protected.get(key)
        if t is not None:
            self._protected.move_to_end(key)
            return t
        t = self._probation.get(key)
        if t is not None:
            self._probation.pop(key, None)
            self._protected[key] = t
            self._evict()
            return t
        return None

    def put(self, key: str, value: Any) -> None:
        if key in self._protected:
            self._protected[key] = value
            self._protected.move_to_end(key)
            return
        if key in self._probation:
            self._probation[key] = value
            self._probation.move_to_end(key)
            return
        self._probation[key] = value
        self._evict()

    def _evict(self) -> None:
        while len(self._protected) > self.cap_protected:
            self._protected.popitem(last=False)
        while len(self._probation) > self.cap_probation:
            self._probation.popitem(last=False)
        while len(self) > self.cap_total:
            if self._probation:
                self._probation.popitem(last=False)
            elif self._protected:
                self._protected.popitem(last=False)
            else:
                break


class FactorTree_Eval:
    """
    因子树适应度评估器（配合 FactorTreeEngine 使用）——torch only 版本：

    - 所有 data_y / data_map 都要求是 torch.Tensor[T, N]。
    - X 通过 engine.eval_with_cache(node) 计算（支持结构哈希 + SLRU 子树缓存）。
    - 只缓存 (tree_expr, metric) -> fitness_score，用 tree_to_string(node) 做 key。
    - fitness 注册形式：
        fitness_dict = {
            "ic": {"fn": ic_func, "args": (extra_arg1, ...)},
            "sharpe": {"fn": sharpe_func},
        }
      要求 fn(X: Tensor[T,N], Y: Tensor[T,N], *args) -> float
    """

    def __init__(
        self,
        engine: FactorTreeEngine,
        *,
        y: torch.Tensor,     # label，必须是 [T, N] Tensor
        device: Optional[Union[str, torch.device]] = None,
        dtype: Union[str, torch.dtype] = torch.float32,
        strict_check: bool = True,
        # fitness 注册
        fitness_dict: Optional[Dict[str, Dict[str, Any]]] = None,
        # fitness 缓存（SLRU）
        fitness_cache_entries: int = 50_000,
        fitness_cache_protected_ratio: float = 0.8,
    ) -> None:
        self.g = engine
        self.device = torch.device(device) if device is not None else None
        self.strict_check = bool(strict_check)
        self.dtype_torch: torch.dtype = self._normalize_float_dtype(dtype)

        # 从 engine 拿 data_map，仅用于 shape 校验和参考
        if self.g.data_map is None:
            raise ValueError("FactorTreeEngine.data_map 为空，请先调用 set_runtime_env。")
        self._dm: Dict[str, torch.Tensor] = self.g.data_map

        if self.strict_check:
            self._check_data_map_torch(self._dm)

        # 绑定 label Y：要求 torch.Tensor[T, N]
        if not isinstance(y, torch.Tensor):
            raise TypeError(f"y 必须是 torch.Tensor，当前是 {type(y)}")
        if y.ndim != 2:
            raise ValueError(f"y 期望为 2D [T,N]，当前 shape={tuple(y.shape)}")

        if self.strict_check:
            self._check_label_shape(self._dm, y)

        # 按 device/dtype 规范化 Y
        if self.device is not None and y.device != self.device:
            y = y.to(self.device)
        if y.dtype != self.dtype_torch:
            y = y.to(self.dtype_torch)
        self._Y: torch.Tensor = y

        # fitness 注册
        self._fitness_impls: Dict[str, Tuple[Callable, Tuple[Any, ...]]] = {}
        if fitness_dict:
            self._register_fitness_from_dict(fitness_dict)

        # fitness SLRU
        self._fitness_cache = _SLRUCache(
            max_entries=fitness_cache_entries,
            protected_ratio=fitness_cache_protected_ratio,
        )
        self._fit_hits = 0
        self._fit_misses = 0

    # ---------- 公共：缓存统计 ----------
    def fitness_cache_stats(self) -> Dict[str, int]:
        return {
            "entries": len(self._fitness_cache),
            "hits": self._fit_hits,
            "misses": self._fit_misses,
        }

    def clear_fitness_cache(self) -> None:
        self._fitness_cache.clear()
        self._fit_hits = 0
        self._fit_misses = 0

    # ---------- fitness 注册 ----------
    def _register_fitness_from_dict(self, fd: Dict[str, Dict[str, Any]]) -> None:
        """
        fd: {name: {"fn": callable, "args": (可选 tuple/list)}}
        要求 fn(X, Y, *args) -> float
        """
        for name, item in fd.items():
            if not isinstance(item, dict) or "fn" not in item:
                raise TypeError(f"fitness_dict[{name!r}] 需包含键 'fn'")
            fn = item["fn"]
            args = item.get("args", ())
            if not callable(fn):
                raise TypeError(f"fitness {name!r}.fn 必须是可调用对象")
            if not isinstance(args, (tuple, list)):
                raise TypeError(f"fitness {name!r}.args 需为 tuple/list")

            # 粗略签名检查：至少 2 个位置参数（X,Y），或接受 *args
            try:
                sig = inspect.signature(fn)
                pos_params = [
                    p for p in sig.parameters.values()
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
                ]
                has_var = any(
                    p.kind == inspect.Parameter.VAR_POSITIONAL
                    for p in sig.parameters.values()
                )
                if (len(pos_params) < 2) and (not has_var):
                    raise TypeError(
                        f"fitness {name!r} 期望至少 2 个位置参数（X,Y），当前签名: {sig}"
                    )
            except (TypeError, ValueError):
                # 拿不到签名的就不强行检查
                pass

            self._fitness_impls[name] = (fn, tuple(args))

    # ---------- 对外：计算 fitness ----------
    def evaluate_fitness(self, node: Node, metric: str) -> float:
        """
        用已注册的 metric 计算给定树 node 的适应度：
          - metric: 已在 fitness_dict 注册的名字
          - X: engine.eval_with_cache(node) -> Tensor[T,N]
          - Y: self._Y（构造时绑定）
        结果对 (tree_expr, metric) 做 SLRU 缓存，tree_expr = engine.tree_to_string(node)
        """
        if metric not in self._fitness_impls:
            all_names = sorted(self._fitness_impls.keys())
            raise KeyError(f"未知适应度 '{metric}'；已注册: {all_names}")

        tree_expr = self.g.tree_to_string(node)
        fit_key = f"{tree_expr}|{metric}"

        cached = self._fitness_cache.get(fit_key)
        if cached is not None:
            self._fit_hits += 1
            return float(cached)

        try:
            X = self.evaluate_tree(node)  # Tensor[T,N]
        except Exception as e:
            # 打印节点字符串信息并重新抛出异常
            node_str = self.g.tree_to_string(node)
            print(f"错误: evaluate_tree 失败")
            print(f"节点字符串: {node_str}")
            print(f"节点类型: {type(node).__name__}")
            print(f"异常信息: {str(e)}")
            raise e
        
        fn, args = self._fitness_impls[metric]
        score = float(fn(X, self._Y, *args))

        self._fitness_cache.put(fit_key, score)
        self._fit_misses += 1
        return score

    # ---------- 对外：计算因子值 ----------
    def evaluate_tree(
        self,
        node: Node,
        *,
        check_tree: Optional[bool] = None,
    ) -> torch.Tensor:
        """
        计算某棵树对应的因子值 X:
          - 返回 torch.Tensor[T, N]
          - 内部直接调用 engine.eval_with_cache(node)
        """
        do_check = self.strict_check if check_tree is None else bool(check_tree)
        if do_check and hasattr(self.g, "check_tree") and (not self.g.check_tree(node)):
            raise ValueError("check_tree 失败：树结构/签名不合法")

        with torch.no_grad():
            out = self.g.eval_with_cache(node)

        # 归一化为 [T,N]，并对齐 device/dtype
        if not isinstance(out, torch.Tensor):
            raise TypeError(f"engine.eval_with_cache 返回类型错误: {type(out)}")
        if out.ndim == 1:
            out = out.unsqueeze(1)
        elif out.ndim != 2:
            raise ValueError(f"期望 [T,N] Tensor，当前 shape={tuple(out.shape)}")

        if self.device is not None and out.device != self.device:
            out = out.to(self.device)
        if out.dtype != self.dtype_torch:
            out = out.to(self.dtype_torch)
        return out

    # ---------- 内部：简单检查 ----------
    @staticmethod
    def _normalize_float_dtype(dt) -> torch.dtype:
        if isinstance(dt, torch.dtype):
            return torch.float64 if dt == torch.float64 else torch.float32
        s = str(dt).lower()
        return torch.float64 if ("64" in s or "f8" in s) else torch.float32

    @staticmethod
    def _check_data_map_torch(dm: Dict[str, torch.Tensor]) -> None:
        if not all(isinstance(v, torch.Tensor) for v in dm.values()):
            bad = [k for k, v in dm.items() if not isinstance(v, torch.Tensor)]
            raise TypeError(f"data_map 必须全为 torch.Tensor，发现: {bad}")
        shapes = {tuple(v.shape) for v in dm.values()}
        if len(shapes) != 1:
            raise ValueError(
                f"data_map 形状不一致: {[(k, tuple(v.shape)) for k, v in dm.items()]}"
            )
        bad2d = [k for k, v in dm.items() if v.ndim != 2]
        if bad2d:
            raise ValueError(f"data_map 中存在非 2D 字段: {bad2d}（期望 [T,N]）")

    @staticmethod
    def _check_label_shape(dm: Dict[str, torch.Tensor], y: torch.Tensor) -> None:
        any_shape = next(iter(dm.values())).shape
        if tuple(y.shape) != tuple(any_shape):
            raise ValueError(
                f"label 形状 {tuple(y.shape)} 与 data_map 形状 {tuple(any_shape)} 不一致"
            )
