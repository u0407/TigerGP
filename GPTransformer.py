from FactorTree_Eval import FactorTreeEngine
import numpy as np
import torch

def load_factors_from_json(filepath,eng):
    """从JSON文件加载因子并转换为树结构"""
    import json
    
    with open(filepath, 'r') as f:
        factors = json.load(f)
    
    print(f"加载了 {len(factors)} 个因子:")
    for i, factor in enumerate(factors[:5]):  # 显示前5个
        print(f"#{i+1} Fitness: {factor['fitness']:.6f}")
        print(f"String: {factor['string']}")
        print()
    
    # 转换字符串为树节点
    trees = []
    
    for factor in factors:
        try:
            tree_node = eng.string_to_node(factor['string'])
            if eng.check_tree(tree_node):
                trees.append({
                    'fitness': factor['fitness'],
                    'string': factor['string'],
                    'tree': tree_node
                })
        except Exception as e:
            print(f"跳过无效表达式: {factor['string']}, 错误: {e}")
    
    return trees


class GPTransformer:
    """封装因子树加载与求值流程的工具类。"""

    def __init__(
        self,
        *,
        function_map,
        function_signatures,
        constant_list,
        core_ops_names,
        norm_ops_names,
        engine=None,
        engine_kwargs=None,
    ):
        default_engine_kwargs = {
            "max_depth": 5,
            "max_proba": 1,
            "min_proba": 0.2,
            "proba_schedule": "exp",
            "cache_max_entries": 50_000,
            "cache_protected_ratio": 0.1,
        }
        if engine is None:
            cfg = default_engine_kwargs.copy()
            if engine_kwargs:
                cfg.update(engine_kwargs)
            engine = FactorTreeEngine(**cfg)

        self.engine = engine
        self.function_map = dict(function_map)
        self.function_signatures = dict(function_signatures)
        self.constant_list = list(constant_list)
        self.core_ops_names = core_ops_names
        self.norm_ops_names = norm_ops_names

        self._factors = {}
        self._factor_meta = {}
        self._env_initialized = False
        self._data_map = None

    def _load_factor(self, idx, factor_def):
        """将单个因子定义转换为树节点并返回元数据。"""
        if "string" not in factor_def:
            raise KeyError("缺少因子表达式 'string'")

        expr = factor_def["string"]
        node = self.engine.string_to_node(expr)
        if not self.engine.check_tree(node):
            raise ValueError(f"因子表达式非法: {expr}")

        meta = {
            "string": expr,
            "fitness": factor_def.get("fitness"),
        }
        return node, meta

    def load(self, filepath, *, key_field=None, data_map=None, reset_env=False):
        """加载 JSON 因子文件，并返回 key -> Node 的映射。"""
        if data_map is not None:
            self._ensure_env(data_map, reset=reset_env)
        elif not self._env_initialized:
            raise RuntimeError("请先准备数据映射并初始化运行环境后再调用 load")

        import json

        with open(filepath, "r") as f:
            raw_factors = json.load(f)

        loaded = {}
        meta = {}
        for idx, factor_def in enumerate(raw_factors):
            try:
                node, info = self._load_factor(idx, factor_def)
            except Exception as exc:
                print(f"跳过因子 #{idx}: {exc}")
                continue

            key_candidates = [
                factor_def.get(key_field) if key_field else None,
                factor_def.get("key"),
                factor_def.get("name"),
                info["string"],
                f"factor_{idx}",
            ]
            for candidate in key_candidates:
                if candidate:
                    key = candidate
                    break
            else:
                key = f"factor_{idx}"

            if key in loaded:
                key = f"{key}_{idx}"

            loaded[key] = node
            meta[key] = info

        self._factors = loaded
        self._factor_meta = meta
        return loaded

    def to_datamap(
        self,
        df,
        *,
        columns,
        tail=None,
        device="cpu",
        dtype=np.float32,
    ):
        """将 DataFrame 转换为 engine 运行所需的数据映射。"""
        target_dtype = np.dtype(dtype)
        data_map = {}

        for col in columns:
            if col not in df.columns:
                continue

            arr = df[col].to_numpy(copy=False)
            if tail is not None:
                arr = arr[-int(tail):]
            arr = np.asarray(arr)
            if arr.dtype != target_dtype:
                arr = arr.astype(target_dtype, copy=False)

            tensor = (
                torch.from_numpy(arr)
                .contiguous()
                .view(-1, 1)
                .to(device, non_blocking=True)
            )
            data_map[col] = tensor

        return data_map

    def _ensure_env(self, data_map, *, reset=False):
        reset_cache = reset or (not self._env_initialized) or (data_map is not self._data_map)
        self.engine.set_runtime_env(
            data_map=data_map,
            func_map=self.function_map,
            constant_list=self.constant_list,
            function_signatures=self.function_signatures,
            core_ops_names=self.core_ops_names,
            norm_ops_names=self.norm_ops_names,
            reset_cache=reset_cache,
        )
        self._env_initialized = True
        self._data_map = data_map

    def to_single_factor(self, datamap, tree_key, *, reset_env=False):
        if tree_key not in self._factors:
            raise KeyError(f"未知因子 key: {tree_key}")

        self._ensure_env(datamap, reset=reset_env)
        with torch.no_grad():
            return self.engine.eval_with_cache(self._factors[tree_key])

    def to_all_factor(self, datamap, *, reset_env=False):
        if not self._factors:
            return {}

        self._ensure_env(datamap, reset=reset_env)
        results = {}
        with torch.no_grad():
            for key, node in self._factors.items():
                results[key] = self.engine.eval_with_cache(node)
        return results


if __name__ == "__main__":
    from Factor_manager import FUNCTION_REGISTER, CORE_OPS_NAMES, NORM_OPS_NAMES
    import pandas as pd

    code = "IM"
    pth = f"/Users/apple/data/{code}"

    function_map = FUNCTION_REGISTER.funcs
    function_signatures = FUNCTION_REGISTER.sigs
    constant_list = [5, 10, 20, 30]

    transformer = GPTransformer(
        function_map=function_map,
        function_signatures=function_signatures,
        constant_list=constant_list,
        core_ops_names=CORE_OPS_NAMES,
        norm_ops_names=NORM_OPS_NAMES,
    )

    df_raw = pd.read_parquet(f"{pth}/{code}_1.parquet")
    columns = [
        "open",
        "high",
        "low",
        "close",
        "total_turnover",
        "volume",
        "open_interest",
    ]
    data_map = transformer.to_datamap(df_raw, columns=columns, tail=240 * 10)

    transformer.load("best_factors.json", data_map=data_map)
    print(f"成功转换 {len(transformer._factors)} 个因子为树结构")

    
    from GPEnvironment import ic_pearson
    open_px = data_map['open']          # [T, 1]
    T, N = open_px.shape

    # 下一个 open:  O_{t+1}
    o_next  = open_px[1:-1]             # [T-2, 1] = O₁..O_{T-2}
    # 下下个 open:  O_{t+2}
    o_next2 = open_px[2:]               # [T-2, 1] = O₂..O_{T-1}

    # 对每个 t (0..T-3): y_t = (O_{t+2} - O_{t+1}) / O_{t+1}
    ret = (o_next2 - o_next) / o_next   # [T-2, 1]

    # 把这 T-2 个标签对齐到 t=0..T-3，最后两行没有未来收益 → NaN
    nan_pad = torch.full((2, N), float('nan'),
                        device=open_px.device,
                        dtype=open_px.dtype)
    y = torch.cat([ret, nan_pad], dim=0)   # [T, 1]

    for key, tree in transformer._factors.items():
        factor_values = transformer.to_single_factor(data_map, key)
        print(f"因子 {key} 值形状: {factor_values.shape}")
        print(ic_pearson(factor_values,y))