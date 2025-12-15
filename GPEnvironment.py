# GPEnvironment.py
import os
os.environ.setdefault("JOBLIB_TEMP_FOLDER", "/data/jonas.zhou/joblib_tmp")

import random
import math
from typing import Dict, List, Optional, Any

import numpy as np
import torch
from joblib import Parallel, delayed

from FactorTree_Base import FactorTreeEngine, Node
from FactorTree_Mutation import FactorTree_Mutation
from FactorTree_Eval import FactorTree_Eval

from tqdm import tqdm 

# ============== 实用：设随机种子 ============== #
def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ============== GP 主环境 ============== #
class GPEnvironment:
    """
    新版 GP 环境：
    - 使用 FactorTreeEngine + FactorTree_Mutation + FactorTree_Eval
    - 结构、行为基本延续你之前的 clean 版本
      * 指纹去重 / 多样性精英 / 自适应算子权重 / 变异统计 DataFrame
    """

    def __init__(
        self,
        engine: FactorTreeEngine,
        evaluator: FactorTree_Eval,
        *,
        use_joblib: bool = True,
        pop_size: int = 1000,
        generations: int = 5,
        elite_ratio: float = 0.05,
        tournament_k: int = 5,
        n_jobs: Optional[int] = None,
        seed: int = 42,
        fitness_metric: str = "ic",
        save_results: Optional[str] = None,
        early_stop_patience: Optional[int] = 20,
    ) -> None:
        self.gen = engine
        self.eva = evaluator

        self.use_joblib = use_joblib
        self.pop_size = pop_size
        self.generations = generations
        self.elite_ratio = elite_ratio
        self.tournament_k = tournament_k
        self.n_jobs = min(os.cpu_count() or 4, 16) if n_jobs is None else n_jobs
        self.seed = seed
        self.save_results = save_results
        self.early_stop_patience = early_stop_patience

        # 遗传操作集合
        self.ops = [
            "inter_cross",
            "intra_cross",
            "subtree_mut",
            "insert_mut",
            "hoist_mut",
            "shrink_mut",
            "point_mut",
            "swap_func",
            "data_swap",
        ]
        # 早期权重
        self.weights_start = {
            "inter_cross": 0.30, "intra_cross": 0.10,
            "subtree_mut": 0.20, "insert_mut": 0.10,
            "hoist_mut":  0.05, "shrink_mut": 0.05,
            "point_mut":  0.10, "swap_func":  0.05,
            "data_swap":  0.05,
        }
        # 后期权重
        self.weights_end = {
            "inter_cross": 0.10, "intra_cross": 0.05,
            "subtree_mut": 0.10, "insert_mut":  0.10,
            "hoist_mut":   0.10, "shrink_mut": 0.20,
            "point_mut":   0.10, "swap_func":  0.10,
            "data_swap":   0.10,
        }

        # 变异参数
        self.mut_cfg = {"point_prob": 0.2, "data_swap_prob": 0.3}

        # 为 worker 重建一个“结构用引擎”所需的状态
        self.gen_state = {
            "constant_list": list(self.gen.constant_list),
            "data_list": list(self.gen.data_list),
            "function_signatures": dict(self.gen.function_signatures),
            "core_ops_names": set(self.gen.core_ops_list),
            "norm_ops_names": set(self.gen.norm_ops_list),
            "max_depth": self.gen.max_depth,
            "max_proba": self.gen.max_proba,
            "min_proba": self.gen.min_proba,
            "proba_schedule": self.gen.proba_schedule,
        }

        # 适应度定义校验
        self.fitness_metric = str(fitness_metric)
        self._ensure_metric_registered(self.fitness_metric)

        # 自适应算子统计
        self.op_stats = {
            op: {"trials": 0, "improved": 0, "delta_sum": 0.0} for op in self.ops
        }
        self.adapt_beta = 0.5
        self.min_trials_to_use = 50

        set_global_seed(seed)

        # 对外暴露
        self.last_op_stats_df = None    # 最近一代的算子统计
        self.population: List[Node] = []  # 最新种群
        self.best_fitness_history: List[float] = []  # 每代最佳适应度

    # ---------- 适应度名的校验与切换 ---------- #
    def _ensure_metric_registered(self, metric: str) -> None:
        if not hasattr(self.eva, "evaluate_fitness") or not callable(self.eva.evaluate_fitness):
            raise TypeError("evaluator 缺少可调用的 evaluate_fitness(node, metric) 方法。")
        impls = getattr(self.eva, "_fitness_impls", None)
        if not isinstance(impls, dict):
            raise AttributeError("无法从 evaluator 读取已注册的适应度实现（预期属性 _fitness_impls）。")
        if metric not in impls:
            names = ", ".join(sorted(impls.keys()))
            raise KeyError(f"适应度 '{metric}' 未在 evaluator 中注册。可用：[{names}]")

    def set_fitness_metric(self, metric: str) -> None:
        self._ensure_metric_registered(metric)
        self.fitness_metric = str(metric)

    # ---------- 工具：权重、选择 ---------- #
    def _linear_mix_weights(self, gen_idx: int) -> Dict[str, float]:
        # 线性插值
        if self.generations > 1:
            prog = (gen_idx - 1) / (self.generations - 1)
        else:
            prog = 1.0
        base = {
            k: self.weights_start[k] + (self.weights_end[k] - self.weights_start[k]) * prog
            for k in self.ops
        }

        # 叠加自适应：成功率 = improved / trials
        adj = {}
        for op in self.ops:
            s = self.op_stats[op]
            if s["trials"] >= self.min_trials_to_use:
                succ = s["improved"] / max(1, s["trials"])
                adj[op] = (1.0 - self.adapt_beta) + self.adapt_beta * succ
            else:
                adj[op] = 1.0

        w = {op: base[op] * adj[op] for op in self.ops}
        s = sum(w.values())
        if s > 0:
            w = {k: v / s for k, v in w.items()}
        return w

    def _choose_op(self, cur_w: Dict[str, float]) -> str:
        total = sum(cur_w.values())
        r = random.random() * total
        s = 0.0
        for op in self.ops:
            s += cur_w[op]
            if r <= s:
                return op
        return self.ops[-1]

    def _tournament_index(self, fvals: List[float]) -> int:
        cand = random.sample(range(len(fvals)), self.tournament_k)
        return max(cand, key=lambda i: fvals[i])

    # ---------- 单个子代操作（可在 worker 内运行） ---------- #
    @staticmethod
    def _operate_one_child(
        op: str,
        p1: Node,
        p2: Optional[Node],
        gen_state: Dict,
        mut_cfg: Dict,
        seed: int,
    ) -> Node:
        # 每个 worker 自己的随机种子
        random.seed(seed)
        np.random.seed(seed & 0xFFFFFFFF)
        torch.manual_seed(seed & 0xFFFFFFFF)

        # 只为“结构操作”重建一个轻量 Engine（不需要 data_map/func_map）
        g = FactorTreeEngine(
            max_depth=gen_state["max_depth"],
            max_proba=gen_state["max_proba"],
            min_proba=gen_state["min_proba"],
            proba_schedule=gen_state["proba_schedule"],
            rng=None,                   # 用 random 模块
            cache_max_entries=1,        # worker 里不做 eval，所以 cache 不重要
            cache_protected_ratio=0.8,
        )
        g.set_runtime_env(
            data_map={},                # 不需要真实数据，只要 schema
            func_map={},
            constant_list=gen_state["constant_list"],
            function_signatures=gen_state["function_signatures"],
            core_ops_names=gen_state["core_ops_names"],
            norm_ops_names=gen_state["norm_ops_names"],
            data_list=gen_state["data_list"],
            reset_cache=False,
            check=False,                # 不强制检查 data_map
        )
        m = FactorTree_Mutation(g)

        c1 = g.clone_tree(p1)
        if op == "inter_cross":
            assert p2 is not None, "inter_cross 需要两个父本"
            c2 = g.clone_tree(p2)
            m.inter_tree_crossover(c1, c2, mutation_prob=1.0)
            return c1
        if op == "intra_cross":
            m.intra_tree_crossover(c1, mutation_prob=1.0)
            return c1
        if op == "subtree_mut":
            m.subtree_mutation(c1, mutation_prob=1.0)
            return c1
        if op == "insert_mut":
            return m.insert_mutation(c1, mutation_prob=1.0)
        if op == "hoist_mut":
            m.hoist_mutation(c1, mutation_prob=1.0)
            return c1
        if op == "shrink_mut":
            m.shrink_mutation(c1, mutation_prob=1.0)
            return c1
        if op == "swap_func":
            m.swap_func_name_mutation(c1, mutation_prob=1.0)
            return c1
        if op == "data_swap":
            m.data_terminal_swap(c1, mutation_prob=mut_cfg.get("data_swap_prob", 0.3))
            return c1
        # 默认：点变异
        m.point_mutation(c1, mutation_prob=mut_cfg.get("point_prob", 0.2), is_root=True)
        return c1

    def _produce_offspring(self, tasks: List[Dict]) -> List[Node]:
        seed_base = 20230201

        def _one(t: Dict) -> Node:
            seed = seed_base + self.seed * 1000003 + t["task_id"]
            return GPEnvironment._operate_one_child(
                t["op"], t["p1"], t.get("p2"), self.gen_state, self.mut_cfg, seed
            )

        if not self.use_joblib:
            return [_one(t) for t in tqdm(tasks)]
        else:
            return Parallel(n_jobs=self.n_jobs)(delayed(_one)(t) for t in tqdm(tasks))

    # ---------- 去重 & 多样性 ---------- #
    def _fingerprint(self, node: Node) -> str:
        return self.gen.tree_to_string(node)

    def _dedup_and_fill(self, individuals: List[Node]) -> List[Node]:
        seen = set()
        uniq: List[Node] = []
        for nd in individuals:
            k = self._fingerprint(nd)
            if k not in seen:
                seen.add(k)
                uniq.append(nd)

        attempt = 0
        while len(uniq) < self.pop_size and attempt < 10 * self.pop_size:
            attempt += 1
            nd = self.gen.generate_tree(current_depth=1, signature='D')
            if not self.gen.check_tree(nd):
                continue
            k = self._fingerprint(nd)
            if k not in seen:
                seen.add(k)
                uniq.append(nd)
        return uniq[:self.pop_size]

    def _vectorize(self, node: Node, sample_idx=None, min_finite=10):
        v = self.eva.evaluate_tree(node).detach().to("cpu").numpy().ravel()
        if sample_idx is not None:
            v = v[sample_idx]
        m = np.isfinite(v)
        if m.sum() < min_finite:
            return None
        mu = v[m].mean()
        sd = v[m].std()
        if not np.isfinite(sd) or sd <= 1e-12:
            return None
        out = (v - mu) / (sd + 1e-12)
        out[~np.isfinite(out)] = np.nan
        return out

    def _diverse_elites(self, population, fitness_vals, k, corr_thr=0.7, sample_idx=None):
        def _abs_corr_nanaware(a, b, min_common=16):
            m = np.isfinite(a) & np.isfinite(b)
            n = int(m.sum())
            if n < min_common:
                return None
            ax = a[m] - a[m].mean()
            bx = b[m] - b[m].mean()
            den = np.sqrt((ax * ax).sum()) * np.sqrt((bx * bx).sum())
            if not np.isfinite(den) or den <= 0:
                return None
            c = float(np.dot(ax, bx) / den)
            if not np.isfinite(c):
                return None
            return abs(c)

        order = sorted(range(len(fitness_vals)), key=lambda i: fitness_vals[i], reverse=True)
        chosen, vecs = [], []
        for i in order:
            vi = self._vectorize(population[i], sample_idx)
            if vi is None:
                continue
            ok = True
            for vj in vecs:
                c = _abs_corr_nanaware(vi, vj, min_common=16)
                if c is not None and c >= corr_thr:
                    ok = False
                    break
            if ok:
                chosen.append(population[i])
                vecs.append(vi)
                if len(chosen) >= k:
                    break
        if len(chosen) < k:
            rest = [population[i] for i in order if population[i] not in chosen]
            chosen += rest[: (k - len(chosen))]
        return chosen

    def _structural_uniqueness(self, population: List[Node]) -> float:
        keys = [self._fingerprint(nd) for nd in population]
        return len(set(keys)) / max(1, len(keys))

    # ---------- 算子统计 ---------- #
    def _op_stats_df(self, tasks, child_fits, tol=1e-12):
        import pandas as pd

        rows = []
        for t, cf in zip(tasks, child_fits):
            op = t["op"]
            pf = float(t["parent_fit"])
            if np.isfinite(cf) and np.isfinite(pf):
                gain = float(cf - pf)
                improved = (gain > tol)
                valid = True
            else:
                gain = np.nan
                improved = False
                valid = False
            rows.append({"op": op, "gain": gain, "improved": improved, "valid": valid})

        df = pd.DataFrame(rows)
        if df.empty:
            return pd.DataFrame(
                columns=[
                    "n_used",
                    "usage_share",
                    "n_improved",
                    "improve_rate",
                    "valid_rate",
                    "mean_gain_valid",
                    "median_gain_valid",
                    "p75_gain_valid",
                ]
            )

        g = df.groupby("op", sort=False)
        n_used = g.size().rename("n_used")
        usage_share = (n_used / n_used.sum()).rename("usage_share")
        n_improved = g["improved"].sum().rename("n_improved")
        improve_rate = (g["improved"].mean()).rename("improve_rate")
        valid_rate = g["valid"].mean().rename("valid_rate")

        def _nanquantile(s, q):
            v = s.to_numpy()
            v = v[np.isfinite(v)]
            return np.nan if v.size == 0 else float(np.quantile(v, q))

        mean_gain_valid   = g["gain"].apply(lambda s: np.nanmean(s.to_numpy())).rename("mean_gain_valid")
        median_gain_valid = g["gain"].apply(lambda s: _nanquantile(s, 0.5)).rename("median_gain_valid")
        p75_gain_valid    = g["gain"].apply(lambda s: _nanquantile(s, 0.75)).rename("p75_gain_valid")

        out = (
            pd.concat(
                [
                    n_used,
                    usage_share,
                    n_improved,
                    improve_rate,
                    valid_rate,
                    mean_gain_valid,
                    median_gain_valid,
                    p75_gain_valid,
                ],
                axis=1,
            )
            .sort_values(["improve_rate", "n_used"], ascending=[False, False])
        )
        return out

    def save_best_factors(self, filepath="best_factors.json"):
        """保存最佳因子到JSON文件"""
        import json

        if not self.population:
            return

        if not filepath:
            return

        filepath = os.fspath(filepath)
        
        # 评估并排序
        fitness_vals = [self.eva.evaluate_fitness(t, self.fitness_metric) 
                    for t in self.population]
        sorted_idx = np.argsort(fitness_vals)[::-1]  # 降序
        
        # 构建因子列表
        factors = []
        for i, idx in enumerate(sorted_idx[:10]):  # 保存前10个
            tree_expr = self.gen.tree_to_string(self.population[idx])
            fitness = float(fitness_vals[idx])  # 确保是Python float
            
            factors.append({
                'fitness': fitness,
                'string': tree_expr
            })
        
        # 保存为JSON
        with open(filepath, 'w') as f:
            json.dump(factors, f, indent=2, ensure_ascii=False)

    def read_factors(self, filepath: str) -> List[Node]:
        from pathlib import Path
        import json

        nodes: List[Node] = []
        try:
            path = Path(filepath)
            if not path.is_file():
                print(f"[WarmStart] 文件不存在: {filepath}")
                return nodes
            with path.open("r", encoding="utf-8") as fh:
                entries = json.load(fh)
            for entry in entries:
                expr = entry.get("string") if isinstance(entry, dict) else None
                if not expr:
                    continue
                try:
                    node = self.gen.string_to_node(expr)
                except Exception:
                    continue
                if self.gen.check_tree(node):
                    nodes.append(node)
            print(f"[WarmStart] 读取 {filepath} 成功，加载 {len(nodes)} 个因子")
        except Exception as exc:
            print(f"[WarmStart] 读取 {filepath} 失败: {exc}")
        return nodes

    # ---------- 主循环 ---------- #
    def run(self, warm_start_file: str | None = None) -> None:
        warm_nodes: List[Node] = self.read_factors(warm_start_file) if warm_start_file else []

        # 初始化种群 & 去重
        population: List[Node] = [
            self.gen.generate_tree(current_depth=1, signature='D') for _ in range(self.pop_size)
        ]

        if warm_nodes:
            population.extend(self.gen.clone_tree(nd) for nd in warm_nodes)

        population = self._dedup_and_fill(population)
        self.population = population
        self.best_fitness_history = []

        # 评估器
        def eval_pop(pop):
            return [self.eva.evaluate_fitness(t, self.fitness_metric) for t in pop]

        fitness_vals = eval_pop(population)
        current_best = max(fitness_vals)
        self.best_fitness_history.append(current_best)
        best_so_far = current_best
        patience = (
            None
            if self.early_stop_patience is None or self.early_stop_patience <= 0
            else int(self.early_stop_patience)
        )
        no_improve = 0
        print(
            f"Generation 0 (initial): "
            f"best={current_best:.4f}, avg={sum(fitness_vals)/len(fitness_vals):.4f}"
        )

        elite_count = max(1, int(self.pop_size * self.elite_ratio))

        # 主循环
        for gidx in tqdm(range(1, self.generations + 1), desc="Generation", colour="green"):
            # 精英（多样性）
            sample_idx = getattr(self, "_sample_idx", None)
            if sample_idx is None:
                example = self.eva.evaluate_tree(population[0])
                T_flat = int(example.numel())  # 注意是 flatten 后长度
                rng = np.random.RandomState(12345)
                self._sample_idx = rng.choice(T_flat, size=min(1024, T_flat), replace=False)
                sample_idx = self._sample_idx

            elites = self._diverse_elites(
                population, fitness_vals, elite_count, corr_thr=0.5, sample_idx=sample_idx
            )

            # 当前算子权重
            cur_w = self._linear_mix_weights(gidx)

            # 组装任务
            tasks: List[Dict[str, Any]] = []
            needed = self.pop_size - len(elites)
            for task_id in range(needed):
                op = self._choose_op(cur_w)
                if op == "inter_cross":
                    i1 = self._tournament_index(fitness_vals)
                    i2 = self._tournament_index(fitness_vals)
                    if i2 == i1:
                        i2 = self._tournament_index(fitness_vals)
                    p1 = self.gen.clone_tree(population[i1])
                    p2 = self.gen.clone_tree(population[i2])
                    parent_best_fit = max(fitness_vals[i1], fitness_vals[i2])
                    tasks.append(
                        {
                            "op": op,
                            "p1": p1,
                            "p2": p2,
                            "task_id": task_id,
                            "parent_fit": parent_best_fit,
                        }
                    )
                else:
                    idx = self._tournament_index(fitness_vals)
                    p1 = self.gen.clone_tree(population[idx])
                    parent_best_fit = fitness_vals[idx]
                    tasks.append(
                        {
                            "op": op,
                            "p1": p1,
                            "p2": None,
                            "task_id": task_id,
                            "parent_fit": parent_best_fit,
                        }
                    )
            print('组装完成')
            # 产子
            children = self._produce_offspring(tasks)
            print('产子完成')
            # 基本合法性
            for child in children:
                assert self.gen.check_tree(child), f"无效的因子树: {self.gen.tree_to_string(child)}"
            print('合法性检查完成')
            # 子代评估（用于自适应统计）
            child_fits_for_adapt = []
            for child, t in zip(children, tasks):
                cf = self.eva.evaluate_fitness(child, self.fitness_metric)
                child_fits_for_adapt.append(cf)
                stat = self.op_stats[t["op"]]
                stat["trials"] += 1
                if np.isfinite(cf) and np.isfinite(t["parent_fit"]) and cf > t["parent_fit"]:
                    stat["improved"] += 1
                    stat["delta_sum"] += (cf - t["parent_fit"])
            print('子代评估完成')
            # 汇总 & 去重 & 评估
            population = elites + children
            population = population[:self.pop_size]
            population = self._dedup_and_fill(population)
            fitness_vals = eval_pop(population)
            current_best = max(fitness_vals)
            self.best_fitness_history.append(current_best)
            self.population = population

            # 本代算子统计（DataFrame）
            child_fits = fitness_vals[len(elites): len(elites) + len(children)]
            op_stats_df = self._op_stats_df(tasks, child_fits, tol=1e-12)
            self.last_op_stats_df = op_stats_df

            # 打印结构多样性
            div_ratio = self._structural_uniqueness(population)
            print(f"[Diversity] structural uniqueness = {div_ratio:.3f}")

            # 打印算子统计 DataFrame
            df_print = op_stats_df.copy()
            if df_print.shape[0] == 0:
                print("\n[OpStats]\n (empty)")
            else:
                df_print["improve_rate"] = (df_print["improve_rate"] * 100).round(1)
                df_print["valid_rate"]   = (df_print["valid_rate"]   * 100).round(1)
                print("\n[OpStats]\n", df_print.to_string(float_format=lambda x: f"{x: .4f}"))

            # 代信息
            print(
                f"Generation {gidx}: "
                f"best={current_best:.4f}, avg={sum(fitness_vals)/len(fitness_vals):.4f}"
            )

            if patience is not None:
                if current_best > best_so_far + 1e-12:
                    best_so_far = current_best
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(f"[EarlyStop] 连续{patience}代 best fitness 未提升，提前停止。")
                        break

        if isinstance(self.save_results, (str, os.PathLike)) and self.save_results:
            save_path = os.fspath(self.save_results)
            self.save_best_factors(save_path)
            print(f"最佳因子已保存到 {save_path}")

from GPEnvironment_fitness import * 

# ========== / 2. 定义  fitness 函数 ==========

if __name__ == '__main__':


    from Factor_manager import FUNCTION_REGISTER, CORE_OPS_NAMES, NORM_OPS_NAMES, CORE_OPS_NAMES, NORM_OPS_NAMES
    from FactorTree_Base import FactorTreeEngine
    from FactorTree_Eval import FactorTree_Eval

    import pandas as pd
    import numpy as np
    import torch

    from setup import DATA_PTH, TRAIN_START, TRAIN_END

    pth = DATA_PTH

    function_map        = FUNCTION_REGISTER.funcs
    function_signatures = FUNCTION_REGISTER.sigs
    constant_list       = [5, 10, 20, 30]


    # 是否使用多个合约一起挖掘
    use_multicontract = True 
    if use_multicontract:
        try:
            df = pd.read_parquet(f"{pth}/df_gpu_multicontract.parquet")
        except:
            from Factor_warmup import warm_up_input_multicontract, filter_df
            dfs=[]
            for code in ['IM','IC','IF','IH']:
                df_raw = pd.read_parquet(os.path.join(pth,f"{code}.parquet"))
                df_raw['code'] = code
                dfs.append(df_raw)
            df = warm_up_input_multicontract(dfs)
            df = filter_df(df,code_col='code',date_col='trading_date',label_col='plr',drop_last=100,start=TRAIN_START,end=TRAIN_END)
            df.to_parquet(f"{pth}/df_gpu_multicontract.parquet")
    else:
        try:
            df = pd.read_parquet(f"{pth}/df_gpu.parquet")
        except:
            from Factor_warmup import warm_up_input, filter_df
            dfs=[]
            for code in ['IC']:
                df_raw = pd.read_parquet(os.path.join(pth,f"{code}.parquet"))
                df_raw['code'] = code
                dfs.append(df_raw)
            df = warm_up_input(dfs)
            df = filter_df(df,code_col='code',label_col='plr',drop_last=100,)
            df.to_parquet(f"{pth}/df.parquet")

    df = df.query("trading_date < @TRAIN_END and trading_date > @TRAIN_START")
    df = df.dropna(subset=['plr']).dropna(subset=['ret']).head(400_000)
    
    if df['plr'].dropna().shape[0] < 10_000 or df['ret'].dropna().shape[0] < 10_000:
        raise ValueError("df shape is too small")

    device    = 'cuda' if torch.cuda.is_available() else 'cpu'
    data_type = np.float32
    data_map  = {}

    warm_xs = ['signed','hump_price','hump_volume', 's_volume', 's_total_turnover']
    xs = ['open', 'high', 'low', 'close',
                'total_turnover', 'volume', 'open_interest'] 
    # extend to cols with suffix _main, _sub1, sub2
    xs = xs + [col for col in xs] + [col + '_main' for col in xs] + [col + '_sub1' for col in xs] + [col + '_sub2' for col in xs]
    warm_xs = warm_xs + [col+'_main' for col in warm_xs] + [col + '_sub1' for col in warm_xs] + [col + '_sub2' for col in warm_xs]


    for col in xs + warm_xs:
        if col not in df.columns:
            continue
        arr = df[col].to_numpy(copy=False)[:]
        if arr.dtype != data_type:
            arr = arr.astype(data_type, copy=False)
        data_map[col] = (
            torch.from_numpy(arr)
            .contiguous()
            .view(-1, 1)
            .to(device, non_blocking=True)
        )
    # assert shape of data_map are the same
    assert all(data_map[col].shape == data_map['open'].shape for col in data_map)
    
    # 1) 只传结构超参
    eng = FactorTreeEngine(
        max_depth=5,
        max_proba=1,
        min_proba=0.05,
        proba_schedule='exp',
        cache_max_entries=1_000,      # 想调大/调小都在这里改
        cache_protected_ratio=0.1,
    )

    # 2) 在 set_runtime_env 里一次性注入 schema + env
    eng.set_runtime_env(
        data_map=data_map,
        func_map=function_map,
        constant_list=constant_list,
        function_signatures=function_signatures,
        core_ops_names=CORE_OPS_NAMES,
        norm_ops_names=NORM_OPS_NAMES,
    )

    # ========== 1. 构造 target：下一个 open 到 下下个 open 的收益率 ==========
    target_mode = 'plr'

    if target_mode == 'o2o':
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
    
    elif target_mode == 'plr':
        plr = df['plr']
        # transform like datamap 
        plr = torch.from_numpy(plr.to_numpy(copy=False)[:])
        plr = plr.contiguous().view(-1, 1).to(device, non_blocking=True)
        y = plr

    elif target_mode == 'ret':
        ret = df['ret']
        # transform like datamap 
        ret = torch.from_numpy(ret.to_numpy(copy=False)[:])
        ret = ret.contiguous().view(-1, 1).to(device, non_blocking=True)
        y = ret

    # ============================== end 1. ==============================



    evaluator = FactorTree_Eval(
        engine=eng,
        y=y,
        device=device,
        dtype=torch.float32,
        strict_check=True,
        fitness_dict=fitness_dict,
        fitness_cache_entries=1_000,
        fitness_cache_protected_ratio=0.7,
    )

    env = GPEnvironment(
        engine=eng,
        evaluator=evaluator,
        use_joblib=False,
        pop_size=100,
        generations=10,
        elite_ratio=0.05,
        tournament_k=10,
        seed=42,
        fitness_metric="acc_dir_ewm",
        save_results='best_factors.json',
    )

    env.run(warm_start_file='warmup_factors.json')