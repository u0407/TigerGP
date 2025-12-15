"""Island-model wrapper for orchestrating multiple GPEnvironment instances."""

from __future__ import annotations

import math
import os
import gc
import torch
import random
import argparse
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Sequence, Tuple

from joblib import Parallel, delayed

from FactorTree_Base import FactorTreeEngine, Node
from FactorTree_Eval import FactorTree_Eval
from GPEnvironment import GPEnvironment


@dataclass
class IslandConfig:
    """Configuration for a single island."""

    pop_size: int
    generations_per_round: int
    seed: int
    fitness_metric: str
    use_joblib: bool = True
    elite_ratio: Optional[float] = None
    tournament_k: Optional[int] = None
    mutation_overrides: Optional[Dict[str, Any]] = None
    save_results: Optional[str] = None
    early_stop_patience: Optional[int] = None
    warm_start_file: Optional[str] = None


@dataclass
class MigrationConfig:
    """Global migration policy between islands."""

    interval: int = 5
    migrants_per_island: int = 5
    strategy: str = "ring"  # "ring" or "random"
    select: str = "elite"  # "elite" or "random"
    replace: str = "worst"  # "worst" or "random"


@dataclass
class IslandState:
    """Runtime container for an island."""

    env: GPEnvironment
    config: IslandConfig
    history: List[float] = field(default_factory=list)
    warm_used: bool = False


class IslandManager:
    """Coordinator for multiple GPEnvironment islands with migration."""

    def __init__(
        self,
        base_engine: FactorTreeEngine,
        base_evaluator: FactorTree_Eval,
        island_configs: Sequence[IslandConfig],
        migration: MigrationConfig,
        n_jobs: int | None = None,
    ) -> None:
        if not island_configs:
            raise ValueError("island_configs 不能为空")

        self.migration = migration
        self.n_jobs = n_jobs

        self.islands: List[IslandState] = []
        for idx, cfg in enumerate(island_configs):
            # Clone engine and evaluator for each island
            engine = self._clone_engine(base_engine)
            evaluator = self._clone_evaluator(base_evaluator, engine)

            env_kwargs: Dict[str, Any] = {
                "engine": engine,
                "evaluator": evaluator,
                "use_joblib": cfg.use_joblib,
                "pop_size": cfg.pop_size,
                "generations": cfg.generations_per_round,
                "elite_ratio": cfg.elite_ratio if cfg.elite_ratio is not None else 0.05,
                "tournament_k": cfg.tournament_k if cfg.tournament_k is not None else 5,
                "seed": cfg.seed,
                "fitness_metric": cfg.fitness_metric,
                "save_results": cfg.save_results,
                "early_stop_patience": cfg.early_stop_patience,
            }

            env = GPEnvironment(**env_kwargs)
            if cfg.mutation_overrides:
                env.mut_cfg.update(cfg.mutation_overrides)

            self.islands.append(IslandState(env=env, config=cfg))

    @staticmethod
    def _clone_engine(engine: FactorTreeEngine) -> FactorTreeEngine:
        new_engine = FactorTreeEngine(
            max_depth=engine.max_depth,
            max_proba=engine.max_proba,
            min_proba=engine.min_proba,
            proba_schedule=engine.proba_schedule,
            rng=None,
            cache_max_entries=engine._eval_cache.cap_total,
            cache_protected_ratio=
            engine._eval_cache.cap_protected / max(1, engine._eval_cache.cap_total),
        )
        def _clone_value(val):
            try:
                import torch

                if isinstance(val, torch.Tensor):
                    return val.detach().clone()
            except ImportError:
                pass
            return val

        new_engine.set_runtime_env(
            data_map={k: _clone_value(v) for k, v in (engine.data_map or {}).items()},
            func_map=dict(engine.func_map) if engine.func_map else {},
            constant_list=list(engine.constant_list) if engine.constant_list else [],
            function_signatures=dict(engine.function_signatures)
            if engine.function_signatures
            else {},
            core_ops_names=set(engine.core_ops_list),
            norm_ops_names=set(engine.norm_ops_list),
            data_list=list(engine.data_list) if getattr(engine, "data_list", None) else None,
            reset_cache=True,
        )
        return new_engine

    @staticmethod
    def _clone_evaluator(evaluator: FactorTree_Eval, engine: FactorTreeEngine) -> FactorTree_Eval:
        fit_dict = {
            name: {"fn": fn, "args": args}
            for name, (fn, args) in evaluator._fitness_impls.items()
        }
        return FactorTree_Eval(
            engine=engine,
            y=evaluator._Y.clone(),
            device=evaluator.device,
            dtype=evaluator.dtype_torch,
            strict_check=evaluator.strict_check,
            fitness_dict=fit_dict,
            fitness_cache_entries=evaluator._fitness_cache.cap_total,
            fitness_cache_protected_ratio=
            evaluator._fitness_cache.cap_protected / max(1, evaluator._fitness_cache.cap_total),
        )
    
    def _cleanup_memory(self) -> None:
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self, total_rounds: int) -> None:
        for round_idx in range(total_rounds):
            print(f"[IslandManager] Round {round_idx+1}/{total_rounds}")
            self._run_islands_once(round_idx)

            if (round_idx + 1) % self.migration.interval == 0:
                self._perform_migration()
            self._cleanup_memory()

    def _run_islands_once(self, round_idx: int) -> None:
        if self.n_jobs and self.n_jobs != 1:
            Parallel(n_jobs=self.n_jobs)(
                delayed(self._run_and_record)(idx, island, round_idx)
                for idx, island in enumerate(self.islands)
            )
        else:
            for idx, island in enumerate(self.islands):
                self._run_and_record(idx, island, round_idx)

    def _run_and_record(self, island_idx: int, island: IslandState, round_idx: int) -> None:
        cfg = island.config
        round_seed = cfg.seed + 1_000_003 * round_idx + island_idx
        island.env.seed = round_seed
        warm_path = None
        if not island.warm_used and cfg.warm_start_file:
            warm_path = cfg.warm_start_file

        original_save = island.env.save_results
        if isinstance(cfg.save_results, str) and cfg.save_results:
            from pathlib import Path

            base = Path(cfg.save_results)
            template = str(base)
            if "{round" in template or "{island" in template:
                save_path = template.format(round=round_idx + 1, island=island_idx)
            else:
                if base.suffix:
                    save_path = str(base.with_name(f"{base.stem}_epoch_{round_idx+1}_island_{island_idx}{base.suffix}"))
                else:
                    save_path = f"{template}_epoch_{round_idx+1}_island_{island_idx}"
            island.env.save_results = save_path

        island.env.run(warm_start_file=warm_path)

        if isinstance(cfg.save_results, str) and cfg.save_results:
            island.env.save_results = original_save

        if warm_path:
            island.warm_used = True
        island.history.extend(island.env.best_fitness_history)

    def _perform_migration(self) -> None:
        print("[IslandManager] Migration step")
        migrants_info = []
        for idx, island in enumerate(self.islands):
            migrants = self._select_migrants(island)
            migrants_info.append((idx, migrants))

        for idx, migrants in migrants_info:
            target_idx = self._choose_target(idx)
            if target_idx is None:
                continue
            self._apply_migrants(self.islands[target_idx], migrants)

    def _select_migrants(self, island: IslandState) -> List[Node]:
        pop = island.env.population
        if not pop:
            return []
        k = min(self.migration.migrants_per_island, len(pop))
        if self.migration.select == "elite":
            fitness_vals = [
                island.env.eva.evaluate_fitness(node, island.env.fitness_metric) for node in pop
            ]
            ranked = sorted(zip(pop, fitness_vals), key=lambda x: x[1], reverse=True)
            return [
                island.env.gen.clone_tree(nd)
                for nd, _ in ranked[:k]
            ]
        elif self.migration.select == "random":
            return [
                island.env.gen.clone_tree(nd)
                for nd in random.sample(pop, k)
            ]
        else:
            raise ValueError(f"未知 select 策略 {self.migration.select}")

    def _choose_target(self, source_idx: int) -> Optional[int]:
        n = len(self.islands)
        if n <= 1:
            return None
        if self.migration.strategy == "ring":
            return (source_idx + 1) % n
        elif self.migration.strategy == "random":
            candidates = [i for i in range(n) if i != source_idx]
            return random.choice(candidates)
        else:
            raise ValueError(f"未知 strategy 策略 {self.migration.strategy}")

    def _apply_migrants(self, target: IslandState, migrants: List[Node]) -> None:
        if not migrants:
            return
        population = target.env.population
        if not population:
            population.extend(migrants)
            return

        if self.migration.replace == "worst":
            fitness_vals = [
                target.env.eva.evaluate_fitness(node, target.env.fitness_metric) for node in population
            ]
            ranked_idx = sorted(range(len(population)), key=lambda i: fitness_vals[i])
            for idx, migrant in zip(ranked_idx, migrants):
                population[idx] = migrant
        elif self.migration.replace == "random":
            for migrant in migrants:
                idx = random.randrange(len(population))
                population[idx] = migrant
        else:
            raise ValueError(f"未知 replace 策略 {self.migration.replace}")

        target.env.population = target.env._dedup_and_fill(population)


__all__ = [
    "IslandConfig",
    "MigrationConfig",
    "IslandState",
    "IslandManager",
]


if __name__ == "__main__":

    from Factor_manager import FUNCTION_REGISTER, CORE_OPS_NAMES, NORM_OPS_NAMES
    from FactorTree_Base import FactorTreeEngine
    from FactorTree_Eval import FactorTree_Eval

    import numpy as np
    import pandas as pd
    import torch

    from setup import *
    from GPEnvironment import GPEnvironment

    parser = argparse.ArgumentParser(description="Island-model GP runner")
    parser.add_argument("--code", type=str, default="IC", help="合约代码，如 IC/IF/IH 等")
    parser.add_argument("--target-mode", type=str, default="plr", choices=["plr", "ret"], help="目标标签模式")
    args = parser.parse_args()

    function_map = FUNCTION_REGISTER.funcs
    function_signatures = FUNCTION_REGISTER.sigs
    constant_list = [5, 10, 20, 30]

    pth = DATA_PTH

    code = args.code
    target_mode = args.target_mode

    
    try:
        df = pd.read_parquet(os.path.join(pth,f'{code}_gpu.parquet'))
    except:
        raise Exception(f"{code} need warming up")
        
    df = df.query("trading_date < @TRAIN_END and trading_date > @TRAIN_START")
    df = df.dropna(subset=['plr']).dropna(subset=['ret'])

    if df['plr'].dropna().shape[0] < 10_000 or df['ret'].dropna().shape[0] < 10_000:
        raise ValueError("df shape is too small")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    data_type = np.float32
    data_map: Dict[str, torch.Tensor] = {}

    warm_xs = [
        "signed",
        "hump_price",
        "hump_volume",
        "s_volume",
        "s_total_turnover",
    ]

    for col in [
        "open",
        "high",
        "low",
        "close",
        "total_turnover",
        "volume",
        "open_interest",
    ] + warm_xs:
        arr = df[col].to_numpy(copy=False)[:]
        if arr.dtype != data_type:
            arr = arr.astype(data_type, copy=False)
        data_map[col] = (
            torch.from_numpy(arr)
            .contiguous()
            .view(-1, 1)
            .to(device, non_blocking=True)
        )

    assert all(data_map[col].shape == data_map["open"].shape for col in data_map)

    base_engine = FactorTreeEngine(
        max_depth=5,
        max_proba=1,
        min_proba=0.05,
        proba_schedule="exp",
        cache_max_entries=1_000,
        cache_protected_ratio=0.1,
    )

    base_engine.set_runtime_env(
        data_map=data_map,
        func_map=function_map,
        constant_list=constant_list,
        function_signatures=function_signatures,
        core_ops_names=CORE_OPS_NAMES,
        norm_ops_names=NORM_OPS_NAMES,
    )

    plr = df["plr"]
    plr = torch.from_numpy(plr.to_numpy(copy=False)[:])
    y = plr.contiguous().view(-1, 1).to(device, non_blocking=True)

    # ============== GP 环境 ============== #
    from GPEnvironment import fitness_dict
    os.makedirs("./exp", exist_ok=True)
    import time
    tstamp = time.strftime("%Y%m%d_%H%M")

    # ============== GP 环境 ============== #
    from GPEnvironment import fitness_dict
    os.makedirs("./exp", exist_ok=True)
    import time
    tstamp = time.strftime("%Y%m%d_%H%M")

    # ============== Stage 1 : 分目标挖掘 ================
    j = 1 
    for fness in ['acc_dir']:
        base_evaluator = FactorTree_Eval(
            engine=base_engine,
            y=y,
            device=device,
            dtype=torch.float32,
            strict_check=True,
            fitness_dict=fitness_dict,
            fitness_cache_entries=1_000,
            fitness_cache_protected_ratio=0.7,
        )

        
        island_configs = [
            IslandConfig(
                pop_size=300,
                generations_per_round=10,
                seed=SEED + i,
                fitness_metric=fness,
                use_joblib=True,
                elite_ratio=0.05,
                tournament_k=20,
                warm_start_file=(
                    "warmup_factors.json"
                ),
                save_results=f"./exp/code_{code}_fitness_{fness}_{tstamp}.json",   # 保存文件名
                early_stop_patience=30,                        # 早停轮数
            )
            for i in range(4)
        ]

        migration_cfg = MigrationConfig(
            interval=2,
            migrants_per_island=5,
            strategy="ring",
            select="elite",
            replace="worst",
        )

        manager = IslandManager(
            base_engine=base_engine,
            base_evaluator=base_evaluator,
            island_configs=island_configs,
            migration=migration_cfg,
            n_jobs=2,
        )

        manager.run(total_rounds=j)

        del manager, base_evaluator
        gc.collect()


    