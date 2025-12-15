import re
import random
import numpy as np
from collections import deque, OrderedDict
from typing import Any
import torch 

class Node:
    """
    表示树的节点。
    value: 函数名 / 数据字段名 / 常数(int)
    children: 子节点列表
    """
    __slots__ = ("value", "children", "_h")  # _h: 结构哈希缓存
    def __init__(self, value, children=None):
        self.value = value
        self.children = children if children else []
        self._h = None  # 结构哈希（延迟计算）
    def __repr__(self):
        return f"Node({self.value!r}, children={len(self.children)})"


class _SLRUCache:
    """
    简单两段式 LRU：
      - 新条目先进 probation 段；
      - 命中 probation 时提升到 protected 段；
      - protected 命中只更新为 MRU；
    控制总 entry 数量，避免 eval 缓存无限长导致内存 / 显存爆炸。
    """
    def __init__(self, max_entries: int = 10_000, protected_ratio: float = 0.8) -> None:
        assert 0.0 < protected_ratio < 1.0
        self.cap_total      = int(max_entries)
        self.cap_protected  = max(1, int(self.cap_total * protected_ratio))
        self.cap_probation  = max(1, self.cap_total - self.cap_protected)

        # key: 任意可 hash（这里是 int 结构哈希）；value: 任意（Tensor / int 等）
        self._probation: "OrderedDict[Any, Any]" = OrderedDict()
        self._protected: "OrderedDict[Any, Any]" = OrderedDict()

    def __len__(self) -> int:
        return len(self._probation) + len(self._protected)

    def clear(self) -> None:
        self._probation.clear()
        self._protected.clear()

    def get(self, key: Any) -> Any:
        """命中 protected：更新为 MRU；命中 probation：提升到 protected。"""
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

    def put(self, key: Any, value: Any) -> None:
        """写入：命中更新顺序；未命中新建到 probation。"""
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
        """先保持两段容量不超阈；再保证总容量不超 cap_total。"""
        # 控制 protected 段
        while len(self._protected) > self.cap_protected:
            self._protected.popitem(last=False)   # 丢弃最旧 protected

        # 控制 probation 段
        while len(self._probation) > self.cap_probation:
            self._probation.popitem(last=False)   # 丢弃最旧 probation

        # 兜底控制总容量
        while len(self) > self.cap_total:
            if self._probation:
                self._probation.popitem(last=False)
            elif self._protected:
                self._protected.popitem(last=False)
            else:
                break


class FactorTreeEngine:
    """ 生成、操作、校验与解析因子树的工具类。 """

    # 预编译的 tokenizer（标识符/数字/括号/逗号）
    _TOKEN = re.compile(r"\s*([A-Za-z_]\w*|\d+|[(),])")

    def __init__(
        self,
        max_depth,
        max_proba,
        min_proba,
        proba_schedule,
        rng=None,
        cache_max_entries: int = 10_000,
        cache_protected_ratio: float = 0.8,
    ):
        """
        初始化因子树引擎。

        参数说明：
        - max_depth:       生成树允许的最大深度（根节点深度=1）。
        - max_proba:       根节点生成函数时的概率上界。
        - min_proba:       叶节点处生成函数时的概率下界。
        - proba_schedule:  函数生成概率随深度衰减的方式，支持 "linear"/"exp"/"log"。
        - rng:             可选随机数生成器；默认使用全局 random。
        - cache_max_entries:    求值缓存的最大条目数。
        - cache_protected_ratio: 缓存中 protected 段占总容量的比例。

        结构超参数在此配置，常数/函数/数据的运行环境需通过 set_runtime_env 设置。
        """
        assert 1 <= max_depth
        assert 0 < min_proba <= max_proba <= 1
        if proba_schedule not in ("linear", "exp", "log"):
            raise ValueError(f"未知 schedule: {proba_schedule}")

        self.max_depth = int(max_depth)
        self.max_proba = float(max_proba)
        self.min_proba = float(min_proba)
        self.proba_schedule = proba_schedule
        self.rng = rng or random

        if self.max_depth == 1:
            self.proba_span = np.array([self.max_proba], dtype=float)
        else:
            if proba_schedule == 'linear':
                self.proba_span = np.linspace(min_proba, max_proba, max_depth)[::-1]
            elif proba_schedule == 'exp':
                self.proba_span = np.log(np.linspace(np.exp(min_proba), np.exp(max_proba), max_depth))[::-1]
            elif proba_schedule == 'log':
                self.proba_span = np.exp(np.linspace(np.log(min_proba), np.log(max_proba), max_depth))[::-1]

        # schema / env：全部在 set_runtime_env 里赋值
        self.constant_list = None
        self.constant_set = None

        self.function_signatures = None  # {func: ['D','C',...]}
        self.ops_list = []
        self.core_ops_list = []
        self.norm_ops_list = []
        self.arity = {}

        self.data_list = None
        self.data_set = None

        self.data_map = None
        self.func_map = None

        # 求值缓存：固定使用 SLRU，有容量上限
        self._eval_cache = _SLRUCache(
            max_entries=cache_max_entries,
            protected_ratio=cache_protected_ratio,
        )

    # ---------- 运行时环境 ----------

    def set_runtime_env(
        self,
        data_map: dict,
        func_map: dict,
        constant_list: list,
        function_signatures: dict,
        core_ops_names: set,
        norm_ops_names: set,
        data_list = None,
        reset_cache: bool = True,
        check: bool = True,
    ):
        """
        绑定“完整运行环境”：
          - data_map:   变量名 -> 数据
          - func_map:   函数名 -> 可调用
          - constant_list: 允许使用的整数常数集合
          - function_signatures: {func_name: ['D','C',...]} 算子签名
          - data_list: 若为 None，则由 data_map.keys() 推断；否则使用显式列表

        check=True 时会做一系列类型 & 重名检查；
        reset_cache=True 时视为全新环境，会清空 eval 缓存。
        """
        # ---- 校验 & 建立 schema ----
        if check:
            # function_signatures 基本合法性
            assert all(isinstance(k, str) for k in function_signatures)
            assert all(
                all(t in ("D", "C") for t in sig)
                for sig in function_signatures.values()
            )

            # 常数列表合法性
            if any("C" in sig for sig in function_signatures.values()):
                if not constant_list:
                    raise ValueError("签名包含 C，但 constant_list 为空")
            assert all(
                isinstance(x, int) and not isinstance(x, bool) for x in constant_list
            )

        # 常数
        self.constant_list = list(constant_list)
        self.constant_set = set(self.constant_list)

        # 函数签名 & 算子集合
        self.function_signatures = dict(function_signatures)
        self.ops_list = list(self.function_signatures.keys())
        self.core_ops_list = list(core_ops_names)
        self.norm_ops_list = list(norm_ops_names)
        self.arity = {k: len(v) for k, v in self.function_signatures.items()}

        # 数据 schema
        if data_list is None:
            data_list = list(data_map.keys())
        else:
            # 如果显式给 data_list，确保都是字符串（可选）
            if check:
                assert all(isinstance(s, str) for s in data_list)
                if not data_list:
                    raise ValueError("data_list 为空将无法在 D 位生成终端")

        if check:
            # 函数名与数据名不能重名
            overlap = set(self.function_signatures.keys()) & set(data_list)
            if overlap:
                raise ValueError(f"函数名与数据名存在重名：{overlap}")

        self.data_list = list(data_list)
        self.data_set = set(self.data_list)

        # 绑定运行时 env
        self.data_map = data_map
        self.func_map = func_map

        if reset_cache:
            self.clear_eval_cache()

    def update_data_map(self, new_data: dict, check: bool = False):
        """
        在现有 env 上增量注入数据，并将新 key 加入 data_list/data_set。

        check=True 时额外检查：
          - 新 key 不得与 function_signatures 中的函数名重名；
          - 新 key 不得覆盖 data_map 中已有的 key（否则报错）。

        注意：不做缓存管理（不清理 _eval_cache），由上层在需要时手动 clear。
        """
        if self.data_map is None:
            # 按你的约定，正常流程应该先 set_runtime_env 再 update_data_map
            # 这里还是给一个兜底：如果真没 env，就新建一个。
            self.data_map = {}

        new_keys = list(new_data.keys())  # ← 提到外层，一次定义，到处复用

        if check:
            # 不允许覆盖已有 key
            overlap = set(self.data_map.keys()) & set(new_keys)
            if overlap:
                raise ValueError(f"update_data_map 覆盖了已有数据列：{overlap}")

            # 不允许与函数名重名
            if self.function_signatures is not None:
                overlap_fn = set(self.function_signatures.keys()) & set(new_keys)
                if overlap_fn:
                    raise ValueError(f"数据列与函数名重名：{overlap_fn}")

        # 更新 data_map
        self.data_map.update(new_data)

        # 更新 schema
        if self.data_list is None:
            # 如果 schema 还没建（极端情况），直接用整个 data_map 推断一次
            self.data_list = list(self.data_map.keys())
            self.data_set = set(self.data_list)
        else:
            for k in new_keys:
                if k not in self.data_set:
                    self.data_list.append(k)
                    self.data_set.add(k)


    def clear_eval_cache(self):
        """清空类内求值缓存。"""
        self._eval_cache.clear()

    def invalidate_hash(self, node: Node):
        """
        若你修改了树结构（比如变异/交叉），需要重建结构哈希时调用。
        """
        node._h = None
        for ch in node.children:
            self.invalidate_hash(ch)

    # ---------------- 生成相关 ----------------
    def random_constant(self):
        return self.rng.choice(self.constant_list)
    def random_data(self):
        return self.rng.choice(self.data_list)
    def random_ops(self):
        return self.rng.choice(self.ops_list)

    def p_grow(self, current_depth) -> float:
        """根=1 → max_proba；叶=max_depth → min_proba；中间按 schedule"""
        assert 1 <= current_depth <= self.max_depth
        if current_depth == 1:
            return float(self.max_proba)
        proba = float(self.proba_span[current_depth - 1])
        return max(0.0, min(1.0, proba))

    def generate_tree(self, current_depth=1, signature='D'):
        """
        递归生成树，强制"两步走"模式：
        1. 如果最外层已经是 Norm Op，直接返回（不重复包裹）
        2. 否则外层必须是 Norm Op（如果需要生成函数节点）
        3. Norm Op 的子节点必须是 Core Op 或终端
        4. Core Op 的子节点递归遵循此规则
        
        signature: 'D' 数据位；'C' 常数位
        """
        # C 位总是生成常数叶子
        if signature == 'C':
            return Node(self.random_constant())

        # 达到最大深度或根据概率决定生成终端
        if (current_depth >= self.max_depth or 
            not self.norm_ops_list or
            self.rng.random() >= self.p_grow(current_depth)):
            return Node(self.random_data())

        # 随机选择一个函数（可能是 Norm 或 Core）
        candidate_func = self.random_ops()
        
        # 如果随机到的已经是 Norm Op，直接使用，不需要额外包裹
        if candidate_func in self.norm_ops_list:
            sig = self.function_signatures[candidate_func]
            children = []
            for param_type in sig:
                # Norm Op 的子节点必须是 Core Op 或终端
                child = self._generate_core_or_terminal(current_depth + 1, param_type)
                children.append(child)
            return Node(candidate_func, children)
        
        # 如果随机到的是 Core Op，需要用 Norm Op 包裹
        # 先生成 Core Op 子树
        if candidate_func in self.core_ops_list:
            core_sig = self.function_signatures[candidate_func]
            core_children = []
            for param_type in core_sig:
                # Core Op 的子节点递归回到主生成逻辑
                child = self.generate_tree(current_depth + 1, param_type)
                core_children.append(child)
            core_node = Node(candidate_func, core_children)
            
            # 用 Norm Op 包裹这个 Core Op
            norm_func = self.rng.choice(self.norm_ops_list)
            norm_sig = self.function_signatures[norm_func]
            
            # 这里假设 Norm Op 至少有一个 'D' 参数位
            # 将 Core Op 放在第一个 'D' 位，其他位置正常生成
            norm_children = []
            core_placed = False
            for param_type in norm_sig:
                if param_type == 'D' and not core_placed:
                    # 将 Core Op 放在这里
                    norm_children.append(core_node)
                    core_placed = True
                else:
                    # 其他参数位正常生成
                    child = self._generate_core_or_terminal(current_depth + 1, param_type)
                    norm_children.append(child)
            
            return Node(norm_func, norm_children)
        
        # 兜底：如果既不是 Norm 也不是 Core（理论上不应该发生）
        # 直接强制用 Norm Op
        norm_func = self.rng.choice(self.norm_ops_list)
        sig = self.function_signatures[norm_func]
        children = []
        for param_type in sig:
            child = self._generate_core_or_terminal(current_depth + 1, param_type)
            children.append(child)
        return Node(norm_func, children)

    def _generate_core_or_terminal(self, current_depth, signature='D'):
        """
        生成一个 Core Op 节点或一个终端节点.
        """
        if signature == 'C':
            return Node(self.random_constant())

        # 达到最大深度或根据概率生成终端节点
        # or if no core ops are available
        if (current_depth >= self.max_depth or 
            not self.core_ops_list or
            self.rng.random() >= self.p_grow(current_depth)):
            return Node(self.random_data())

        # 生成函数节点: 必须是 Core Op
        core_func = self.rng.choice(self.core_ops_list)
        sig = self.function_signatures[core_func]
        
        children = []
        for param_type in sig:
            # Core Op 的子节点必须重复“两步走”过程, 即调用 generate_tree
            child = self.generate_tree(current_depth + 1, param_type)
            children.append(child)
            
        return Node(core_func, children)

    # ---------------- 序列化/反序列化 ----------------
    def tree_to_string(self, node):
        """将树转换为字符串表达：FUNC(arg1,arg2) / 叶子直接 value。"""
        if node is None:
            return ''
        if not node.children:
            return str(node.value)
        children_str = ','.join(self.tree_to_string(child) for child in node.children)
        return f"{node.value}({children_str})"

    def string_to_node(self, expr: str) -> Node:
        """
        解析形如 MOD(ROUND(FLOOR(high)),low) 的表达式为 Node 树。
        规则：
        - 标识符在 function_signatures → 函数调用
        - 标识符在 data_set → 数据叶
        - 数字 → 常数叶（若 constant_set 非空，可选择是否强限制）
        """
        tokens = list(self._tokenize(expr))
        idx = 0

        def peek():
            return tokens[idx]
        def eat(expected=None):
            nonlocal idx
            t = tokens[idx]; idx += 1
            if expected is not None and t != expected:
                raise SyntaxError(f"期望 {expected!r}，却读到 {t!r}")
            return t

        def parse_atom():
            t = peek()
            # Name: 函数或数据
            if re.match(r"[A-Za-z_]\w*", t):
                name = eat()
                # 函数调用
                if peek() == '(' and name in self.function_signatures:
                    eat('(')
                    args = []
                    if peek() != ')':
                        while True:
                            args.append(parse_atom())
                            if peek() == ',':
                                eat(',')
                                continue
                            break
                    eat(')')
                    sig = self.function_signatures[name]
                    if len(args) != len(sig):
                        raise SyntaxError(f"函数 {name} 期望 {len(sig)} 个参数，实际 {len(args)}")
                    return Node(name, args)
                # 数据叶
                if name not in self.data_set:
                    raise SyntaxError(f"未知标识符 {name!r}（既不是函数也不是数据列）")
                return Node(name, [])
            # 整数常数
            if re.match(r"\d+$", t):
                eat()
                val = int(t)
                # 如需严格限制常数集合，取消下面注释：
                # if self.constant_set and (val not in self.constant_set):
                #     raise SyntaxError(f"常数 {val} 不在允许集合中")
                return Node(val, [])
            # 括号内子表达式
            if t == '(':
                eat('(')
                node = parse_atom()
                eat(')')
                return node
            raise SyntaxError(f"无法解析 token: {t!r}")

        node = parse_atom()
        if peek() != '<EOF>':
            raise SyntaxError(f"多余内容：{tokens[idx:]}")
        return node

    @classmethod
    def _tokenize(cls, s: str):
        pos = 0
        while pos < len(s):
            m = cls._TOKEN.match(s, pos)
            if not m:
                raise SyntaxError(f"无法解析从位置 {pos} 开始的字符：{s[pos:pos+20]!r}")
            tok = m.group(1)
            pos = m.end()
            yield tok
        yield '<EOF>'

    # ---------------- 校验/遍历/克隆 ----------------
    def check_tree(self, node):
        """
        严格检查：
        - 函数节点：子节点数与签名一致；
        - 'D' 位置：数据叶（在 data_set 且无子）或 函数子树；
        - 'C' 位置：整数常数叶（int 且无子）。
        """
        if node is None:
            return False

        f = self.function_signatures
        dset = self.data_set

        if node.value in f:
            expected = f[node.value]
            if len(node.children) != len(expected):
                return False
            for child, t in zip(node.children, expected):
                if t == 'D':
                    if isinstance(child.value, str) and (child.value in dset):
                        if child.children:
                            return False
                    elif child.value in f:
                        if not self.check_tree(child):
                            return False
                    else:
                        return False
                elif t == 'C':
                    if not ((isinstance(child.value, int) and not isinstance(child.value, bool)) and not child.children):
                        return False
                else:
                    return False
            return True

        # 叶子
        if node.children:
            return False
        if isinstance(node.value, int) and not isinstance(node.value, bool):
            return True
        if isinstance(node.value, str) and (node.value in dset):
            return True
        return False

    def get_tree_max_depth(self, node):
        if node is None:
            return 0
        return 1 + max((self.get_tree_max_depth(child) for child in node.children), default=0)

    def get_all_nodes(self, node):
        nodes = [node]
        for child in node.children:
            nodes.extend(self.get_all_nodes(child))
        return nodes

    def select_random_node(self, node):
        all_nodes = self.get_all_nodes(node)
        return self.rng.choice(all_nodes) if all_nodes else None

    def get_all_non_leaf_nodes(self, node):
        non_leaf_nodes = []
        if node.children:
            non_leaf_nodes.append(node)
            for child in node.children:
                non_leaf_nodes.extend(self.get_all_non_leaf_nodes(child))
        return non_leaf_nodes

    def select_random_non_leaf_node(self, node):
        non_leaf_nodes = self.get_all_non_leaf_nodes(node)
        return self.rng.choice(non_leaf_nodes) if non_leaf_nodes else None

    def get_all_non_root_non_leaf_nodes(self, root):
        result = []
        if root is None:
            return result
        q = deque(root.children)
        while q:
            node = q.popleft()
            if node.children:
                result.append(node)
                q.extend(node.children)
        return result

    def node_signature_match(self, node1, node2):
        f = self.function_signatures
        d = self.data_set
        v1, v2 = node1.value, node2.value

        if (v1 in f) and (v2 in f):
            return f[v1] == f[v2]
        if isinstance(v1, str) and isinstance(v2, str):
            return (v1 in d) and (v2 in d) and (not node1.children) and (not node2.children)
        if isinstance(v1, int) and isinstance(v2, int) and (not node1.children) and (not node2.children):
            return True
        return False

    def node_signature_match_strict(self, node1, node2):
        f = self.function_signatures
        v1, v2 = node1.value, node2.value
        return (v1 in f) and (v2 in f) and (f[v1] == f[v2])

    def clone_tree(self, node: Node) -> Node:
        if node is None:
            return None
        if not node.children:
            return Node(node.value, [])
        return Node(node.value, [self.clone_tree(ch) for ch in node.children])

    # ---------- 结构哈希 ----------
    def _hash_node(self, node: Node) -> int:
        """
        计算并缓存节点的结构哈希：
        - 叶子: hash(("leaf", value))
        - 函数: hash((value, (child_hash_1, child_hash_2, ...)))
        结构相同 => 哈希相同；不同对象也能命中缓存。
        """
        h = node._h
        if h is not None:
            return h

        if not node.children:
            h = hash(("leaf", node.value))
        else:
            child_hashes = tuple(self._hash_node(c) for c in node.children)
            h = hash((node.value, child_hashes))

        node._h = h
        return h

    # ---------- 求值 ----------
    def eval_tree(self, node):
        """
        快速求值（无缓存）：要求事先 set_runtime_env。
        叶：str -> data_map[str]；int -> int
        函数：func_map[value](*子树值)
        """
        v = node.value
        ch = node.children

        if not ch:
            return self.data_map[v] if isinstance(v, str) else v

        # 递归求子并调用函数
        args = tuple(self.eval_tree(c) for c in ch)
        return self.func_map[v](*args)

    # ---------- 求值（带缓存，结构哈希 key） ----------
    def eval_with_cache(self, node: Node, cache: _SLRUCache | None = None):
        """
        带缓存的快速求值（结构哈希做 key）：
        - 结构相同的子树（即使不同对象）也能命中缓存。
        - 固定使用 _SLRUCache 做缓存，有容量上限。
        - 需先 set_runtime_env。
        注意：请勿对返回张量做原地操作（会污染缓存）。
        """
        if cache is None:
            cache = self._eval_cache
        _hash_node = self._hash_node

        def _go(n: Node):
            hk = _hash_node(n)
            hit = cache.get(hk)
            if hit is not None:
                if isinstance(hit, tuple) and len(hit) == 2 and isinstance(hit[0], torch.Tensor):
                    cached_tensor, cached_device = hit
                    if cached_device is None:
                        return cached_tensor
                    return cached_tensor.to(cached_device, non_blocking=True)
                return hit

            v, ch = n.value, n.children
            if not ch:
                return self.data_map[v] if isinstance(v, str) else v

            args = tuple(_go(c) for c in ch)
            out = self.func_map[v](*args)

            if isinstance(out, torch.Tensor):
                out_to_cache = out.detach()
                cached_device: torch.device | None = out_to_cache.device if out_to_cache.device.type != "cpu" else None
                cache.put(hk, (out_to_cache.cpu(), cached_device))
            else:
                cache.put(hk, out)
            return out

        return _go(node)
