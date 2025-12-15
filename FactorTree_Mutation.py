from FactorTree_Base import Node, FactorTreeEngine  # ★ 适配新名字：FactorTreeEngine

class FactorTree_Mutation:
    """
    适配 FactorTree_Base_v2 的变异算子集合。
    - 只负责结构变异，不做任何求值工作
    - 通过注入的 FactorTreeEngine 实例 g 调用接口
    """
    def __init__(self, generator: FactorTreeEngine):  # ★ 类型注解改成 FactorTreeEngine
        """ 注入生成器实例并初始化子生成器缓存。 """
        self.g = generator  # 依赖注入
    
    def _parent_slot_expects_D(self, parent: Node | None, idx: int) -> bool:
        """ 判断父节点第 idx 个槽位是否期望 'D' 类型。 """
        if parent is None:
            return True
        if parent.value in self.g.function_signatures:
            sig = self.g.function_signatures[parent.value]
            return 0 <= idx < len(sig) and sig[idx] == 'D'
        return False

    def _bucket_by_signature(self, nodes):
        """
        按函数签名把候选函数节点分到桶里。
        key: tuple(signature)  e.g. ('D','C','D')
        """
        fsign = self.g.function_signatures
        buckets = {}
        for n in nodes:
            v = n.value
            sig = fsign.get(v)
            if sig is None:
                continue  # 跳过终端
            key = tuple(sig)
            buckets.setdefault(key, []).append(n)
        return buckets

    def _build_tree_cache(self, root: Node):
        """
        一次 DFS 构建统一缓存：
        - depth[node_id]: 结点深度（root=1）
        - parent[node_id] = (parent_node, idx_in_parent)
        - sub_h[node_id]: 以该结点为根的子树高度（叶=1）
        - tin[node_id], tout[node_id]: Euler time for O(1) ancestor check
        - order: 后序遍历序
        """
        depth, parent, sub_h, tin, tout, order = {}, {}, {}, {}, {}, []
        time = 0  # 使用 nonlocal 整数，而非 list 包装

        def dfs(node: Node, par, idx, d) -> int:
            """ DFS 辅助函数：填充缓存并返回子树高度。 """
            nonlocal time
            nid = id(node)
            parent[nid] = (par, idx)
            depth[nid] = d

            tin[nid] = time
            time += 1

            children = node.children
            if not children:
                # 叶子：高度=1
                tout[nid] = time
                time += 1
                sub_h[nid] = 1
                order.append(node)  # 后序：孩子处理完再记录，这里是叶子
                return 1

            # 汇总子树高度（避免对 sub_h 的重复字典查找）
            max_child_h = 0
            # 注意：先递归子结点，再计算自己的高度 -> 后序
            for i, ch in enumerate(children):
                ch_h = dfs(ch, node, i, d + 1)
                if ch_h > max_child_h:
                    max_child_h = ch_h

            tout[nid] = time
            time += 1

            h = 1 + max_child_h
            sub_h[nid] = h
            order.append(node)
            return h

        dfs(root, None, -1, 1)
        return {"depth": depth, "parent": parent, "sub_h": sub_h, "tin": tin, "tout": tout, "order": order}

    # ---- 变异算子 ----
    def point_mutation(self, tree: Node, mutation_prob: float = 0.1, is_root: bool = True) -> Node:
        """
        原地（in-place）对非根节点逐个突变（不在根上突变）：
        - 函数节点：同签名的函数名替换
        - 终端节点：数据/常数各自随机替换
        """
        if is_root:
            # 根只负责下发递归，完事后直接清一次整棵树的结构哈希
            for child in tree.children:
                self.point_mutation(child, mutation_prob, is_root=False)
            self.g.invalidate_hash(tree)   # ★ 无条件清理 hash，简单可靠
            return tree

        # 以下是非根分支：跟你原来的逻辑一致
        if self.g.rng.random() < mutation_prob:
            if tree.value in self.g.function_signatures:
                original_signature = self.g.function_signatures[tree.value]
                func_candidates = [
                    f for f, sig in self.g.function_signatures.items()
                    if sig == original_signature and f != tree.value
                ]
                if func_candidates:
                    tree.value = self.g.rng.choice(func_candidates)
            else:
                if isinstance(tree.value, str):
                    candidates = [d for d in self.g.data_list if d != tree.value]
                    if candidates:
                        tree.value = self.g.rng.choice(candidates)
                elif isinstance(tree.value, int) and not isinstance(tree.value, bool):
                    candidates = [c for c in self.g.constant_list if c != tree.value]
                    if candidates:
                        tree.value = self.g.rng.choice(candidates)

        for child in tree.children:
            self.point_mutation(child, mutation_prob, is_root=False)
        return tree

    def subtree_mutation(self, tree: Node, mutation_prob: float = 0.1) -> Node:
        """
        子树突变（整树放宽 & 深度守恒）：
        - 在整棵树中任选一个“父位置期望为 'D' 的非叶节点”，用新生成的 D-子树替换之
        - 替换后最大路径深度不超过 self.g.max_depth
        - 返回原地修改后的 tree
        """
        if self.g.rng.random() >= mutation_prob:
            return tree

        cache = self._build_tree_cache(tree)
        depth, parent = cache["depth"], cache["parent"]

        candidates = []
        stack = [tree]
        while stack:
            cur = stack.pop()
            if cur.children:
                nid = id(cur)
                par, idx = parent[nid]
                if self._parent_slot_expects_D(par, idx):
                    d = depth[nid]
                    max_sub_h = self.g.max_depth - (d - 1)
                    if max_sub_h >= 1:
                        # 这里其实只需要存 node，本身 d 信息在 depth 里能查到
                        candidates.append(cur)
                stack.extend(cur.children)

        if not candidates:
            return tree

        target = self.g.rng.choice(candidates)
        d_target = depth[id(target)]
        # 直接用原 engine，在“当前深度 = d_target”处生成 D-型子树
        new_sub = self.g.generate_tree(current_depth=d_target, signature='D')
        target.value, target.children = new_sub.value, new_sub.children

        # 结构发生变化，清理哈希
        self.g.invalidate_hash(tree)
        return tree

    def inter_tree_crossover(self, tree1: Node, tree2: Node, mutation_prob: float = 0.1):
        """
        交叉突变（强制深度守恒版）：原地修改两棵树，并保证交叉后的两棵树最大深度均不超过 self.g.max_depth。
        - 仅在随机阈值通过时执行（由 mutation_prob 控制）
        - 仅在两树中都有“非根且非叶”的函数结点时执行
        - 候选对子需满足函数签名可交换 + 交换后两侧深度不超限
        - 返回 tree1（与现有接口一致）；tree2 也会被原地修改
        """
        if self.g.rng.random() >= mutation_prob:
            return tree1

        non_root_1 = self.g.get_all_non_root_non_leaf_nodes(tree1)
        non_root_2 = self.g.get_all_non_root_non_leaf_nodes(tree2)
        if not non_root_1 or not non_root_2:
            return tree1

        c1 = self._build_tree_cache(tree1)
        c2 = self._build_tree_cache(tree2)
        depth1, sub_h1 = c1["depth"], c1["sub_h"]
        depth2, sub_h2 = c2["depth"], c2["sub_h"]

        b1 = self._bucket_by_signature(non_root_1)
        b2 = self._bucket_by_signature(non_root_2)
        common = set(b1.keys()) & set(b2.keys())
        if not common:
            return tree1

        candidates = []
        for key in common:
            L1, L2 = b1[key], b2[key]
            for a in L1:
                ida = id(a)
                da  = depth1[ida]
                ha  = sub_h1[ida]
                for b in L2:
                    idb = id(b)
                    # a 用 b 的子树、b 用 a 的子树后都不能超深
                    new_depth_a = (da - 1) + sub_h2[idb]
                    new_depth_b = (depth2[idb] - 1) + ha
                    if new_depth_a <= self.g.max_depth and new_depth_b <= self.g.max_depth:
                        candidates.append((a, b))

        if not candidates:
            return tree1

        n1, n2 = self.g.rng.choice(candidates)
        n1.value, n2.value = n2.value, n1.value
        n1.children, n2.children = n2.children, n1.children

        # 两棵树结构都变了，分别清哈希
        self.g.invalidate_hash(tree1)
        self.g.invalidate_hash(tree2)
        return tree1
        
    def hoist_mutation(self, tree: Node, mutation_prob: float = 0.1) -> Node:
        """
        Hoist 突变：
        仅在函数签名完全一致的后代子树之间做“提升”，确保父位置的形参类型与元数约束保持不变
        """
        if self.g.rng.random() >= mutation_prob:
            return tree

        non_root_nodes = self.g.get_all_non_root_non_leaf_nodes(tree)
        if not non_root_nodes:
            return tree

        target = self.g.rng.choice(non_root_nodes)
        candidates = self.g.get_all_non_root_non_leaf_nodes(target)
        if not candidates:
            return tree

        valid = [s for s in candidates if self.g.node_signature_match(target, s)]
        if not valid:
            return tree

        new_sub = self.g.rng.choice(valid)
        clone = self.g.clone_tree(new_sub)     # ← 用你的 clone_tree,预防DAG问题
        target.value, target.children = clone.value, clone.children

        # 结构发生变化，清理哈希
        self.g.invalidate_hash(tree)
        return tree

    def swap_func_name_mutation(self, tree: Node, mutation_prob: float = 0.1) -> Node:
        """
        算子突变：交换发生在目标节点与其某个子节点之间（两边都只改名）；
        目标与子节点的函数签名必须一致且名称不同
        """
        if self.g.rng.random() >= mutation_prob:
            return tree

        non_root_nodes = self.g.get_all_non_root_non_leaf_nodes(tree)
        if not non_root_nodes:
            return tree

        target = self.g.rng.choice(non_root_nodes)
        valid_children = [
            c for c in target.children
            if (c.value in self.g.function_signatures) and
               self.g.node_signature_match_strict(target, c) and
               (c.value != target.value)
        ]
        if not valid_children:
            return tree

        child = self.g.rng.choice(valid_children)
        target.value, child.value = child.value, target.value

        # 节点 value 变化，也会影响结构哈希
        self.g.invalidate_hash(tree)
        return tree

    # ---- 新增算子 ----
    def insert_mutation(self, tree: Node, mutation_prob: float = 0.1) -> Node:
        """
        插入变异：在一个 'D' 位置插入一个新函数层，将原子树作为新函数的某个 'D' 形参。

        深度控制（修复版）：
        - 仅当 “插入后整棵树的最大路径深度 <= max_depth” 时才允许插入。
        对于候选 (node, depth)，node 的子树高度为 sub_h，插入后路径将变为 depth + sub_h，
        因此约束：depth + sub_h <= self.g.max_depth。
        - 其余新生成的兄弟子树使用严格的剩余深度预算：max_depth_for_child = self.g.max_depth - depth。
        """
        if self.g.rng.random() >= mutation_prob:
            return tree

        cache = self._build_tree_cache(tree)
        depth_map  = cache["depth"]
        parent_map = cache["parent"]
        sub_h      = cache["sub_h"]
        order      = cache["order"]

        # 筛候选：父槽位必须期望 'D'（根视作 True），且插入后不超深
        candidates = []
        for node in order:
            nid = id(node)
            parent, idx = parent_map[nid]
            if not self._parent_slot_expects_D(parent, idx):
                continue
            d  = depth_map[nid]
            sh = sub_h[nid]
            if d + sh <= self.g.max_depth:
                candidates.append((node, parent, idx, d))

        if not candidates:
            return tree

        node, parent, idx, d = self.g.rng.choice(candidates)
        funcs_with_D = [f for f, sig in self.g.function_signatures.items() if 'D' in sig]
        if not funcs_with_D:
            return tree

        new_func = self.g.rng.choice(funcs_with_D)
        sig = self.g.function_signatures[new_func]

        max_depth_for_child = self.g.max_depth - d  # 新插入层的子树最大高度预算
        if max_depth_for_child < 1:
            return tree

        d_positions = [i for i, t in enumerate(sig) if t == 'D']
        slot = self.g.rng.choice(d_positions)

        new_children = []
        for i, t in enumerate(sig):
            if i == slot:
                new_children.append(node)  # 原子树接入
            else:
                if t == 'D':
                    # 子节点深度是 d+1，在这个深度上生成 D 子树，自然受 max_depth 约束
                    new_children.append(self.g.generate_tree(current_depth=d + 1, signature='D'))
                else:  # 'C'
                    new_children.append(Node(self.g.random_constant()))

        new_node = Node(new_func, new_children)
        if parent is None:
            # 根被替换，返回新的根，并清理哈希
            self.g.invalidate_hash(new_node)
            return new_node
        parent.children[idx] = new_node

        # 普通插入，树结构也变了
        self.g.invalidate_hash(tree)
        return tree

    def shrink_mutation(self, tree: Node, mutation_prob: float = 0.1) -> Node:
        """
        收缩变异：将非根函数节点替换为其某个 'D' 形参的子树（可能是数据叶或函数子树）；
        结构缩短且不增加深度。
        """
        if self.g.rng.random() >= mutation_prob:
            return tree

        cache = self._build_tree_cache(tree)
        parent_map = cache["parent"]
        order      = cache["order"]

        # 收集非根函数节点及其父关系
        func_nodes = []
        for node in order:
            parent, idx = parent_map[id(node)]
            if parent is None:
                continue
            if node.value in self.g.function_signatures:
                func_nodes.append((node, parent, idx))

        if not func_nodes:
            return tree

        node, parent, idx = self.g.rng.choice(func_nodes)
        sig = self.g.function_signatures[node.value]

        # 择一个 'D' 位置孩子（优先）：若没有 D 形参（0元函数），则放弃
        d_indices = [i for i, t in enumerate(sig) if t == 'D']
        if not d_indices:
            return tree

        pick = self.g.rng.choice(d_indices)
        child = node.children[pick]

        # 用该子树替换 node 自身
        parent.children[idx] = child

        # 结构收缩，哈希失效
        self.g.invalidate_hash(tree)
        return tree

    def intra_tree_crossover(self, tree: Node, mutation_prob: float = 0.1) -> Node:
        """
        同树交叉：在同一棵树内，随机挑选两个“函数签名相同”的内部结点，交换其整棵子树，
        以产生较大的结构变异且保持参数位型合法。交叉前用 Euler 序排除祖先-后代对，并做
        深度预算检查以不超过 max_depth。以 mutation_prob 的概率执行；执行时原位修改并
        返回根节点。
        """
        if self.g.rng.random() >= mutation_prob:
            return tree

        cache = self._build_tree_cache(tree)
        depth, sub_h, tin, tout = cache["depth"], cache["sub_h"], cache["tin"], cache["tout"]
        # 非根非叶（函数节点）作为候选
        nodes = [n for n in cache["order"] if (n is not tree and n.children)]
        if len(nodes) < 2:
            return tree

        buckets = self._bucket_by_signature(nodes)

        candidates = []
        for key, group in buckets.items():
            m = len(group)
            for i in range(m):
                a = group[i]; ida = id(a)
                for j in range(i + 1, m):
                    b = group[j]; idb = id(b)
                    # 祖先-后代对不允许
                    if (tin[ida] <= tin[idb] <= tout[ida]) or (tin[idb] <= tin[ida] <= tout[idb]):
                        continue
                    # 深度预算约束：交换后两边都不能超深
                    new_depth_a = (depth[ida] - 1) + sub_h[idb]
                    new_depth_b = (depth[idb] - 1) + sub_h[ida]
                    if new_depth_a <= self.g.max_depth and new_depth_b <= self.g.max_depth:
                        candidates.append((a, b))

        if not candidates:
            return tree

        n1, n2 = self.g.rng.choice(candidates)
        n1.value, n2.value = n2.value, n1.value
        n1.children, n2.children = n2.children, n1.children

        # 树内部交叉，结构变化
        self.g.invalidate_hash(tree)
        return tree

    def data_terminal_swap(self, tree: Node, mutation_prob: float = 0.1) -> Node:
        """
        数据终端替换：仅对 'D' 型数据叶进行字段替换；不动函数与常数。
        """
        mutated = False  # 记录是否发生替换

        # 深度优先遍历所有叶子
        stack = [tree]
        while stack:
            node = stack.pop()
            if node.value in self.g.function_signatures:
                stack.extend(node.children)
                continue
            # 叶子：只在数据叶上操作
            if not node.children and isinstance(node.value, str) and (node.value in self.g.data_set):
                if self.g.rng.random() < mutation_prob:
                    candidates = [d for d in self.g.data_list if d != node.value]
                    if candidates:
                        node.value = self.g.rng.choice(candidates)
                        mutated = True  # 发生变异
        if mutated:
            self.g.invalidate_hash(tree)
        return tree

    def constant_terminal_swap(self, tree: Node, mutation_prob: float = 0.1) -> Node:
        """
        常数终端替换：仅对常数进行字段替换；不动函数与 'D' 型数据叶。
        """
        mutated = False  # 记录是否发生替换

        stack = [tree]
        while stack:
            node = stack.pop()
            # 跳过函数节点，继续遍历其子树
            if node.value in self.g.function_signatures:
                stack.extend(node.children)
                continue
            # 叶子：只在“常数叶”上操作
            if (not node.children) and isinstance(node.value, int) and (node.value in self.g.constant_set) and not isinstance(node.value, bool):
                if self.g.rng.random() < mutation_prob:
                    candidates = [c for c in self.g.constant_set if c != node.value]
                    if candidates:
                        node.value = self.g.rng.choice(candidates)
                        mutated = True  # ★ 发生变异
        if mutated:
            self.g.invalidate_hash(tree)
        return tree
