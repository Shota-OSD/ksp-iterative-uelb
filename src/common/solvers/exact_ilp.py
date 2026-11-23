# Portions derived from RL-KSPs by Himeno Takahashi (2023-2025). Used with permission.
# (TODO: permission pending; see README "Provenance")
# The arc-based MILP formulation (variables x{l}_{m}, objective L) is derived from RL-KSPs deepexactsolution.py.
"""Exact ILP solver for UELB.

変数 x_{l,e} (フロー×エッジ) + フロー保存則制約で厳密解を求める。
対応ソルバー: PuLP+CBC (``solver_type: "pulp"``), MIP+CBC (``"mip"``),
HiGHS (``"highs"``)。

``"highs"`` は ``"pulp"`` と**まったく同じ PuLP モデル**を MPS に書き出して
``highspy`` に渡すだけで、定式化・負荷率の計算式は共通である。
"""

from mip import Model, minimize, xsum, BINARY
import os
import tempfile
import time
import csv
from dataclasses import dataclass
from typing import Optional

import networkx as nx
import numpy as np
import pulp
import torch

from collections import deque

from src.common.solvers.highs_backend import solve_pulp_with_highs
from src.common.solvers.ksp_ilp import parse_cbc_log_for_bound
from src.common.solvers.mip_gap import (
    GAP_UNKNOWN,
    cbc_has_solution,
    cbc_status_label,
    resolve_cbc_gap,
)

from src.common.graph.flow import Flow


#: 2 値変数を「使った」と見なす閾値.
#:
#: HiGHS は MPS 経由の解を丸めずに書き戻すので、2 値変数の値が 0.9999999998 の
#: ように返ることがある。``== 1`` で比較すると使用辺を取りこぼして復元が失敗する
#: ので、0.5 を境に丸める（#110）。
USED_EDGE_THRESHOLD = 0.5


def _edge_is_used(var) -> bool:
    """PuLP 変数の値が「使用した辺」を表すかどうか."""
    value = pulp.value(var)
    return value is not None and value > USED_EDGE_THRESHOLD


def extract_st_path(arcs_from, s, t):
    """使用辺の部分グラフから s→t の道を 1 本取り出す.

    ILP の解はフロー保存則しか課していないので、``ratioGap`` で打ち切った解には
    **s→t 経路から切り離された閉路**が混ざることがある。幅優先探索で s→t の
    最短の道を取ると、そうした閉路成分は自動的に捨てられる（#110）。

    Args:
        arcs_from: ``{node_from: [(node_to, edge_index), ...]}``（使用辺のみ）
        s: 始点ノード
        t: 終点ノード

    Returns:
        ``[(edge_index, node_to), ...]`` の順路。s == t なら空リスト。
        s から t に到達できなければ None
    """
    if s == t:
        return []

    # prev[node] = (前のノード, そこへ来た辺の index)
    prev = {s: None}
    queue = deque([s])
    while queue:
        node = queue.popleft()
        for node_to, edge_index in arcs_from.get(node, ()):
            if node_to in prev:
                continue
            prev[node_to] = (node, edge_index)
            if node_to == t:
                queue.clear()
                break
            queue.append(node_to)

    if t not in prev:
        return None

    path = []
    node = t
    while prev[node] is not None:
        node_from, edge_index = prev[node]
        path.append((edge_index, node))
        node = node_from
    path.reverse()
    return path


@dataclass
class ExactSolveInfo:
    """直前の solve の終了ステータスと gap の種別.

    ``exact_solution.csv`` に status / gap_kind 列を足すために使う。
    既存の 3 列 ``[MLU, time, gap]`` の後ろに追加するので、先頭 3 列しか見ない
    既存の読み手（``dataset_reader`` / ``report_relative_diff`` 等）は壊れない。
    """
    solver: str                    # 'cbc' / 'highs'
    status: str                    # 'Optimal' / 'TimeLimit' / 'Infeasible' / ...
    raw_status: str
    dual_bound: Optional[float]
    mip_gap: Optional[float]
    gap_kind: str
    is_optimal: bool
    feasible: bool


class SolveExactSolution:
    def __init__(self, solver_type, comodity_file_name, graph_file_name):
        self.solver_type = solver_type
        self.last_solve_info = None
        self.comodity_file_name = comodity_file_name
        self.G = nx.read_gml(graph_file_name, destringizer=int)
        self.G.all_flows = list()

        with open(self.comodity_file_name, newline='') as f:
            self.commodity = csv.reader(f)
            self.commodity = [row for row in self.commodity]
            self.commodity = [[int(item) for item in row] for row in self.commodity]

        self.r_kakai = list(enumerate(self.G.edges()))
        self.commodity_count = 0
        self.tuples = []
        self.capacity = nx.get_edge_attributes(self.G, 'capacity')

        while len(self.tuples) < len(self.commodity):
            s = self.commodity[self.commodity_count][0]
            t = self.commodity[self.commodity_count][1]
            demand = self.commodity[self.commodity_count][2]
            self.tuples.append((s, t))
            f = Flow(self.G, self.commodity_count, s, t, demand)
            self.G.all_flows.append(f)
            self.commodity_count += 1

    def solve_exact_solution_to_env(self, time_limit=30, ratio_gap=None):
        """厳密解を求める。戻り値: (flow_vars, edge_list, obj_value, elapsed_time, is_optimal, mip_gap)

        ソルバーの終了ステータスと gap の種別は ``self.last_solve_info``
        (``ExactSolveInfo``) に残る。``mip_gap`` は常に**真の gap の上界**で、
        それが実測か要求許容値かは ``last_solve_info.gap_kind`` で区別する。
        """
        if self.solver_type == 'mip':
            return self._solve_mip(time_limit)
        if self.solver_type == 'pulp':
            return self._solve_pulp(time_limit, ratio_gap=ratio_gap)
        if self.solver_type == 'highs':
            return self._solve_highs(time_limit, ratio_gap=ratio_gap)
        raise ValueError(f"Unknown solver_type: {self.solver_type}")

    def _solve_mip(self, time_limit):
        """MIP+CBC ソルバー."""
        UELB_kakai = Model('UELB_kakai')

        L_kakai = UELB_kakai.add_var('L_kakai', lb=0, ub=1)
        flow_var_kakai = []
        for l in range(len(self.G.all_flows)):
            x_kakai = [UELB_kakai.add_var('x{}_{}'.format(l, m), var_type=BINARY) for m, (i, j) in self.r_kakai]
            flow_var_kakai.append(x_kakai)

        UELB_kakai.objective = minimize(L_kakai)
        UELB_kakai += (-L_kakai) >= -1

        for e in range(len(self.G.edges())):
            UELB_kakai += 0 <= L_kakai - ((xsum([(flow_var_kakai[l.get_id()][e]) * (l.get_demand()) for l in self.G.all_flows])) / self.capacity[self.r_kakai[e][1]])

        for l in self.G.all_flows:
            UELB_kakai += xsum([flow_var_kakai[l.get_id()][e] * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][0] == l.get_s()]) == l.get_demand()
            UELB_kakai += xsum([flow_var_kakai[l.get_id()][e] * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][1] == l.get_s()]) == 0
            UELB_kakai += xsum([flow_var_kakai[l.get_id()][e] * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][0] == l.get_t()]) == 0
            UELB_kakai += xsum([flow_var_kakai[l.get_id()][e] * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][1] == l.get_t()]) == l.get_demand()

        for l in self.G.all_flows:
            for v in self.G.nodes():
                if v != l.get_s() and v != l.get_t():
                    UELB_kakai += xsum([(flow_var_kakai[l.get_id()][e]) * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][0] == v]) \
                        == xsum([(flow_var_kakai[l.get_id()][e]) * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][1] == v])

        start = time.time()
        UELB_kakai.optimize()
        elapsed_time = time.time() - start

        return UELB_kakai.objective_value, elapsed_time

    def _build_pulp_problem(self):
        """arc-based ILP の ``LpProblem`` を組む（解かない）.

        CBC / HiGHS で同じモデルを使うため、定式化はここだけに書く。

        Returns:
            (problem, L, flow_var_kakai)
        """
        UELB_problem = pulp.LpProblem('UELB', pulp.LpMinimize)

        L = pulp.LpVariable('L', 0, 1, 'Continuous')
        flow_var_kakai = []
        for l in range(len(self.G.all_flows)):
            e_01 = [pulp.LpVariable('x{}_{}'.format(l, m), cat=pulp.LpBinary) for m, (i, j) in self.r_kakai]
            flow_var_kakai.append(e_01)

        UELB_problem += (L, "Objective")
        UELB_problem += (-L) >= -1

        for e in range(len(self.G.edges())):
            UELB_problem += 0 <= L - ((sum([(flow_var_kakai[l.get_id()][e]) * (l.get_demand()) for l in self.G.all_flows])) / self.capacity[self.r_kakai[e][1]])

        for l in self.G.all_flows:
            UELB_problem += sum([flow_var_kakai[l.get_id()][e] * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][0] == l.get_s()]) == l.get_demand()
            UELB_problem += sum([flow_var_kakai[l.get_id()][e] * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][1] == l.get_s()]) == 0
            UELB_problem += sum([flow_var_kakai[l.get_id()][e] * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][0] == l.get_t()]) == 0
            UELB_problem += sum([flow_var_kakai[l.get_id()][e] * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][1] == l.get_t()]) == l.get_demand()

        for l in self.G.all_flows:
            for v in self.G.nodes():
                if v != l.get_s() and v != l.get_t():
                    UELB_problem += sum([(flow_var_kakai[l.get_id()][e]) * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][0] == v]) \
                        == sum([(flow_var_kakai[l.get_id()][e]) * (l.get_demand()) for e in range(len(self.G.edges())) if self.r_kakai[e][1][1] == v])

        return UELB_problem, L, flow_var_kakai

    def _solve_pulp(self, time_limit, ratio_gap=None):
        """PuLP+CBC ソルバー."""
        UELB_problem, L, flow_var_kakai = self._build_pulp_problem()

        cbc_options = [f'ratioGap {ratio_gap}'] if ratio_gap is not None else []
        log_path = tempfile.mktemp(suffix='.log')
        start = time.time()
        status = UELB_problem.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=time_limit, logPath=log_path, options=cbc_options))
        elapsed_time = time.time() - start

        status_str = pulp.LpStatus[status]
        hit_time_limit = elapsed_time >= time_limit - 1.0
        is_optimal = (status_str == 'Optimal') and not hit_time_limit

        obj_val = L.value()
        best_bound = parse_cbc_log_for_bound(log_path)
        # ratioGap 付きの CBC は木が枯れると bound が incumbent に崩れるので、
        # ログの bound をそのまま下界に使わない（詳細は mip_gap.py）
        feasible = cbc_has_solution(status_str, obj_val)
        if feasible:
            mip_gap, gap_kind = resolve_cbc_gap(obj_val, best_bound, ratio_gap,
                                                hit_time_limit)
        else:
            # 解が無いのに L.value() に LP 緩和の値が残ることがある。gap は意味を持たない
            mip_gap, gap_kind = None, GAP_UNKNOWN
        try:
            os.unlink(log_path)
        except OSError:
            pass

        self.flow_var_kakai = flow_var_kakai
        self.last_solve_info = ExactSolveInfo(
            solver='cbc',
            status=cbc_status_label(status_str, hit_time_limit),
            raw_status=status_str,
            dual_bound=best_bound,
            mip_gap=mip_gap,
            gap_kind=gap_kind,
            is_optimal=is_optimal,
            feasible=feasible,
        )
        return flow_var_kakai, self.r_kakai, obj_val, elapsed_time, is_optimal, mip_gap

    def _solve_highs(self, time_limit, ratio_gap=None, threads=1):
        """HiGHS (``highspy``) ソルバー。``_solve_pulp`` と同じモデルを解く."""
        UELB_problem, L, flow_var_kakai = self._build_pulp_problem()

        res = solve_pulp_with_highs(UELB_problem, time_limit,
                                    ratio_gap=ratio_gap, threads=threads)

        self.flow_var_kakai = flow_var_kakai
        self.last_solve_info = ExactSolveInfo(
            solver='highs',
            status=res.status,
            raw_status=res.raw_status,
            dual_bound=res.dual_bound,
            mip_gap=res.mip_gap,
            gap_kind=res.gap_kind,
            is_optimal=res.is_optimal,
            feasible=res.feasible,
        )
        obj_val = L.value() if res.feasible else None
        if obj_val is None:
            obj_val = res.obj_val
        return (flow_var_kakai, self.r_kakai, obj_val, res.elapsed_time,
                res.is_optimal, res.mip_gap)

    def generate_edges_target(self):
        num_flows = len(self.G.all_flows)
        num_nodes = len(self.G.nodes())
        num_edges = len(self.G.edges())
        exact_edges_matrix = torch.zeros((num_nodes, num_nodes, num_flows), dtype=int)

        for l in range(num_flows):
            for e in range(num_edges):
                if pulp.value(self.flow_var_kakai[l][e]) == 1:
                    node_from = self.r_kakai[e][1][0]
                    node_to = self.r_kakai[e][1][1]
                    exact_edges_matrix[node_from][node_to][l] = 1

        return exact_edges_matrix

    def generate_flow_matrices(self, flow_var_kakai):
        """フローがどのノードやエッジをどの順序で通過するかを計算する.

        各品種について $x_{l,e} > 0.5$ の辺だけからなる部分グラフを作り、
        幅優先探索で s→t の道を 1 本取り出す。s→t 経路から切り離された閉路成分は
        捨てる（その分のエッジ使用量は ``node_flow`` / ``edge_flow`` に含めない）。
        ``ratioGap`` で打ち切った ILP 解にはそうした閉路が残ることがあり、修正前の
        逐次走査はそこで無限ループに落ちていた（#110）。

        **負荷率（MLU）はここでは計算していない。** 返り値は GCN の教師あり学習の
        ラベルにしか使われず、``objective_value`` は ILP の値をそのまま使う。

        Args:
            flow_var_kakai: 各フローがエッジを通過するかどうかを示すバイナリ変数のリスト

        Returns:
            node_flow_matrix: 各フローのノード通過順序を示す行列
            edge_flow_matrix: 各フローのエッジ通過順序を示す行列
            recon_failed: s→t 経路を復元できない品種が 1 つ以上あったかどうか
                （互換のため 3 番目の戻り値の位置は従来の ``infinit_loop`` と同じ）
        """
        num_flows = len(self.G.all_flows)
        num_nodes = len(self.G.nodes())
        num_edges = len(self.G.edges())
        node_flow_matrix = np.zeros((num_flows, num_nodes), dtype=int)
        edge_flow_matrix = np.zeros((num_flows, num_edges), dtype=int)
        recon_failed = False

        for l in range(num_flows):
            s = self.G.all_flows[l].get_s()
            t = self.G.all_flows[l].get_t()

            arcs_from = {}
            for e in range(num_edges):
                if _edge_is_used(flow_var_kakai[l][e]):
                    node_from, node_to = self.r_kakai[e][1]
                    arcs_from.setdefault(node_from, []).append((node_to, e))

            path = extract_st_path(arcs_from, s, t)
            if path is None:
                recon_failed = True
                continue

            node_flow_matrix[l][s] = 1
            for order, (edge_index, node_to) in enumerate(path, start=1):
                edge_flow_matrix[l][edge_index] = order
                node_flow_matrix[l][node_to] = order + 1

        return node_flow_matrix, edge_flow_matrix, recon_failed
