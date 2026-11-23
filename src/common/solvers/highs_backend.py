"""PuLP で組んだモデルを HiGHS (``highspy``) で解すための薄いラッパ.

``exact_ilp.py`` / ``ksp_ilp.py`` の **定式化は一切変えず**、組み上がった
``pulp.LpProblem`` を MPS に書き出して ``highspy`` に渡す。解の値は列名で
PuLP 変数に書き戻すので、``generate_edges_target`` などの既存処理がそのまま動く。

MPS 経由にしているのは、#105 の ``compute_exact_solution_highs.py`` と同じ経路で
同じモデルを解いていることを保証するため（PuLP 2.7 の ``HiGHS_CMD`` は
``ratioGap`` 相当のオプションを渡せず、gap も取れない）。
"""

from __future__ import annotations

import os
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

import pulp

from src.common.solvers.mip_gap import resolve_highs_gap

# HiGHS の ModelStatus 名 -> 本リポジトリで記録する status 文字列
_STATUS_MAP = {
    'kOptimal': 'Optimal',
    'kInfeasible': 'Infeasible',
    'kUnbounded': 'Unbounded',
    'kUnboundedOrInfeasible': 'Unbounded',
    'kTimeLimit': 'TimeLimit',
    'kIterationLimit': 'IterationLimit',
    'kInterrupt': 'Interrupted',
    'kHighsInterrupt': 'Interrupted',
    'kModelEmpty': 'Empty',
}


@dataclass
class HighsSolveResult:
    """HiGHS の 1 回の solve の結果."""
    status: str                    # 'Optimal' / 'Infeasible' / 'TimeLimit' / ...
    raw_status: str                # HiGHS の ModelStatus 名（例 'kInfeasible'）
    obj_val: Optional[float]       # 目的関数値。解が無ければ None
    dual_bound: Optional[float]
    mip_gap: Optional[float]       # 真の gap の上界
    gap_kind: str                  # mip_gap.GAP_* のいずれか
    elapsed_time: float
    is_optimal: bool               # 制限時間内に最適性（または要求 gap）を満たして終了
    feasible: bool                 # 解が得られた（= obj_val が使える）


def _status_name(model_status) -> str:
    name = str(model_status)
    return name.rsplit('.', 1)[-1]


def solve_pulp_with_highs(problem: pulp.LpProblem,
                          time_limit: float,
                          ratio_gap: Optional[float] = None,
                          threads: int = 1,
                          write_back: bool = True) -> HighsSolveResult:
    """``problem`` を MPS 経由で HiGHS に渡して解く.

    Args:
        problem: 解く前の ``LpProblem``
        time_limit: 制限時間 [s]
        ratio_gap: 相対 MIP gap の許容値（``mip_rel_gap``）。None なら 0 = 真の最適解
        threads: HiGHS のスレッド数（複数インスタンスを並列に解くので既定 1）
        write_back: True なら解の値を PuLP 変数の ``varValue`` に書き戻す

    Raises:
        ImportError: ``highspy`` が入っていない場合
    """
    import highspy

    mps_path = tempfile.mktemp(suffix='.mps')
    problem.writeMPS(mps_path)

    h = highspy.Highs()
    h.setOptionValue('output_flag', False)
    h.setOptionValue('time_limit', float(time_limit))
    h.setOptionValue('mip_rel_gap', float(ratio_gap) if ratio_gap is not None else 0.0)
    h.setOptionValue('threads', int(threads))
    h.readModel(mps_path)

    start = time.time()
    h.run()
    elapsed = time.time() - start

    raw_status = _status_name(h.getModelStatus())
    status = _STATUS_MAP.get(raw_status, raw_status)
    info = h.getInfo()
    obj_val = getattr(info, 'objective_function_value', None)
    dual_bound = getattr(info, 'mip_dual_bound', None)
    reported_gap = getattr(info, 'mip_gap', None)

    # 解が無い場合 HiGHS は objective_function_value に 0.0 や inf を残すので、
    # status 側で実行可能性を判定する
    feasible = status in ('Optimal', 'TimeLimit') and getattr(info, 'primal_solution_status', 1) != 0
    if status == 'Optimal':
        feasible = True
    elif status in ('Infeasible', 'Unbounded', 'Empty'):
        feasible = False

    if not feasible:
        obj_val = None
        dual_bound = None
        reported_gap = None

    if write_back and feasible:
        lp = h.getLp()
        values = dict(zip(list(lp.col_names_), list(h.getSolution().col_value)))
        for var in problem.variables():
            if var.name in values:
                var.varValue = values[var.name]

    try:
        os.unlink(mps_path)
    except OSError:
        pass

    mip_gap, gap_kind = resolve_highs_gap(obj_val, dual_bound, reported_gap, ratio_gap)
    is_optimal = (status == 'Optimal') and (elapsed < time_limit - 1.0)

    return HighsSolveResult(
        status=status,
        raw_status=raw_status,
        obj_val=obj_val,
        dual_bound=dual_bound,
        mip_gap=mip_gap,
        gap_kind=gap_kind,
        elapsed_time=elapsed,
        is_optimal=is_optimal,
        feasible=feasible,
    )
