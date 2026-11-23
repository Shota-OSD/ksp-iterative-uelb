#!/usr/bin/env python3
"""KSP-ILP 事前計算スクリプト.

既存データセットに対して KSP-ILP を計算し、ksp_ilp_K{K}_solution.csv に保存する。
train/val/test 全モードを一括処理する。

``--workers`` を付けると ``compute_exact_solution.py`` と同じようにインスタンス単位で
並列に解く（ソルバー自体は各プロセスでシングルスレッド）。
"""

import csv
import sys
import os
import argparse
import math
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.common.config.config_manager import ConfigManager
from src.common.config.paths import (
    BUCKET_SIZE,
    dataset_exists,
    get_commodity_file,
    get_graph_file,
    get_ksp_ilp_solution_file,
    get_mode_dir,
)
from src.common.data_management.create_data_files import (
    compute_ksp_ilp_solutions,
    resolve_ksp_ilp_solver_name,
)


def _solve_one(task):
    """1 インスタンスの KSP-ILP を解く（並列ワーカー用のトップレベル関数）.

    ``KspIlpSolver.solve_from_files`` は config からパスを引くだけなので、
    config の代わりにグラフ・品種のファイルパスを直接渡せるようにしている。

    Returns:
        (index, [alpha, elapsed_time, mip_gap, status, gap_kind], message)
    """
    import networkx as nx  # ワーカー側で遅延 import（親の import コストを増やさない）

    from src.common.graph.k_shortest_path import KShortestPathFinder
    from src.common.solvers.ksp_ilp import KspIlpSolver

    i, graph_file, commodity_file, K, solver_name, time_limit, ratio_gap = task
    G = nx.read_gml(graph_file, destringizer=int)
    commodity_list = []
    with open(commodity_file, 'r') as f:
        for row in csv.reader(f):
            if len(row) >= 3:
                commodity_list.append([int(row[0]), int(row[1]), int(row[2])])

    ksps = KShortestPathFinder().search_k_shortest_paths(G, commodity_list, K)
    solver = KspIlpSolver(solver_name=solver_name, time_limit=time_limit,
                          ratio_gap=ratio_gap)
    result = solver.solve(G, commodity_list, ksps)

    infeasible = not math.isfinite(result.alpha)
    gap_str = f", Gap<={result.mip_gap:.4f}" if result.mip_gap is not None else ""
    mlu_str = 'inf' if infeasible else f"{result.alpha:.6f}"
    msg = (f"  KSP-ILP: {i} computed (MLU={mlu_str}{gap_str}, "
           f"{result.solver_status}/{result.gap_kind})")
    return i, [result.alpha, result.elapsed_time, result.mip_gap,
               result.solver_status, result.gap_kind], msg


def compute_ksp_ilp_parallel(config, mode, num_data, K, solver_name,
                             time_limit, ratio_gap, workers):
    """``compute_ksp_ilp_solutions`` の並列版（CSV の行順は data_idx 順のまま）."""
    csv_path = get_ksp_ilp_solution_file(mode, config, K)
    start_index = 0
    if csv_path.exists():
        with open(csv_path) as f:
            start_index = sum(1 for _ in csv.reader(f))
    if start_index >= num_data:
        print(f"KSP-ILP (K={K}) for {mode}: all {num_data} already computed. Skipping.")
        return
    if start_index > 0:
        print(f"KSP-ILP (K={K}) for {mode}: resuming from index {start_index}/{num_data}")

    tasks = [
        (i, str(get_graph_file(mode, i, config)),
         str(get_commodity_file(mode, i, config)),
         K, solver_name, time_limit, ratio_gap)
        for i in range(start_index, num_data)
    ]
    print(f"KSP-ILP (K={K}) for {mode}: {len(tasks)} 件 (solver={solver_name}, "
          f"workers={workers})")

    # CSV は行番号 = data_idx なので、投入順に返る map の結果をそのまま追記する
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, row, msg in ex.map(_solve_one, tasks):
            with open(csv_path, 'a', newline='') as f:
                csv.writer(f).writerow(row)
            if i % BUCKET_SIZE == 0 or not math.isfinite(float(row[0])):
                print(msg, flush=True)

    print(f"KSP-ILP (K={K}) computation completed: {num_data} solutions saved to {csv_path}")


def main():
    parser = argparse.ArgumentParser(description='KSP-ILP 事前計算')
    parser.add_argument('--config', type=str, required=True,
                        help='設定ファイルのパス')
    parser.add_argument('--K', type=int, default=None,
                        help='KSP 候補パス数 (default: config の K 値)')
    parser.add_argument('--time-limit', type=int, default=30,
                        help='ILP ソルバーの制限時間 [秒] (default: 30)')
    parser.add_argument('--recompute', action='store_true',
                        help='既存の CSV を削除して再計算する')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='パイロットテスト用: 指定数だけ計算して時間を見積もる')
    parser.add_argument('--ratio-gap', type=float, default=None,
                        help='ratioGap / mip_rel_gap。未指定なら config の ksp_ilp_ratio_gap を使う')
    parser.add_argument('--solver', type=str, default=None,
                        help="ソルバー名を上書きする（'CBC' / 'highs' / 'HiGHS'）。"
                             "未指定なら config の ksp_ilp_solver、無ければ solver_type に追従")
    parser.add_argument('--workers', type=int, default=1,
                        help='並列に解くインスタンス数 (default: 1=逐次)。'
                             'ソルバーは各プロセスでシングルスレッドのまま')
    parser.add_argument('--modes', type=str, nargs='+', default=['train', 'val', 'test'],
                        choices=['train', 'val', 'test'],
                        help='対象モード (default: train val test)')
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("KSP-ILP PRE-COMPUTATION")
    print("=" * 60)

    config_manager = ConfigManager(args.config)
    config = config_manager.get_config()

    K = args.K if args.K is not None else getattr(config, 'K', 10)
    ratio_gap = args.ratio_gap if args.ratio_gap is not None else getattr(config, 'ksp_ilp_ratio_gap', None)
    solver_name = args.solver if args.solver is not None else resolve_ksp_ilp_solver_name(config)

    print(f"  Config: {args.config}")
    print(f"  K: {K}")
    print(f"  Solver: {solver_name}")
    print(f"  Time limit: {args.time_limit}s")
    print(f"  Ratio gap: {ratio_gap if ratio_gap is not None else 'なし (真の最適解まで探索)'}")
    if args.num_samples:
        print(f"  Pilot test: {args.num_samples} samples only")

    print(f"  Workers: {args.workers}")
    modes = args.modes

    for mode in modes:
        if not dataset_exists(config, modes=(mode,)):
            print(f"\n[{mode}] データが存在しません。スキップ。")
            continue

        num_data = getattr(config, f'num_{mode}_data', 0)
        if num_data == 0:
            print(f"\n[{mode}] num_{mode}_data=0。スキップ。")
            continue

        # --recompute の場合、既存 CSV を削除
        if args.recompute:
            csv_path = get_ksp_ilp_solution_file(mode, config, K)
            if csv_path.exists():
                csv_path.unlink()
                print(f"\n[{mode}] 既存 CSV を削除: {csv_path}")

        effective_num = min(num_data, args.num_samples) if args.num_samples else num_data
        print(f"\n[{mode}] {effective_num}/{num_data} 件")
        if args.workers > 1:
            compute_ksp_ilp_parallel(config, mode, effective_num, K, solver_name,
                                     args.time_limit, ratio_gap, args.workers)
        else:
            compute_ksp_ilp_solutions(config, mode, effective_num, K, args.time_limit,
                                      ratio_gap=ratio_gap, solver_name=solver_name)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == '__main__':
    main()
