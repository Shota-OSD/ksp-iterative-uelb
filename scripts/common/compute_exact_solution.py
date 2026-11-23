#!/usr/bin/env python3
"""--skip-exact で生成したデータセットに厳密解を後付け計算するスクリプト.

既存の graph_*.gml + commodity_*.csv を読み込み、SolveExactSolution を実行して
exact_solution.csv を生成・追記する。config の solver_ratio_gap / solver_time_limit
がそのまま適用される。

使い方:
    # 全モード後付け計算
    python scripts/common/compute_exact_solution.py --config configs/rl_ksp/nsfnet_c30_rho03.json

    # パイロット: 5件だけ計算して時間見積もり
    python scripts/common/compute_exact_solution.py --config configs/rl_ksp/nsfnet_c30_rho03.json --num-samples 5

    # 既存 CSV を削除して再計算
    python scripts/common/compute_exact_solution.py --config configs/rl_ksp/nsfnet_c30_rho03.json --recompute

    # time_limit を上書き
    python scripts/common/compute_exact_solution.py --config configs/rl_ksp/nsfnet_c30_rho03.json --time-limit 60

    # 複数インスタンスを並列に解く（CBC 自体は各プロセスでシングルスレッド）
    python scripts/common/compute_exact_solution.py --config configs/rl_ksp/nsfnet_c30_rho03.json --workers 4
"""

import sys
import os
import csv
import argparse
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.common.config.config_manager import ConfigManager
from src.common.config.paths import (
    get_exact_solution_file,
    get_graph_file,
    get_commodity_file,
    get_mode_dir,
    BUCKET_SIZE,
)
from src.common.solvers.exact_ilp import SolveExactSolution


# 行の形式: [MLU, solve_time, mip_gap, status, gap_kind]
#
# 先頭 3 列は従来どおりで、``status`` と ``gap_kind`` を後ろに足しただけなので
# 先頭 3 列しか見ない既存の読み手（``DatasetReader`` / ``report_relative_diff.py`` /
# ``summarize_solve_time.py``）はそのまま動く。
#  * ``status``   : 'Optimal' / 'TimeLimit' / 'Infeasible' / 'Missing' / 'Error'
#                   HiGHS は実行不能を ``kInfeasible`` で返すので、MLU の値を見ずに
#                   「実行不能」と「L>=1 の解」を区別できる
#  * ``gap_kind`` : 'proven'（実測 gap）/ 'gap_bound'（ratioGap 打ち切りで真値不明）/
#                   'unknown'（決められず）
ROW_MISSING = [None, None, None, 'Missing', 'unknown']
ROW_ERROR = [None, None, None, 'Error', 'unknown']


def _solve_one(task):
    """1 インスタンスを解く（並列ワーカー用。ピクル可能にするためトップレベル関数）.

    Returns:
        (index, [obj_val, elapsed_time, mip_gap, status, gap_kind], message)
    """
    i, solver_type, graph_file, commodity_file, time_limit, ratio_gap = task
    if not os.path.exists(graph_file) or not os.path.exists(commodity_file):
        return i, list(ROW_MISSING), f"  [{i}] ファイルが存在しません。スキップ。"
    try:
        solver = SolveExactSolution(solver_type, commodity_file, graph_file)
        _, _, obj_val, elapsed_time, is_optimal, mip_gap = solver.solve_exact_solution_to_env(
            time_limit=time_limit, ratio_gap=ratio_gap
        )
    except Exception as e:  # noqa: BLE001 - ワーカー内の例外は行として記録する
        return i, list(ROW_ERROR), f"  [{i}] エラー: {e}"

    info = getattr(solver, 'last_solve_info', None)
    status = info.status if info is not None else ('Optimal' if is_optimal else 'TimeLimit')
    gap_kind = info.gap_kind if info is not None else 'unknown'

    # 実行不能は 1 列目を inf にする（CBC は L>=1 の値を返すのでそのまま）。
    # 「実行不能」と「L>=1 の解」の区別は status 列で行う。1 列目を空にすると
    # ``float(row[0])`` する既存の読み手（DatasetReader）が壊れるため inf を使う
    if status == 'Infeasible' and obj_val is None:
        obj_val = float('inf')

    gap_info = f", Gap<={mip_gap:.4f}" if mip_gap is not None else ""
    opt_mark = "✓" if is_optimal else "~"
    warn = ""
    if status == 'Infeasible':
        warn = "  (実行不能: L<=1 の解が存在しない)"
    elif obj_val is None or obj_val >= 1.0:
        warn = "  ⚠️ obj_val>=1.0: L<=1 で実行可能解が無い（--skip-exact 生成データ）可能性"
    msg = (f"  {opt_mark} [{i}] MLU={obj_val if obj_val is None else f'{obj_val:.6f}'}"
           f"{gap_info} ({elapsed_time:.1f}s) {status}/{gap_kind}{warn}")
    return i, [obj_val, elapsed_time, mip_gap, status, gap_kind], msg


def compute_exact_solutions_parallel(config, mode: str, num_data: int,
                                     time_limit: int, ratio_gap,
                                     start_index: int, exact_file, workers: int):
    """``start_index`` 以降を並列に解き、インデックス順に CSV へ追記する."""
    solver_type = getattr(config, 'solver_type', 'pulp')
    tasks = [
        (i, solver_type, str(get_graph_file(mode, i, config)),
         str(get_commodity_file(mode, i, config)), time_limit, ratio_gap)
        for i in range(start_index, num_data)
    ]
    # CSV は行番号 = data_idx なので、必ずインデックス順に追記する。
    # ProcessPoolExecutor.map は投入順に結果を返すので、届いた順にそのまま書ける。
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, row, msg in ex.map(_solve_one, tasks):
            with open(exact_file, 'a', newline='') as f:
                csv.writer(f).writerow(row)
            print(msg, flush=True)


def compute_exact_solutions(config, mode: str, num_data: int,
                             time_limit: int, ratio_gap, recompute: bool = False,
                             workers: int = 1):
    """既存データに対して厳密解を後付け計算し exact_solution.csv に保存する.

    Args:
        config: ConfigManager から取得した設定オブジェクト
        mode: 'train' / 'val' / 'test'
        num_data: 対象サンプル数
        time_limit: ILP ソルバーの制限時間 [秒]
        ratio_gap: CBC の ratioGap オプション（None なら真の最適解を要求）
        recompute: True なら既存 CSV を削除して最初から計算
    """
    solver_type = getattr(config, 'solver_type', 'pulp')
    exact_file = get_exact_solution_file(mode, config)

    if recompute and exact_file.exists():
        exact_file.unlink()
        print(f"[{mode}] 既存 CSV を削除: {exact_file}")

    # 再開サポート: 既存行数分はスキップ
    start_index = 0
    if exact_file.exists():
        try:
            with open(exact_file, 'r') as f:
                start_index = sum(1 for _ in csv.reader(f))
        except Exception:
            start_index = 0

    if start_index >= num_data:
        print(f"[{mode}] 全 {num_data} 件計算済み。スキップ。")
        return

    if start_index > 0:
        print(f"[{mode}] {start_index}/{num_data} 件完了済み。{start_index} から再開。")

    gap_str = f"ratioGap={ratio_gap}" if ratio_gap is not None else "厳密最適"
    print(f"[{mode}] {num_data - start_index} 件計算開始 "
          f"(time_limit={time_limit}s, {gap_str}, workers={workers})")

    if workers > 1:
        compute_exact_solutions_parallel(config, mode, num_data, time_limit,
                                         ratio_gap, start_index, exact_file, workers)
        print(f"[{mode}] 完了: {num_data} 件")
        return

    skipped = 0
    warned = 0

    for i in range(start_index, num_data):
        task = (i, solver_type, str(get_graph_file(mode, i, config)),
                str(get_commodity_file(mode, i, config)), time_limit, ratio_gap)
        _, row, msg = _solve_one(task)

        with open(exact_file, 'a', newline='') as f:
            csv.writer(f).writerow(row)

        status = row[3] if len(row) > 3 else None
        if status in ('Missing', 'Error'):
            skipped += 1
            print(msg, flush=True)
            continue
        if row[0] is None or row[0] >= 1.0:
            warned += 1
        if i % BUCKET_SIZE == 0 or row[0] is None or row[0] >= 1.0:
            print(msg, flush=True)

    print(f"[{mode}] 完了: {num_data} 件 (スキップ={skipped}, 警告={warned})")


def main():
    parser = argparse.ArgumentParser(description='--skip-exact データへの厳密解後付け計算')
    parser.add_argument('--config', type=str, required=True, help='設定ファイルのパス')
    parser.add_argument('--modes', type=str, nargs='+', default=['train', 'val', 'test'],
                        choices=['train', 'val', 'test'], help='対象モード (default: train val test)')
    parser.add_argument('--time-limit', type=int, default=None,
                        help='ILP ソルバー制限時間 [秒]（省略時は config の solver_time_limit を使用）')
    parser.add_argument('--recompute', action='store_true',
                        help='既存の exact_solution.csv を削除して最初から計算')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='パイロットテスト用: 指定数だけ計算して時間を見積もる')
    parser.add_argument('--workers', type=int, default=1,
                        help='並列に解くインスタンス数 (default: 1=逐次)。'
                             'CBC は各プロセスでシングルスレッドのまま')
    parser.add_argument('--solver', type=str, default=None,
                        choices=['pulp', 'mip', 'highs'],
                        help='config の solver_type を上書きする'
                             '（pulp=CBC, highs=HiGHS/highspy）')
    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("EXACT SOLUTION POST-COMPUTATION")
    print("=" * 60)

    config_manager = ConfigManager(args.config)
    config = config_manager.get_config()

    if args.solver is not None:
        config.solver_type = args.solver

    solver_time_limit = args.time_limit if args.time_limit is not None else getattr(config, 'solver_time_limit', 30)
    ratio_gap = getattr(config, 'solver_ratio_gap', None)

    print(f"  Config:      {args.config}")
    print(f"  Solver:      {getattr(config, 'solver_type', 'pulp')}")
    print(f"  Time limit:  {solver_time_limit}s")
    print(f"  Ratio gap:   {ratio_gap if ratio_gap is not None else '未指定（厳密最適）'}")
    print(f"  Workers:     {args.workers}")
    if args.num_samples:
        print(f"  Pilot test:  {args.num_samples} samples only")

    for mode in args.modes:
        mode_dir = get_mode_dir(mode, config)
        if not mode_dir.exists():
            print(f"\n[{mode}] ディレクトリが存在しません。スキップ。")
            continue

        num_data = getattr(config, f'num_{mode}_data', 0)
        if num_data == 0:
            print(f"\n[{mode}] num_{mode}_data=0。スキップ。")
            continue

        effective_num = min(num_data, args.num_samples) if args.num_samples else num_data
        print(f"\n[{mode}] {effective_num}/{num_data} 件")

        compute_exact_solutions(
            config, mode, effective_num,
            time_limit=solver_time_limit,
            ratio_gap=ratio_gap,
            recompute=args.recompute,
            workers=args.workers,
        )

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == '__main__':
    main()
