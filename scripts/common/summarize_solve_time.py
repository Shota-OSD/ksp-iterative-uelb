#!/usr/bin/env python3
"""solution CSV から ILP 計算時間・mip_gap を集計するスクリプト.

既存の ``exact_solution.csv`` / ``ksp_ilp_K{K}_solution.csv`` を読むだけで、
ILP を解き直さない。RQ2 (KSP-Iterative は ILP より計算時間が短く、ばらつきが
小さいか) 用の数値を実験ノートに転記する目的で使う。

出力:
    - solve time の mean / median / IQR (Q1-Q3) / min / max / std
    - mip_gap の分布 (0.0 件数 / 正の件数 / 欠損 / 平均 / 最大 / 目標 gap 超過)
    - タイムアウト到達率 (solve_time >= time_limit * 0.99)
    - 実験ノート貼り付け用の Markdown 表

使い方:
    # 6 スケールを一括集計 (test モード, K=10)
    python scripts/common/summarize_solve_time.py \
        --config configs/rl_ksp/nsfnet_c30_rho03.json \
                 configs/rl_ksp/nsfnet_c60_rho03.json \
                 configs/rl_ksp/nsfnet_c90_rho03.json \
                 configs/rl_ksp/nsfnet_c120_rho03.json \
                 configs/rl_ksp/nsfnet_c150_rho03.json \
                 configs/rl_ksp/nsfnet_c180_rho03.json

    # 期待行数を明示して検証 (行数が合わなければ終了コード 1)
    python scripts/common/summarize_solve_time.py --config ... --expected-rows 320

    # CSV を直接指定
    python scripts/common/summarize_solve_time.py --csv path/to/exact_solution.csv

    # JSON 出力
    python scripts/common/summarize_solve_time.py --config ... --json out/solve_time.json
"""

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.common.analysis.solve_time_stats import SolveTimeStats, summarize_file
from src.common.config.config_manager import ConfigManager
from src.common.config.paths import (
    get_dataset_name,
    get_exact_solution_file,
    get_ksp_ilp_solution_file,
)


def _fmt(value: Optional[float], digits: int = 3, suffix: str = '') -> str:
    return 'N/A' if value is None else f"{value:.{digits}f}{suffix}"


def print_stats(label: str, solver: str, stats: SolveTimeStats) -> None:
    """1 ファイル分の集計結果を表示する."""
    print(f"\n[{label}] {solver}")
    print(f"  File: {stats.path}")

    expected = '' if stats.expected_rows is None else f" (expected {stats.expected_rows})"
    mark = '' if stats.row_count_ok else '  ⚠️  行数不一致'
    print(f"  Rows: {stats.num_rows}{expected}{mark}")
    if stats.missing_rows:
        print(f"  Missing (空行/ソルバー失敗): {stats.missing_rows}")

    if stats.num_times == 0:
        print("  solve time: 有効な値がありません")
    else:
        print(f"  solve time [s] (n={stats.num_times}):")
        print(f"    mean   = {_fmt(stats.mean)}")
        print(f"    median = {_fmt(stats.median)}")
        print(f"    IQR    = {_fmt(stats.iqr)}  (Q1={_fmt(stats.q1)}, Q3={_fmt(stats.q3)})")
        print(f"    min    = {_fmt(stats.minimum)}")
        print(f"    max    = {_fmt(stats.maximum)}")
        print(f"    std    = {_fmt(stats.stdev)}")

    if stats.num_gaps == 0:
        print("  mip_gap: 記録なし")
    else:
        print(f"  mip_gap (n={stats.num_gaps}, 欠損={stats.gap_missing}):")
        print(f"    == 0.0 : {stats.gap_zero} ({100.0 * stats.gap_zero / stats.num_gaps:.1f}%)")
        print(f"    >  0.0 : {stats.gap_positive} ({100.0 * stats.gap_positive / stats.num_gaps:.1f}%)")
        print(f"    mean   = {_fmt(stats.gap_mean, 5)}")
        print(f"    max    = {_fmt(stats.gap_max, 5)}")
        if stats.gap_over_target is not None:
            print(f"    > 目標 gap ({stats.ratio_gap}): {stats.gap_over_target}")

    if stats.time_limit is None:
        print("  timeout: time_limit 不明のため判定なし")
    elif stats.timeout_count is None:
        print(f"  timeout: 判定不可 (time_limit={stats.time_limit}s)")
    else:
        print(f"  timeout (>= {stats.time_limit}s の 99%): "
              f"{stats.timeout_count}/{stats.num_times} ({_fmt(stats.timeout_rate, 1, '%')})")


def print_markdown(entries: List[Tuple[str, str, SolveTimeStats]]) -> None:
    """実験ノート貼り付け用の Markdown 表を表示する."""
    print("\n" + "=" * 72)
    print("MARKDOWN (実験ノート貼り付け用)")
    print("=" * 72 + "\n")
    print("| Dataset | Solver | n | mean [s] | median [s] | IQR [s] | max [s] | "
          "gap>0 | timeout |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, solver, s in entries:
        gap_cell = 'N/A' if s.num_gaps == 0 else f"{s.gap_positive}/{s.num_gaps}"
        if s.timeout_count is None:
            timeout_cell = 'N/A'
        else:
            timeout_cell = f"{s.timeout_count}/{s.num_times} ({_fmt(s.timeout_rate, 1, '%')})"
        print(f"| {label} | {solver} | {s.num_times} | {_fmt(s.mean)} | {_fmt(s.median)} | "
              f"{_fmt(s.iqr)} | {_fmt(s.maximum)} | {gap_cell} | {timeout_cell} |")


def collect_from_config(
    config_path: str,
    mode: str,
    K: Optional[int],
    expected_rows: Optional[int],
) -> List[Tuple[str, str, SolveTimeStats]]:
    """config 1 つ分の exact / KSP-ILP 集計結果を返す."""
    config = ConfigManager(config_path).get_config()
    label = get_dataset_name(config)
    k_value = K if K is not None else getattr(config, 'K', 10)
    expected = expected_rows if expected_rows is not None else getattr(config, f'num_{mode}_data', None)

    exact_limit = getattr(config, 'solver_time_limit', None)
    exact_gap = getattr(config, 'solver_ratio_gap', None)
    ksp_limit = getattr(config, 'ksp_ilp_time_limit', None) or exact_limit
    ksp_gap = getattr(config, 'ksp_ilp_ratio_gap', None)
    if ksp_gap is None:
        ksp_gap = exact_gap

    targets = [
        ('exact ILP', get_exact_solution_file(mode, config), exact_limit, exact_gap),
        (f'KSP-ILP (K={k_value})', get_ksp_ilp_solution_file(mode, config, k_value), ksp_limit, ksp_gap),
    ]

    entries: List[Tuple[str, str, SolveTimeStats]] = []
    for solver, path, time_limit, ratio_gap in targets:
        if not path.exists():
            print(f"\n[{label}] {solver}")
            print(f"  File: {path}")
            print("  ⚠️  ファイルが存在しません。スキップ。")
            continue
        stats = summarize_file(path, expected_rows=expected,
                               time_limit=time_limit, ratio_gap=ratio_gap)
        print_stats(label, solver, stats)
        entries.append((label, solver, stats))
    return entries


def main() -> int:
    parser = argparse.ArgumentParser(description='solution CSV から ILP 計算時間を集計する')
    parser.add_argument('--config', type=str, nargs='+', default=None,
                        help='設定ファイルのパス (複数指定可)')
    parser.add_argument('--csv', type=str, nargs='+', default=None,
                        help='solution CSV を直接指定する (複数指定可)')
    parser.add_argument('--mode', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='データモード (default: test)')
    parser.add_argument('--K', type=int, default=None,
                        help='KSP 候補パス数 (default: config の K 値)')
    parser.add_argument('--expected-rows', type=int, default=None,
                        help='期待行数 (default: config の num_{mode}_data)。'
                             '不一致なら警告し終了コード 1')
    parser.add_argument('--time-limit', type=float, default=None,
                        help='--csv 指定時のタイムアウト判定に使う制限時間 [秒]')
    parser.add_argument('--ratio-gap', type=float, default=None,
                        help='--csv 指定時の目標 MIP ギャップ')
    parser.add_argument('--json', type=str, default=None,
                        help='集計結果を JSON で書き出すパス')
    parser.add_argument('--allow-row-mismatch', action='store_true',
                        help='行数が期待値と違っても終了コード 0 で終える')
    args = parser.parse_args()

    if not args.config and not args.csv:
        parser.error('--config または --csv のいずれかを指定してください')

    print("\n" + "=" * 72)
    print("SOLVE TIME SUMMARY (from solution CSV)")
    print("=" * 72)
    print(f"  Mode: {args.mode}")

    entries: List[Tuple[str, str, SolveTimeStats]] = []

    for config_path in (args.config or []):
        entries.extend(collect_from_config(config_path, args.mode, args.K, args.expected_rows))

    for csv_path in (args.csv or []):
        path = Path(csv_path).expanduser()
        if not path.exists():
            print(f"\n  ⚠️  ファイルが存在しません: {path}")
            continue
        stats = summarize_file(path, expected_rows=args.expected_rows,
                               time_limit=args.time_limit, ratio_gap=args.ratio_gap)
        label = path.parent.parent.name or path.parent.name
        print_stats(label, path.name, stats)
        entries.append((label, path.name, stats))

    if not entries:
        print("\n集計対象がありません。")
        return 1

    print_markdown(entries)

    if args.json:
        json_path = Path(args.json).expanduser()
        json_path.parent.mkdir(parents=True, exist_ok=True)
        payload = []
        for label, solver, stats in entries:
            record = asdict(stats)
            record['path'] = str(stats.path)
            record['dataset'] = label
            record['solver'] = solver
            record['mode'] = args.mode
            record['timeout_rate'] = stats.timeout_rate
            record['row_count_ok'] = stats.row_count_ok
            payload.append(record)
        with open(json_path, 'w') as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"\nJSON を書き出しました: {json_path}")

    mismatched = [(label, solver, s) for label, solver, s in entries if not s.row_count_ok]
    if mismatched:
        print("\n" + "=" * 72)
        print("⚠️  行数が期待値と一致しないファイル")
        for label, solver, s in mismatched:
            print(f"  - [{label}] {solver}: {s.num_rows} 行 (expected {s.expected_rows}) {s.path}")
        print("=" * 72)
        if not args.allow_row_mismatch:
            return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
