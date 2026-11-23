#!/usr/bin/env python3
"""KSP-Iterative（``action_mode: greedy_index0``）の ``max_step`` スイープ.

``greedy_index0`` は決定論的（常に候補リストの先頭＝最大改善量を選ぶ）で、
``max_step`` は打ち切り位置しか変えない。つまり ``max_step=T`` の軌跡は
``max_step=T'`` (T' > T) の軌跡の接頭辞になる。
そこで各インスタンスを ``--t-max`` ステップまで **1 回だけ** 走らせ、各ステップ後の
MLU と累積時間を記録し、そこから任意の T の結果を切り出す。

収束（頭打ち）ステップ T* は「そのインスタンスで到達した最良 MLU に最初に到達した
ステップ」と定義する。時間 vs ステップ数を正しく測るため軌跡は常に ``--t-max``
ステップまで回し、``--patience`` は「末尾 patience ステップで改善がなければ
収束と見なす」判定にのみ使う。

``src/`` の評価ロジック（負荷率の計算）には手を入れず、
``MinMaxLoadKSPsEnvFast`` をそのまま使う。

使用例:
    python scripts/rl_ksp/sweep_max_step.py \
        --config configs/rl_ksp/stepsweep_nsfnet_c30_rho03.json \
        --out-dir logs/stepsweep
"""

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.common.config.config_manager import ConfigManager
from src.common.config.paths import (
    get_exact_solution_file,
    get_ksp_ilp_solution_file,
)
from src.rl_ksp.environment.rl_environment_fast import MinMaxLoadKSPsEnvFast

# 改善と見なす MLU の差（浮動小数の誤差を無視するため）
IMPROVE_EPS = 1e-12


def is_feasible_denominator(v: Optional[float]) -> bool:
    """ILP の解が近似率の分母として使えるか.

    exact_ilp / ksp_ilp はどちらも負荷率変数を ``L <= 1`` で定義しているため、
    ``L <= 1`` で実行可能解が無いインスタンスでは ``inf`` や 1.0 以上の値が
    記録される（``compute_exact_solution.py`` も ``>= 1.0`` を警告する）。
    そうした行は分母にできないので除外する。
    """
    if v is None:
        return False
    if v != v or v == float('inf'):  # nan / inf
        return False
    return 0.0 < v < 1.0


def greedy_index0(observation: List[float]) -> int:
    """``action_mode: greedy_index0`` と同じ行動選択.

    候補リストは改善量の降順にソート済みなので、``-100.0``（無効）でない
    最初のインデックスが最大改善量になる。
    """
    for i, val in enumerate(observation):
        if val != -100.0:
            return i
    return 0


def load_solution_csv(path: Path) -> Dict[int, Tuple[float, Optional[float], Optional[float]]]:
    """``[MLU, solve_time, mip_gap]`` 形式の CSV を行番号 → タプルで読む."""
    result: Dict[int, Tuple[float, Optional[float], Optional[float]]] = {}
    if not path.exists():
        return result

    def _f(parts: List[str], col: int) -> Optional[float]:
        if len(parts) <= col or parts[col] == '':
            return None
        try:
            return float(parts[col])
        except ValueError:
            return None

    with open(path, 'r') as f:
        for idx, row in enumerate(csv.reader(f)):
            if not row:
                continue
            mlu = _f(row, 0)
            if mlu is None:
                continue
            result[idx] = (mlu, _f(row, 1), _f(row, 2))
    return result


def run_instance(env: MinMaxLoadKSPsEnvFast, data_idx: int,
                 t_max: int, patience: int) -> Dict:
    """1 インスタンスを t_max ステップまで走らせ、ステップ毎の MLU と累積時間を返す."""
    env.data_idx = data_idx
    env.max_step = t_max + 1  # check_is_done で打ち切られないようにする

    t0 = time.perf_counter()
    observation = env.reset('test')
    t_setup = time.perf_counter() - t0

    phase = dict(env.phase_times)

    mlu0 = float(env.old_maxloadfactor)
    mlus: List[float] = []        # mlus[t-1] = ステップ t 実行後の MLU
    cum_step_time: List[float] = []

    best = mlu0
    best_step = 0
    since_improve = 0
    elapsed = 0.0

    for t in range(1, t_max + 1):
        ts = time.perf_counter()
        action = greedy_index0(observation)
        observation, _reward, done, _info, max_load = env.step(action)
        elapsed += time.perf_counter() - ts

        mlus.append(float(max_load))
        cum_step_time.append(elapsed)

        if best - float(max_load) > IMPROVE_EPS:
            best = float(max_load)
            best_step = t
            since_improve = 0
        else:
            since_improve += 1

        if done:
            break

    return {
        'data_idx': data_idx,
        'mlu_initial': mlu0,
        'mlus': mlus,
        'cum_step_time': cum_step_time,
        't_setup': t_setup,
        'phase': phase,
        'best_mlu': best,
        'conv_step': best_step,
        'steps_run': len(mlus),
        'converged': since_improve >= patience,
    }


def mlu_at(rec: Dict, T: int) -> float:
    """ステップ数 T で打ち切ったときの MLU（軌跡が短い場合は最終値）."""
    if T <= 0:
        return rec['mlu_initial']
    idx = min(T, rec['steps_run']) - 1
    if idx < 0:
        return rec['mlu_initial']
    return rec['mlus'][idx]


def time_at(rec: Dict, T: int) -> float:
    """ステップ数 T で打ち切ったときの総時間（reset + T ステップ）[s]."""
    if T <= 0:
        return rec['t_setup']
    idx = min(T, rec['steps_run']) - 1
    if idx < 0:
        return rec['t_setup']
    return rec['t_setup'] + rec['cum_step_time'][idx]


def _mean(xs: List[float]) -> Optional[float]:
    return float(statistics.fmean(xs)) if xs else None


def _std(xs: List[float]) -> Optional[float]:
    return float(statistics.stdev(xs)) if len(xs) > 1 else (0.0 if xs else None)


def _median(xs: List[float]) -> Optional[float]:
    return float(statistics.median(xs)) if xs else None


def sweep_config(config_path: str, t_grid: List[int], t_max: int,
                 patience: int, num_instances: Optional[int],
                 out_dir: Path) -> Dict:
    config_manager = ConfigManager(config_path)
    config = config_manager.get_config()
    config_dict = dict(config)
    expt = config_dict.get('expt_name', Path(config_path).stem)

    n = config_dict.get('num_test_data', 20)
    if num_instances is not None:
        n = min(n, num_instances)

    K = config_dict.get('K', None)
    exact = load_solution_csv(get_exact_solution_file('test', config))
    ksp_ilp = load_solution_csv(get_ksp_ilp_solution_file('test', config, K)) if K else {}

    print(f"\n{'=' * 70}")
    print(f"MAX_STEP SWEEP: {expt}")
    print(f"{'=' * 70}")
    print(f"  config          : {config_path}")
    print(f"  dataset         : {config_dict.get('dataset_name')}")
    print(f"  |D|             : {config_dict.get('num_commodities')}")
    print(f"  K               : {K}")
    print(f"  instances       : {n}")
    print(f"  t_max / patience: {t_max} / {patience}")
    print(f"  T grid          : {t_grid} + conv")
    print(f"  exact rows      : {len(exact)}   ksp_ilp rows: {len(ksp_ilp)}")

    env = MinMaxLoadKSPsEnvFast(config_dict)

    records: List[Dict] = []
    for i in range(n):
        rec = run_instance(env, i, t_max, patience)
        rec['exact'] = exact.get(i)
        rec['ksp_ilp'] = ksp_ilp.get(i)
        records.append(rec)
        print(f"  [{i:3d}] MLU {rec['mlu_initial']:.6f} -> {rec['best_mlu']:.6f}"
              f"  T*={rec['conv_step']}  steps={rec['steps_run']}"
              f"  setup={rec['t_setup']:.3f}s  step_total={rec['cum_step_time'][-1]:.3f}s"
              f"  {'(converged)' if rec['converged'] else '(t_max reached)'}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # --- trace CSV（ステップ毎の生データ） ---
    trace_path = out_dir / f"trace_{expt}.csv"
    with open(trace_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['expt', 'data_idx', 'step', 'mlu', 'cum_time'])
        for rec in records:
            w.writerow([expt, rec['data_idx'], 0, f"{rec['mlu_initial']:.10f}",
                        f"{rec['t_setup']:.6f}"])
            for t, (m, c) in enumerate(zip(rec['mlus'], rec['cum_step_time']), start=1):
                w.writerow([expt, rec['data_idx'], t, f"{m:.10f}",
                            f"{rec['t_setup'] + c:.6f}"])

    # --- per-instance × T の CSV ---
    labels: List[Tuple[str, Optional[int]]] = [(str(t), t) for t in t_grid]
    labels.append(('conv', None))  # None = インスタンス毎の T*

    per_path = out_dir / f"perT_{expt}.csv"
    rows: List[Dict] = []
    with open(per_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['expt', 'commodities', 'data_idx', 'T_label', 'T_effective',
                    'mlu', 'time_s', 't_setup_s', 'sp_mlu',
                    'exact_mlu', 'exact_time_s', 'exact_gap',
                    'ksp_ilp_mlu', 'ksp_ilp_time_s', 'ksp_ilp_gap',
                    'approx_exact_pct', 'approx_ksp_ilp_pct'])
        for rec in records:
            for label, T in labels:
                Teff = rec['conv_step'] if T is None else T
                mlu = mlu_at(rec, Teff)
                tm = time_at(rec, Teff)
                ex = rec['exact']
                kx = rec['ksp_ilp']
                ex_ok = ex is not None and is_feasible_denominator(ex[0])
                kx_ok = kx is not None and is_feasible_denominator(kx[0])
                ap_ex = (ex[0] / mlu * 100) if (ex_ok and mlu > 0) else None
                ap_kx = (kx[0] / mlu * 100) if (kx_ok and mlu > 0) else None
                row = {
                    'expt': expt,
                    'commodities': config_dict.get('num_commodities'),
                    'data_idx': rec['data_idx'],
                    'T_label': label,
                    'T_effective': Teff,
                    'mlu': mlu,
                    'time_s': tm,
                    't_setup_s': rec['t_setup'],
                    'sp_mlu': rec['mlu_initial'],
                    'exact_mlu': ex[0] if ex else None,
                    'exact_time_s': ex[1] if ex else None,
                    'exact_gap': ex[2] if ex else None,
                    'ksp_ilp_mlu': kx[0] if kx else None,
                    'ksp_ilp_time_s': kx[1] if kx else None,
                    'ksp_ilp_gap': kx[2] if kx else None,
                    'approx_exact_pct': ap_ex,
                    'approx_ksp_ilp_pct': ap_kx,
                }
                rows.append(row)
                w.writerow([row[k] for k in (
                    'expt', 'commodities', 'data_idx', 'T_label', 'T_effective',
                    'mlu', 'time_s', 't_setup_s', 'sp_mlu',
                    'exact_mlu', 'exact_time_s', 'exact_gap',
                    'ksp_ilp_mlu', 'ksp_ilp_time_s', 'ksp_ilp_gap',
                    'approx_exact_pct', 'approx_ksp_ilp_pct')])

    # --- 集計 CSV ---
    sum_path = out_dir / f"summary_{expt}.csv"
    summary_rows = []
    with open(sum_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['expt', 'commodities', 'T_label', 'T_mean', 'n',
                    'mlu_mean', 'mlu_median',
                    'approx_exact_mean_pct', 'approx_exact_std_pct',
                    'approx_ksp_ilp_mean_pct', 'approx_ksp_ilp_std_pct',
                    'time_mean_s', 'time_median_s', 'time_max_s'])
        for label, _T in labels:
            sel = [r for r in rows if r['T_label'] == label]
            ap_ex = [r['approx_exact_pct'] for r in sel if r['approx_exact_pct'] is not None]
            ap_kx = [r['approx_ksp_ilp_pct'] for r in sel if r['approx_ksp_ilp_pct'] is not None]
            tms = [r['time_s'] for r in sel]
            mlus = [r['mlu'] for r in sel]
            srow = {
                'expt': expt,
                'commodities': config_dict.get('num_commodities'),
                'T_label': label,
                'T_mean': _mean([float(r['T_effective']) for r in sel]),
                'n': len(sel),
                'mlu_mean': _mean(mlus),
                'mlu_median': _median(mlus),
                'approx_exact_mean_pct': _mean(ap_ex),
                'approx_exact_std_pct': _std(ap_ex),
                'approx_ksp_ilp_mean_pct': _mean(ap_kx),
                'approx_ksp_ilp_std_pct': _std(ap_kx),
                'time_mean_s': _mean(tms),
                'time_median_s': _median(tms),
                'time_max_s': max(tms) if tms else None,
            }
            summary_rows.append(srow)
            w.writerow([srow[k] for k in (
                'expt', 'commodities', 'T_label', 'T_mean', 'n',
                'mlu_mean', 'mlu_median',
                'approx_exact_mean_pct', 'approx_exact_std_pct',
                'approx_ksp_ilp_mean_pct', 'approx_ksp_ilp_std_pct',
                'time_mean_s', 'time_median_s', 'time_max_s')])

    # --- 標準出力サマリ ---
    conv_steps = [float(r['conv_step']) for r in records]
    print(f"\n  T*（頭打ちステップ）: mean={_mean(conv_steps):.2f} "
          f"median={_median(conv_steps):.1f} min={min(conv_steps):.0f} max={max(conv_steps):.0f}")
    not_conv = [r['data_idx'] for r in records if not r['converged']]
    if not_conv:
        print(f"  ⚠️  末尾 {patience} ステップで改善が続いたインスタンス: {not_conv}")

    n_ex = sum(1 for r in records
               if r['exact'] is not None and is_feasible_denominator(r['exact'][0]))
    n_kx = sum(1 for r in records
               if r['ksp_ilp'] is not None and is_feasible_denominator(r['ksp_ilp'][0]))
    print(f"  分母に使えるインスタンス: ILP {n_ex}/{len(records)}, "
          f"KSP-ILP {n_kx}/{len(records)}  (L<=1 で実行可能解があるもの)")
    n_over1 = sum(1 for r in records if r['best_mlu'] >= 1.0)
    print(f"  KSP-Iterative が収束時でも MLU>=1 のインスタンス: {n_over1}/{len(records)}")
    print(f"\n  {'T':>6s} {'MLU mean':>10s} {'Approx(exact)':>14s} "
          f"{'Approx(KSP-ILP)':>16s} {'time mean [s]':>14s}")
    for srow in summary_rows:
        def fmt(v, w_, p=4):
            return f"{v:{w_}.{p}f}" if v is not None else f"{'N/A':>{w_}s}"
        print(f"  {srow['T_label']:>6s} {fmt(srow['mlu_mean'], 10, 6)} "
              f"{fmt(srow['approx_exact_mean_pct'], 14, 2)} "
              f"{fmt(srow['approx_ksp_ilp_mean_pct'], 16, 2)} "
              f"{fmt(srow['time_mean_s'], 14, 4)}")
    print(f"\n  -> {trace_path}\n  -> {per_path}\n  -> {sum_path}")

    return {'expt': expt, 'records': records, 'summary': summary_rows}


def main():
    parser = argparse.ArgumentParser(description='KSP-Iterative max_step スイープ')
    parser.add_argument('--config', type=str, nargs='+', required=True,
                        help='設定ファイルのパス（複数指定可）')
    parser.add_argument('--steps', type=int, nargs='+', default=[20, 50, 100, 200],
                        help='評価する max_step の値 (default: 20 50 100 200)')
    parser.add_argument('--t-max', type=int, default=500,
                        help='各インスタンスを回すステップ数 (default: 500)')
    parser.add_argument('--patience', type=int, default=100,
                        help='末尾この回数で改善がなければ収束と見なす (default: 100)')
    parser.add_argument('--num-instances', type=int, default=None,
                        help='先頭から何インスタンス使うか (default: config の num_test_data)')
    parser.add_argument('--out-dir', type=str, default='logs/stepsweep',
                        help='出力ディレクトリ (default: logs/stepsweep)')
    args = parser.parse_args()

    t_grid = sorted(set(args.steps))
    out_dir = Path(args.out_dir)

    for config_path in args.config:
        sweep_config(config_path, t_grid, args.t_max, args.patience,
                     args.num_instances, out_dir)

    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == '__main__':
    main()
