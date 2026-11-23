#!/usr/bin/env python3
"""KSP-Iterative を「``max_step`` 固定」と「局所最適で打ち切り」の 2 条件で eval する.

``sweep_max_step.py`` は軌跡を全部回してから任意の $T$ を切り出す（スイープ用）が、
本スクリプトは **環境自身の打ち切り条件**（``step_stop_mode``）をそのまま使って
1 インスタンスを 2 回走らせ、どちらも実運用と同じ経路で止める。

    old: step_stop_mode='max_step',      max_step=--max-step (既定 20)
    new: step_stop_mode='local_optimum', max_step=--safety-max-step (安全弁)

出力は ``sweep_max_step.py`` と同じ ``perT_{expt}.csv``（``T_label`` は
``"20"`` と ``"conv"``）なので、``report_relative_diff.py`` をそのまま通せる。
打ち切り理由・ステップ数は ``stopstats_{expt}.csv`` に別途書く。

``src/`` の評価ロジック（負荷率の計算）には手を入れていない。

使用例:
    python scripts/rl_ksp/eval_step_stop.py \
        --config configs/rl_ksp/stepsweep_nsfnet_c30_rho02_highs.json \
        --out-dir logs/issue104/data
"""

import argparse
import csv
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.common.config.config_manager import ConfigManager
from src.common.config.paths import (
    get_exact_solution_file,
    get_ksp_ilp_solution_file,
)
from src.rl_ksp.environment.rl_environment_fast import MinMaxLoadKSPsEnvFast

from sweep_max_step import (  # noqa: E402
    greedy_index0,
    is_feasible_denominator,
    load_solution_csv,
)

# perT_*.csv のヘッダ（sweep_max_step.py と同じ）
PER_T_FIELDS = [
    'expt', 'commodities', 'data_idx', 'T_label', 'T_effective',
    'mlu', 'time_s', 't_setup_s', 'sp_mlu',
    'exact_mlu', 'exact_time_s', 'exact_gap',
    'ksp_ilp_mlu', 'ksp_ilp_time_s', 'ksp_ilp_gap',
    'approx_exact_pct', 'approx_ksp_ilp_pct',
]

STOP_FIELDS = [
    'expt', 'commodities', 'data_idx', 'mode', 'step_stop_mode', 'max_step',
    'steps_run', 'conv_step', 'stop_reason', 'hit_max_step',
    'mlu_initial', 'mlu_final', 'time_s', 't_setup_s', 'step_time_s',
]


def run_once(env: MinMaxLoadKSPsEnvFast, data_idx: int) -> Dict:
    """環境自身の打ち切り条件で 1 インスタンスを done まで回す."""
    env.data_idx = data_idx
    env.reset_stop_stats()

    t0 = time.perf_counter()
    observation = env.reset('test')
    t_setup = time.perf_counter() - t0

    mlu0 = float(env.old_maxloadfactor)
    best = mlu0
    conv_step = 0
    steps = 0
    elapsed = 0.0
    mlu = mlu0

    while True:
        ts = time.perf_counter()
        action = greedy_index0(observation)
        observation, _reward, done, _info, max_load = env.step(action)
        elapsed += time.perf_counter() - ts

        steps += 1
        mlu = float(max_load)
        if best - mlu > env.improve_eps:
            best = mlu
            conv_step = steps
        if done:
            break

    return {
        'data_idx': data_idx,
        'steps_run': steps,
        'conv_step': conv_step,
        'stop_reason': env.last_stop_reason,
        'hit_max_step': 1 if env.last_stop_reason == 'max_step' else 0,
        'mlu_initial': mlu0,
        'mlu_final': mlu,
        'mlu_best': best,
        't_setup_s': t_setup,
        'step_time_s': elapsed,
        'time_s': t_setup + elapsed,
    }


def _mean(xs: List[float]) -> Optional[float]:
    return float(statistics.fmean(xs)) if xs else None


def _median(xs: List[float]) -> Optional[float]:
    return float(statistics.median(xs)) if xs else None


def eval_config(config_path: str, max_step: int, safety_max_step: int,
                num_instances: Optional[int], out_dir: Path) -> Dict:
    config = ConfigManager(config_path).get_config()
    config_dict = dict(config)
    expt = config_dict.get('expt_name', Path(config_path).stem)
    commodities = config_dict.get('num_commodities')

    n = config_dict.get('num_test_data', 20)
    if num_instances is not None:
        n = min(n, num_instances)

    K = config_dict.get('K', None)
    exact = load_solution_csv(get_exact_solution_file('test', config))
    ksp_ilp = load_solution_csv(get_ksp_ilp_solution_file('test', config, K)) if K else {}

    # old: max_step 固定 / new: 局所最適で打ち切り（max_step は安全弁）
    cfg_fixed = dict(config_dict)
    cfg_fixed['step_stop_mode'] = 'max_step'
    cfg_fixed['max_step'] = max_step

    cfg_local = dict(config_dict)
    cfg_local['step_stop_mode'] = 'local_optimum'
    cfg_local['max_step'] = safety_max_step

    print(f"\n{'=' * 74}")
    print(f"STEP-STOP EVAL: {expt}")
    print(f"{'=' * 74}")
    print(f"  config        : {config_path}")
    print(f"  dataset       : {config_dict.get('dataset_name')}")
    print(f"  |D| / K       : {commodities} / {K}")
    print(f"  instances     : {n}")
    print(f"  old (fixed)   : step_stop_mode=max_step, max_step={max_step}")
    print(f"  new (localopt): step_stop_mode=local_optimum, max_step={safety_max_step}")
    print(f"  exact rows    : {len(exact)}   ksp_ilp rows: {len(ksp_ilp)}")

    env_fixed = MinMaxLoadKSPsEnvFast(cfg_fixed)
    env_local = MinMaxLoadKSPsEnvFast(cfg_local)

    runs: List[Dict] = []
    for i in range(n):
        rf = run_once(env_fixed, i)
        rl = run_once(env_local, i)
        rf['mode'] = 'fixed'
        rl['mode'] = 'localopt'
        runs.append({'fixed': rf, 'localopt': rl})
        print(f"  [{i:3d}] SP {rf['mlu_initial']:.6f} | "
              f"T={max_step}: MLU {rf['mlu_final']:.6f} ({rf['time_s']:.4f}s) | "
              f"localopt: MLU {rl['mlu_final']:.6f} steps={rl['steps_run']} "
              f"T*={rl['conv_step']} ({rl['time_s']:.4f}s) {rl['stop_reason']}")

    out_dir.mkdir(parents=True, exist_ok=True)

    # --- perT_{expt}.csv（report_relative_diff.py 用） ---
    per_path = out_dir / f"perT_{expt}.csv"
    with open(per_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(PER_T_FIELDS)
        for pair in runs:
            for label, key in ((str(max_step), 'fixed'), ('conv', 'localopt')):
                r = pair[key]
                i = r['data_idx']
                ex, kx = exact.get(i), ksp_ilp.get(i)
                ex_ok = ex is not None and is_feasible_denominator(ex[0])
                kx_ok = kx is not None and is_feasible_denominator(kx[0])
                mlu = r['mlu_final']
                w.writerow([
                    expt, commodities, i, label, r['steps_run'],
                    mlu, r['time_s'], r['t_setup_s'], r['mlu_initial'],
                    ex[0] if ex else None, ex[1] if ex else None, ex[2] if ex else None,
                    kx[0] if kx else None, kx[1] if kx else None, kx[2] if kx else None,
                    (ex[0] / mlu * 100) if (ex_ok and mlu > 0) else None,
                    (kx[0] / mlu * 100) if (kx_ok and mlu > 0) else None,
                ])

    # --- stopstats_{expt}.csv（打ち切り理由とステップ数） ---
    stop_path = out_dir / f"stopstats_{expt}.csv"
    with open(stop_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=STOP_FIELDS, extrasaction='ignore')
        w.writeheader()
        for pair in runs:
            for key, mode_cfg in (('fixed', cfg_fixed), ('localopt', cfg_local)):
                row = dict(pair[key])
                row.update({
                    'expt': expt, 'commodities': commodities,
                    'step_stop_mode': mode_cfg['step_stop_mode'],
                    'max_step': mode_cfg['max_step'],
                })
                w.writerow(row)

    # --- 標準出力サマリ ---
    fx = [p['fixed'] for p in runs]
    lo = [p['localopt'] for p in runs]
    hit = sum(r['hit_max_step'] for r in lo)
    same = sum(1 for p in runs
               if abs(p['fixed']['mlu_final'] - p['localopt']['mlu_final']) <= 1e-12)
    better = sum(1 for p in runs
                 if p['localopt']['mlu_final'] < p['fixed']['mlu_final'] - 1e-12)
    worse = sum(1 for p in runs
                if p['localopt']['mlu_final'] > p['fixed']['mlu_final'] + 1e-12)
    print(f"\n  MLU mean      : T={max_step} {_mean([r['mlu_final'] for r in fx]):.6f}"
          f"  -> localopt {_mean([r['mlu_final'] for r in lo]):.6f}")
    print(f"  time mean [s] : T={max_step} {_mean([r['time_s'] for r in fx]):.4f}"
          f"  -> localopt {_mean([r['time_s'] for r in lo]):.4f}")
    print(f"  steps         : localopt mean {_mean([float(r['steps_run']) for r in lo]):.2f}"
          f"  median {_median([float(r['steps_run']) for r in lo]):.1f}"
          f"  max {max(r['steps_run'] for r in lo)}")
    print(f"  T* (localopt) : mean {_mean([float(r['conv_step']) for r in lo]):.2f}"
          f"  max {max(r['conv_step'] for r in lo)}")
    print(f"  安全弁 max_step={safety_max_step} に達したインスタンス: {hit}/{n}")
    print(f"  MLU 比較（localopt vs T={max_step}）: 改善 {better} / 同じ {same} / 悪化 {worse}")
    print(f"\n  -> {per_path}\n  -> {stop_path}")

    return {'expt': expt, 'runs': runs}


def main():
    ap = argparse.ArgumentParser(
        description='KSP-Iterative の max_step 固定 vs 局所最適打ち切りの eval')
    ap.add_argument('--config', nargs='+', required=True,
                    help='設定ファイルのパス（複数指定可）')
    ap.add_argument('--max-step', type=int, default=20,
                    help='旧条件の固定ステップ数 (default: 20)')
    ap.add_argument('--safety-max-step', type=int, default=500,
                    help='局所最適打ち切り時の安全弁 (default: 500)')
    ap.add_argument('--num-instances', type=int, default=None,
                    help='先頭から何インスタンス使うか (default: config の num_test_data)')
    ap.add_argument('--out-dir', default='logs/stepstop', help='出力ディレクトリ')
    args = ap.parse_args()

    out_dir = Path(args.out_dir).expanduser()
    for config_path in args.config:
        eval_config(config_path, args.max_step, args.safety_max_step,
                    args.num_instances, out_dir)

    print("\n" + "=" * 74)
    print("DONE")
    print("=" * 74)


if __name__ == '__main__':
    main()
