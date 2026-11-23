"""
ネットワーク負荷強度 ρ を config から計算し、目標 ρ に合う demand_higher を逆算する。

    ρ = Σ u_d · L̄ / Σ c_e

- L̄   : 全順序ペアの最短経路長（ホップ数）の平均。品種ペアは全順序ペアから一様に選ぶので期待値と一致する
- Σ u_d: |D| · (demand_lower + demand_higher) / 2（期待値）
- Σ c_e: 有向辺数 · (capacity_lower + capacity_higher) / 2（期待値）

``--per-instance`` を付けると、生成済みデータセットの各インスタンスについて
**実データの** ρ を計算する。

    ρ_i = Σ_d u_d · hop(s_d, t_d) / Σ_e c_e

- hop(s,t): そのインスタンスのグラフ上の最短ホップ数
- u_d, c_e: commodity_data_i.csv / graph_i.gml の実際の値

Usage:
    python scripts/common/compute_rho.py --config configs/rl_ksp/nsfnet_c30_rho03.json
    python scripts/common/compute_rho.py --config configs/rl_ksp/germany50_c180_rho03.json --target-rho 0.2857

    # 実データの ρ 分布（test の先頭 20 件、CSV 出力つき）
    python scripts/common/compute_rho.py --config configs/rl_ksp/stepsweep_nsfnet_c30_rho03.json \
        --per-instance --mode test --num-samples 20 --csv logs/rho_nsfnet_c30.csv
"""

import argparse
import csv
import os
import statistics
import sys

import networkx as nx

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from src.common.config.config import get_config
from src.common.config.paths import get_commodity_file, get_graph_file
from src.common.data_management.data_maker import DataMaker


def instance_rho(graph_file: str, commodity_file: str):
    """1 インスタンスの実データから ρ を計算する.

    Returns:
        (rho, total_demand_hops, total_capacity, mean_hops, num_commodities)
    """
    G = nx.read_gml(graph_file, destringizer=int)
    capacities = nx.get_edge_attributes(G, 'capacity')
    total_capacity = float(sum(capacities.values()))

    total_demand_hops = 0.0
    total_demand = 0.0
    hops = []
    with open(commodity_file, 'r') as f:
        for row in csv.reader(f):
            if len(row) < 3:
                continue
            s, t, u = int(row[0]), int(row[1]), float(row[2])
            h = nx.shortest_path_length(G, s, t)
            hops.append(h)
            total_demand_hops += u * h
            total_demand += u

    rho = total_demand_hops / total_capacity if total_capacity > 0 else float('nan')
    mean_hops = statistics.fmean(hops) if hops else float('nan')
    return rho, total_demand_hops, total_capacity, mean_hops, len(hops), total_demand


def report_per_instance(config, mode: str, num_samples: int, csv_path=None):
    rows = []
    for i in range(num_samples):
        gf = get_graph_file(mode, i, config)
        cf = get_commodity_file(mode, i, config)
        if not gf.exists() or not cf.exists():
            print(f"  [{mode}:{i}] ファイルが存在しません。スキップ。")
            continue
        rho, dh, cap, mh, nc, td = instance_rho(str(gf), str(cf))
        rows.append({
            'mode': mode, 'data_idx': i, 'rho': rho,
            'sum_demand_hops': dh, 'sum_capacity': cap,
            'mean_hops': mh, 'num_commodities': nc, 'sum_demand': td,
        })
        print(f"  [{mode}:{i:3d}] ρ={rho:.4f}  Σu·hop={dh:,.0f}  Σc={cap:,.0f}  "
              f"mean_hop={mh:.3f}  |D|={nc}")

    if not rows:
        print("対象インスタンスがありません。")
        return

    rhos = [r['rho'] for r in rows]
    print(f"\n  ρ（実データ, n={len(rhos)}）")
    print(f"    mean   : {statistics.fmean(rhos):.4f}")
    print(f"    std    : {statistics.stdev(rhos):.4f}" if len(rhos) > 1 else "    std    : N/A")
    print(f"    median : {statistics.median(rhos):.4f}")
    print(f"    min/max: {min(rhos):.4f} / {max(rhos):.4f}")

    if csv_path:
        os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
        with open(csv_path, 'w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n  -> {csv_path}")


def main():
    parser = argparse.ArgumentParser(description='ネットワーク負荷強度 ρ の計算')
    parser.add_argument('--config', required=True)
    parser.add_argument('--target-rho', type=float, default=None,
                        help='指定すると、この ρ になる demand_higher を逆算して表示する')
    parser.add_argument('--per-instance', action='store_true',
                        help='生成済みデータの各インスタンスについて実データの ρ を計算する')
    parser.add_argument('--mode', default='test', choices=['train', 'val', 'test'],
                        help='--per-instance の対象モード (default: test)')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='--per-instance で対象にする件数 (default: num_{mode}_data)')
    parser.add_argument('--csv', default=None,
                        help='--per-instance の結果を書き出す CSV パス')
    args = parser.parse_args()

    config = get_config(args.config)
    G = DataMaker(config).create_graph()

    num_arcs = G.number_of_edges()
    mean_hops = nx.average_shortest_path_length(G)
    mean_capacity = (config.capacity_lower + config.capacity_higher) / 2
    total_capacity = num_arcs * mean_capacity
    num_commodities = config.num_commodities
    total_demand = num_commodities * (config.demand_lower + config.demand_higher) / 2
    rho = total_demand * mean_hops / total_capacity

    print(f"config          : {args.config}")
    print(f"|V|, |E|(有向)  : {G.number_of_nodes()}, {num_arcs}")
    print(f"L̄ (平均ホップ)  : {mean_hops:.4f}  (直径 {nx.diameter(G)})")
    print(f"Σc_e (期待値)   : {total_capacity:,.0f}")
    print(f"Σu_d (期待値)   : {total_demand:,.0f}  (|D|={num_commodities}, "
          f"demand {config.demand_lower}–{config.demand_higher})")
    print(f"ρ               : {rho:.4f}")

    if args.target_rho is not None:
        target_total = args.target_rho * total_capacity / mean_hops
        demand_higher = round(2 * target_total / num_commodities - config.demand_lower)
        achieved = num_commodities * (config.demand_lower + demand_higher) / 2 * mean_hops / total_capacity
        print(f"\n目標 ρ={args.target_rho} → Σu_d={target_total:,.0f}, "
              f"demand_higher={demand_higher}（このとき ρ={achieved:.4f}）")

    if args.per_instance:
        num = args.num_samples
        if num is None:
            num = getattr(config, f'num_{args.mode}_data', 0)
        print(f"\n--- 実データの ρ（{args.mode}, 先頭 {num} 件）---")
        report_per_instance(config, args.mode, num, args.csv)


if __name__ == '__main__':
    main()
