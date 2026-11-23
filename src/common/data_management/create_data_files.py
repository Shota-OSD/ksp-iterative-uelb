import os
import csv
import math
import networkx as nx
from .data_maker import DataMaker
from src.common.solvers.exact_ilp import SolveExactSolution
from src.common.solvers.ksp_ilp import KspIlpSolver
from src.common.config.paths import get_mode_dir, get_graph_file, get_commodity_file, get_node_flow_file, get_ksp_ilp_solution_file, BUCKET_SIZE
import torch


def _count_completed_data(mode_dir, num_data):
    """完了済みデータの連続インデックス数を返す。

    exact_solution.csv の行数と、各インデックスの 3 ファイル
    (graph, commodity, node_flow) の存在を確認し、
    連続して揃っている最大インデックス+1 を返す。
    """
    exact_file = mode_dir / "exact_solution.csv"
    if not exact_file.exists():
        return 0

    # exact_solution.csv の行数を取得
    try:
        with open(exact_file, 'r') as f:
            csv_rows = list(csv.reader(f))
        num_csv_rows = len(csv_rows)
    except Exception:
        return 0

    if num_csv_rows == 0:
        return 0

    # 各インデックスの 3 ファイルが揃っているか確認
    completed = 0
    for i in range(min(num_csv_rows, num_data)):
        bucket = i - (i % BUCKET_SIZE)
        graph_path = mode_dir / "graph_file" / str(bucket) / f"graph_{i}.gml"
        commodity_path = mode_dir / "commodity_file" / str(bucket) / f"commodity_data_{i}.csv"
        node_flow_path = mode_dir / "node_flow_file" / str(bucket) / f"node_flow_{i}.csv"
        if graph_path.exists() and commodity_path.exists() and node_flow_path.exists():
            completed = i + 1
        else:
            break

    return completed


def _cleanup_incomplete(mode_dir, completed, num_data):
    """completed 以降の不完全データを削除し、exact_solution.csv を切り詰める。"""
    exact_file = mode_dir / "exact_solution.csv"

    # exact_solution.csv を completed 行に切り詰め
    if exact_file.exists():
        try:
            with open(exact_file, 'r') as f:
                rows = list(csv.reader(f))
            with open(exact_file, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(rows[:completed])
        except Exception:
            pass

    # completed 以降の個別ファイルを削除
    for i in range(completed, num_data):
        bucket = i - (i % BUCKET_SIZE)
        for subdir, prefix, suffix in [
            ("graph_file", "graph_", ".gml"),
            ("commodity_file", "commodity_data_", ".csv"),
            ("node_flow_file", "node_flow_", ".csv"),
        ]:
            path = mode_dir / subdir / str(bucket) / f"{prefix}{i}{suffix}"
            if path.exists():
                path.unlink()


def _write_filter_stats(mode_dir, config, data_mode, stats):
    """生成時のやり直し件数（フィルタ発火率）を CSV に追記する.

    生成ループは不適切なインスタンス（ILP が実行不能・フローが導けない・
    KSP-ILP が K 本の候補経路の下で実行可能解を持たない）を黙って作り直すので、
    「どの条件で何件やり直したか」が残らない。採用基準を条件間で揃えたか
    確認できるように ``generation_filter_stats.csv`` に 1 実行 1 行で追記する。
    （``--resume`` で再開した場合は複数行になる）

    ``flow_recon_failed_count`` は #110 で追加した列で、**復元に失敗したまま
    採用した**インスタンス件数。``infinit_loop_count`` は「復元失敗でやり直した
    件数」のままだが、#110 以降は定義上つねに 0 になる。
    """
    path = mode_dir / "generation_filter_stats.csv"
    fields = [
        'expt_name', 'dataset_name', 'graph_model', 'mode',
        'num_commodities', 'demand_lower', 'demand_higher',
        'num_data', 'start_index', 'generated',
        'skip_exact', 'K', 'solver_time_limit', 'solver_ratio_gap',
        'infinit_loop_count', 'incorrect_value_count',
        'non_optimal_count', 'ksp_ilp_infeasible_count',
        'total_retries', 'retries_per_accepted',
        'flow_recon_failed_count',
    ]
    write_header = not path.exists()
    try:
        with open(path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow({k: stats.get(k) for k in fields})
        print(f"Filter stats -> {path}")
    except Exception as e:  # 統計の書き出し失敗でデータ生成を落とさない
        print(f"Warning: failed to write filter stats: {e}")


def create_data_files(config, data_mode="test", num_samples=None, skip_exact=False):
    """
    指定されたモードのデータファイル（グラフ、品種、厳密解など）を生成し保存する関数。

    Args:
        config: 設定オブジェクト（`num_{data_mode}_data` や `solver_type` を含む必要あり）。
        data_mode (str): データモード ("train", "val", "test")。デフォルトは "test"。
        num_samples (int, optional): 生成するサンプル数を上書き（パイロットテスト用）。
        skip_exact (bool): Trueの場合、厳密解の計算をスキップ。CLIフラグまたはconfigで制御。
    """
    # CLI フラグ or config で skip_exact を決定
    skip_exact = skip_exact or getattr(config, 'skip_exact', False)
    num_data = getattr(config, f'num_{data_mode}_data')
    if num_samples is not None:
        num_data = min(num_data, num_samples)
    solver_type = config.solver_type
    solver_time_limit = getattr(config, 'solver_time_limit', 30)
    solver_ratio_gap = getattr(config, 'solver_ratio_gap', None)
    require_optimal = getattr(config, 'require_optimal', True)
    Maker = DataMaker(config)

    mode_dir = get_mode_dir(data_mode, config)
    mode_dir.mkdir(parents=True, exist_ok=True)

    exact_file_name = str(mode_dir / "exact_solution.csv")
    K = getattr(config, 'K', None)
    ksp_ilp_time_limit = getattr(config, 'ksp_ilp_time_limit', 300)
    ksp_ilp_ratio_gap = getattr(config, 'ksp_ilp_ratio_gap', None)
    ksp_ilp_solver = None
    ksp_ilp_file = None
    if K is not None:
        ksp_ilp_solver = KspIlpSolver(solver_name='CBC', time_limit=ksp_ilp_time_limit, ratio_gap=ksp_ilp_ratio_gap)
        ksp_ilp_file = get_ksp_ilp_solution_file(data_mode, config, K)
    infinit_loop_count = 0
    incorrect_value_count = 0
    non_optimal_count = 0
    ksp_ilp_infeasible_count = 0
    flow_recon_failed_count = 0

    # 再開ロジック: 完了済みデータ数を確認
    start_index = _count_completed_data(mode_dir, num_data)

    if start_index >= num_data:
        print(f"All {num_data} {data_mode} data already completed. Skipping.")
        return

    if start_index > 0:
        print(f"Resuming {data_mode} data generation from index {start_index}/{num_data}")
        _cleanup_incomplete(mode_dir, start_index, num_data)
    else:
        if os.path.exists(exact_file_name):
            os.remove(exact_file_name)

    for i in range(start_index, num_data):
        data = i
        if data % BUCKET_SIZE == 0:
            print(f"{data} data was created.")

        # ディレクトリ番号の定義
        file_number = data - (data % BUCKET_SIZE)

        # ディレクトリ作成
        directories = ["graph_file", "commodity_file", "node_flow_file"]
        #directories = ["graph_file", "commodity_file", "edge_file", "node_flow_file", "edge_flow_file"]
        for directory in directories:
            (mode_dir / directory / str(file_number)).mkdir(parents=True, exist_ok=True)

        # ファイル名の定義
        graph_file_name = str(mode_dir / "graph_file" / str(file_number) / f"graph_{data}.gml")
        commodity_file_name = str(mode_dir / "commodity_file" / str(file_number) / f"commodity_data_{data}.csv")
        node_flow_file_name = str(mode_dir / "node_flow_file" / str(file_number) / f"node_flow_{data}.csv")
        #edge_file_name = str(mode_dir / "edge_file" / str(file_number) / f"edge_numbering_{data}.csv")
        #edge_flow_file_name = str(mode_dir / "edge_flow_file" / str(file_number) / f"edge_flow_{data}.csv")

        # グラフ作成
        G = Maker.create_graph()

        # 品種作成
        commodity_list = Maker.generate_commodity()

        # グラフ保存
        nx.write_gml(G, graph_file_name)

        # 品種保存
        with open(commodity_file_name, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerows(commodity_list)

        # 作成したデータが適切でない場合のやり直し
        # (厳密解が実行不能、または KSP-ILP が K 本の候補パスの下で実行可能解を
        #  持たない場合は、グラフ・品種を再生成してやり直す)
        #
        # #110: **フロー復元の成否は採用基準から外した。** 復元できるかどうかは
        # インスタンスの難しさではなく ILP が返した解の形（s→t 経路から切り離された
        # 閉路が残っているか）に依存するので、復元できなかったインスタンスも
        # そのまま採用し、node_flow を空で書き出して件数だけ記録する。
        # node_flow を使うのは GCN の教師あり学習だけで、参照解としての ILP の値
        # （objective_value）には影響しない。
        while True:
            is_valid = True
            recon_failed = False

            if not skip_exact:
                # 厳密解の計算
                try:
                    E = SolveExactSolution(solver_type, commodity_file_name, graph_file_name)
                    flow_var_kakai, edge_list, objective_value, elapsed_time, is_optimal, exact_mip_gap = E.solve_exact_solution_to_env(time_limit=solver_time_limit, ratio_gap=solver_ratio_gap)
                    node_flow_matrix, edge_flow_matrix, recon_failed = E.generate_flow_matrices(flow_var_kakai)
                except Exception as e:
                    print(f"Error in exact solution calculation for data {data}: {e}")
                    recon_failed = True
                    is_optimal = False
                    objective_value = 1.0  # エラーの場合は1.0として扱う（やり直す）
                    exact_mip_gap = None

                # ILP が実行可能解を持たない（または最適性未証明）場合のやり直し
                if objective_value is None or objective_value >= 1.0:
                    incorrect_value_count += 1
                    is_valid = False
                elif require_optimal and not is_optimal:
                    non_optimal_count += 1
                    is_valid = False

            # KSP-ILP: K 本の候補パスに限定した場合の実行可能性を検証
            ksp_result = None
            if is_valid and ksp_ilp_solver is not None:
                ksp_result = ksp_ilp_solver.solve_from_files(data, data_mode, config, K)
                if ksp_result.status != 'Optimal':
                    ksp_ilp_infeasible_count += 1
                    is_valid = False

            if is_valid:
                break

            # やり直し: グラフと品種を再生成
            G = Maker.create_graph()
            commodity_list = Maker.generate_commodity()
            nx.write_gml(G, graph_file_name)
            with open(commodity_file_name, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(commodity_list)

        if not skip_exact:
            # 厳密解保存
            with open(exact_file_name, 'a', newline='') as f:
                out = csv.writer(f)
                out.writerow([objective_value, elapsed_time, exact_mip_gap])

            # 厳密解ノードフロー保存
            # 復元に失敗した場合は空ファイルを書き出す（#110）。
            # DatasetReader 側で flow_valid=False として扱い、GCN の教師あり学習の
            # 損失・クラス重みから除外される
            if recon_failed:
                flow_recon_failed_count += 1
                print(f"  Flow reconstruction failed for data {data}: "
                      f"accepted with empty node_flow (MLU={objective_value})")
            with open(node_flow_file_name, 'w', newline='') as file:
                writer = csv.writer(file)
                if not recon_failed:
                    for row in node_flow_matrix:
                        writer.writerow(row)

        # KSP-ILP 保存
        if ksp_ilp_solver is not None:
            with open(ksp_ilp_file, 'a', newline='') as f:
                csv.writer(f).writerow([ksp_result.alpha, ksp_result.elapsed_time, ksp_result.mip_gap])
            if data % BUCKET_SIZE == 0:
                gap_str = f", Gap={ksp_result.mip_gap:.4f}" if ksp_result.mip_gap is not None else ""
                print(f"  KSP-ILP: {data}/{num_data} (MLU={ksp_result.alpha:.6f}{gap_str})")

        """必要ないので一旦スキップ
        # 厳密解エッジフロー保存
        with open(edge_flow_file_name, 'w', newline='') as file:
            writer = csv.writer(file)
            for row in edge_flow_matrix:
                writer.writerow(row)
        
        # エッジ保存
        with open(edge_file_name, 'w', newline='') as file:
            writer = csv.writer(file)
            for item in edge_list:
                writer.writerow([item[0], item[1][0], item[1][1]])
        """
    
    print(f"Data generation completed: {num_data} data created.")
    if not skip_exact:
        print(f"Incorrect values (retried): {incorrect_value_count}, "
              f"Non-optimal (retried): {non_optimal_count}, "
              f"Flow reconstruction failed (accepted): {flow_recon_failed_count} "
              f"(time_limit={solver_time_limit}s)")
    if ksp_ilp_solver is not None:
        print(f"KSP-ILP (K={K}) infeasible retries: {ksp_ilp_infeasible_count}")

    generated = num_data - start_index
    total_retries = (infinit_loop_count + incorrect_value_count
                     + non_optimal_count + ksp_ilp_infeasible_count)
    _write_filter_stats(mode_dir, config, data_mode, {
        'expt_name': getattr(config, 'expt_name', None),
        'dataset_name': getattr(config, 'dataset_name', None),
        'graph_model': getattr(config, 'graph_model', None),
        'mode': data_mode,
        'num_commodities': getattr(config, 'num_commodities', None),
        'demand_lower': getattr(config, 'demand_lower', None),
        'demand_higher': getattr(config, 'demand_higher', None),
        'num_data': num_data,
        'start_index': start_index,
        'generated': generated,
        'skip_exact': skip_exact,
        'K': K,
        'solver_time_limit': solver_time_limit,
        'solver_ratio_gap': solver_ratio_gap,
        'infinit_loop_count': infinit_loop_count,
        'incorrect_value_count': incorrect_value_count,
        'non_optimal_count': non_optimal_count,
        'ksp_ilp_infeasible_count': ksp_ilp_infeasible_count,
        'total_retries': total_retries,
        'retries_per_accepted': (total_retries / generated) if generated else None,
        'flow_recon_failed_count': flow_recon_failed_count,
    })


def resolve_ksp_ilp_solver_name(config) -> str:
    """KSP-ILP に使うソルバー名を config から決める.

    ``ksp_ilp_solver`` が指定されていればそれを使い、無ければ Exact ILP 側の
    ``solver_type`` に追従する（``"highs"`` なら KSP-ILP も HiGHS）。
    参照解の 2 つを別ソルバーで解くと比較の意味が薄れるため既定で揃える。
    """
    explicit = getattr(config, 'ksp_ilp_solver', None)
    if explicit:
        return str(explicit)
    if str(getattr(config, 'solver_type', 'pulp')).lower() == 'highs':
        return 'highs'
    return 'CBC'


def compute_ksp_ilp_solutions(config, data_mode, num_data, K, time_limit=30, ratio_gap=None,
                              solver_name=None):
    """既存データに対して KSP-ILP を事前計算し CSV に保存する.

    1 行の形式は ``[load_factor, elapsed_time, mip_gap, status, gap_kind]``。
    先頭 3 列は従来どおりで ``status`` / ``gap_kind`` を後ろに足しただけなので、
    先頭 3 列しか見ない既存の読み手は壊れない。
    既に完了済みの行はスキップする。

    Args:
        config: 設定オブジェクト
        data_mode: 'train', 'val', 'test'
        num_data: データ数
        K: KSP 候補パス数
        time_limit: ILP ソルバーの制限時間 [秒]
        ratio_gap: ratioGap / mip_rel_gap (例 0.05 = 5% で打ち切り)。None なら真の最適解まで解く。
            Exact ILP 側 (``solver_ratio_gap``) と揃えないと、片側だけ準最適解になり
            KSP-ILP の MLU が Exact を下回る逆転が起きる (#90)。
        solver_name: ソルバー名。省略時は ``resolve_ksp_ilp_solver_name(config)``
    """
    ksp_ilp_file = get_ksp_ilp_solution_file(data_mode, config, K)

    # 完了済み行数を確認（再開サポート）
    start_index = 0
    if ksp_ilp_file.exists():
        try:
            with open(ksp_ilp_file, 'r') as f:
                start_index = sum(1 for _ in csv.reader(f))
        except Exception:
            start_index = 0

    if start_index >= num_data:
        print(f"KSP-ILP (K={K}) for {data_mode}: all {num_data} already computed. Skipping.")
        return

    if start_index > 0:
        print(f"KSP-ILP (K={K}) for {data_mode}: resuming from index {start_index}/{num_data}")

    if solver_name is None:
        solver_name = resolve_ksp_ilp_solver_name(config)
    print(f"Computing KSP-ILP solutions (K={K}) for {data_mode} data... "
          f"(solver={solver_name})")
    solver = KspIlpSolver(solver_name=solver_name, time_limit=time_limit, ratio_gap=ratio_gap)

    for i in range(start_index, num_data):
        result = solver.solve_from_files(i, data_mode, config, K)
        # 実行不能は従来どおり 1 列目に inf を書く（既存の読み手が float() できるように）。
        # 「実行不能」と「L>=1 の解」の区別は status 列で行う
        with open(ksp_ilp_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([result.alpha, result.elapsed_time, result.mip_gap,
                             result.solver_status, result.gap_kind])
        infeasible = not math.isfinite(result.alpha)
        if i % BUCKET_SIZE == 0 or infeasible:
            gap_str = f", Gap<={result.mip_gap:.4f}" if result.mip_gap is not None else ""
            mlu_str = 'inf' if infeasible else f"{result.alpha:.6f}"
            print(f"  KSP-ILP: {i}/{num_data} computed (MLU={mlu_str}{gap_str}, "
                  f"{result.solver_status}/{result.gap_kind})")

    print(f"KSP-ILP (K={K}) computation completed: {num_data} solutions saved to {ksp_ilp_file}")