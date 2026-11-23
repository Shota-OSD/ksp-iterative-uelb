#!/usr/bin/env python3
# Portions derived from RL-KSPs by Himeno Takahashi (2023-2025). Used with permission.
# (TODO: permission pending; see README "Provenance")
# Environment logic (candidate swap, observation, reward) is derived from RL-KSPs deepRLmain.py.
"""
Reinforcement Learning Environment for Graph Convolutional Network UELB
Refactored from deepRLmain.py to integrate with existing codebase
"""

import gymnasium as gym
import networkx as nx
import numpy as np
import random
import csv
import copy
import time
from typing import List, Tuple, Optional, Dict

from src.common.graph.k_shortest_path import KShortestPathFinder
from src.common.config.paths import get_graph_file, get_commodity_file

# 打ち切りモード
#   'max_step'      : ``max_step`` 回で必ず打ち切る（従来の挙動。既定）
#   'local_optimum' : 1 品種の経路入れ替えで得られる最大改善量が
#                     ``improve_eps`` 以下になったら打ち切る（best-improvement 型
#                     局所探索の標準的な終了条件）。``max_step`` は安全弁として残る
STOP_MODE_MAX_STEP = 'max_step'
STOP_MODE_LOCAL_OPTIMUM = 'local_optimum'
STEP_STOP_MODES = (STOP_MODE_MAX_STEP, STOP_MODE_LOCAL_OPTIMUM)

# 改善と見なす MLU の差の既定値（``scripts/rl_ksp/sweep_max_step.py`` の
# ``IMPROVE_EPS`` と同じ。浮動小数の誤差を改善と数えないため）
DEFAULT_IMPROVE_EPS = 1e-12

# 観測のパディング値（候補数が n_action に足りないときに詰める）
INVALID_OBS_VALUE = -100.0


class MinMaxLoadKSPsEnv(gym.core.Env):
    """
    強化学習環境クラス - K最短経路を用いた最大負荷率最小化問題
    """
    
    def __init__(self, config: dict):
        """
        環境の初期化
        
        Args:
            config: 設定辞書
        """
        super().__init__()
        
        self.config = config  # 設定を保存
        self.data_idx = 0  # データインデックス
        self.max_train_data = config.get('num_train_data', 100)  # 設定からデータ数を取得
        
        # パラメータの設定
        self.K = config.get('K', 10)
        self.n_action = config.get('n_action', 20)
        self.max_step = config.get('max_step', 20)

        # 打ち切り条件。未指定なら従来どおり max_step 固定（後方互換）
        self.step_stop_mode = str(
            config.get('step_stop_mode', STOP_MODE_MAX_STEP)
        ).lower()
        if self.step_stop_mode not in STEP_STOP_MODES:
            raise ValueError(
                f"Unknown step_stop_mode: {config.get('step_stop_mode')!r} "
                f"(expected one of {STEP_STOP_MODES})"
            )
        self.improve_eps = float(config.get('improve_eps', DEFAULT_IMPROVE_EPS))

        # 打ち切り理由の記録（'max_step' / 'local_optimum' / 'no_candidate'）
        self.last_stop_reason: Optional[str] = None
        # max_step（安全弁）に達したエピソード数
        self.max_step_reached_count = 0

        # 実際に使用したデータのインデックスを追跡
        self.current_used_data_idx = 0
        
        # 強化学習パラメータ
        self.initial_state = config.get('initial_state', 1)  # 1: 最短経路, 2: ランダム
        self.reward_state = config.get('reward_state', 2)    # 1: 最大負荷率, 2: 差分
        self.count_limit = config.get('count_limit', 100000)

        # local_optimum は観測値を「改善量」として読むので reward_state=2 専用。
        # reward_state=1 の観測は -（新しい最大負荷率）であって改善量ではない
        if self.step_stop_mode == STOP_MODE_LOCAL_OPTIMUM and self.reward_state != 2:
            raise ValueError(
                "step_stop_mode='local_optimum' requires reward_state=2 "
                f"(got reward_state={self.reward_state}): "
                "観測値を 1 品種入れ替えの改善量として読むため"
            )
        
        # 観測・行動空間の定義
        obs_low = config.get('obs_low', -20)
        obs_high = config.get('obs_high', 20)
        self.action_space = gym.spaces.Discrete(self.n_action)
        self.observation_space = gym.spaces.Box(
            low=obs_low, 
            high=obs_high, 
            shape=(self.n_action,),
            dtype=np.float32
        )
        
        # 状態変数の初期化
        self.time = 0
        self.candidate_list = []

        # step内フェーズ計測用
        self.enable_step_profiling = False
        self.step_phase_times: Dict[str, float] = {}
        
        # K最短経路探索器
        self.ksp_finder = KShortestPathFinder()
        
        # データ関連の初期化
        self.G = None
        self.commodity_list = []
        self.grouping = []
        self.pair_list = []
        self.allcommodity_ksps = []
        
    
    def search_combination(self, allcommodity_ksps: List[List[List[int]]]) -> List[List[List[int]]]:
        """初期状態：最短経路"""
        comb = []
        for z in range(len(allcommodity_ksps)):
            if len(allcommodity_ksps[z]) > 0:
                comb.append(allcommodity_ksps[z][0])
                # 乱数の数を揃えるため
                if len(allcommodity_ksps[z]) > 1:
                    random.choice(allcommodity_ksps[z])
            else:
                # 経路が見つからない場合は強制終了
                raise ValueError(f"FATAL ERROR: No paths found for commodity {z} (source: {self.commodity_list[z][0]}, target: {self.commodity_list[z][1]})")
        return [comb]
    
    def search_random_combination(self, allcommodity_ksps: List[List[List[int]]]) -> List[List[List[int]]]:
        """初期状態：ランダム"""
        comb = []
        for z in range(len(allcommodity_ksps)):
            if len(allcommodity_ksps[z]) > 0:
                comb.append(random.choice(allcommodity_ksps[z]))
            else:
                # 経路が見つからない場合は強制終了
                raise ValueError(f"FATAL ERROR: No paths found for commodity {z} (source: {self.commodity_list[z][0]}, target: {self.commodity_list[z][1]})")
        return [comb]
    
    def get_pair_list(self) -> List[List]:
        """品種と経路のペアを列挙"""
        pair_list = []
        for c in range(self.commodity):
            for p in range(len(self.allcommodity_ksps[c])):
                path = self.allcommodity_ksps[c][p]
                pair_list.append([c, path])
        return pair_list
    
    def exchange_path_action(self, grouping: List[List[int]], action: int) -> List[List[int]]:
        """行動の値に応じて経路交換"""
        new_grouping = grouping.copy()
        # Guard against out-of-range action
        if action >= len(self.candidate_list):
            # Return unchanged grouping if action is invalid
            return new_grouping
        c, path, cost = self.candidate_list[action]
        new_grouping[c] = path
        return new_grouping
    
    def exchange_path_pair(self, grouping: List[List[int]], c: int, path: List[int]) -> List[List[int]]:
        """候補を作成するための経路交換"""
        new_grouping = grouping.copy()
        new_grouping[c] = path
        return new_grouping
    
    def zero_one(self, grouping: List[List[int]]) -> List[List[int]]:
        """負荷率計算時の辺の変換0or1"""
        zo_combination = []
        for l in range(self.commodity):
            x_kakai = [0] * len(self.edges_notindex)
            for a in range(len(grouping[l])):
                if a == len(grouping[l]) - 1:
                    break
                edge_set = (grouping[l][a], grouping[l][a + 1])
                try:
                    idx = self.edges_notindex.index(edge_set)
                    x_kakai[idx] = 1
                except ValueError:
                    # 逆方向の辺も考慮
                    edge_set_rev = (grouping[l][a + 1], grouping[l][a])
                    try:
                        idx = self.edges_notindex.index(edge_set_rev)
                        x_kakai[idx] = 1
                    except ValueError:
                        pass  # 辺が存在しない場合
            zo_combination.append(x_kakai)
        return zo_combination
    
    def load_factor(self, grouping: List[List[int]]) -> List[float]:
        """負荷率計算"""
        loads = []
        zo_combination = self.zero_one(grouping)
        for e in range(len(self.edge_list)):
            load = sum(
                (zo_combination[l][e]) * (self.commodity_list[l][2])
                for l in range(self.commodity)
            ) / self.capacity_list[self.edge_list[e][1]]
            loads.append(load)
        return loads
    
    def max_load_factor(self, grouping: List[List[int]]) -> float:
        """最大負荷率計算"""
        loads = self.load_factor(grouping)
        return max(loads) if loads else 0.0
    
    def get_difference(self, grouping: List[List[int]]) -> float:
        """最大負荷率の変化差"""
        new_maxloadfactor = self.max_load_factor(grouping)
        difference = new_maxloadfactor - self.old_maxloadfactor
        return -1 * difference
    
    def get_reward_maxload(self, grouping: List[List[int]]) -> float:
        """報酬定義１：最大負荷率ベース"""
        return -1 * self.max_load_factor(grouping)
    
    def get_reward_difference(self, grouping: List[List[int]], bf_maxloadfactor: float) -> float:
        """報酬定義２：差分ベース"""
        new_maxloadfactor = self.max_load_factor(grouping)
        difference = new_maxloadfactor - bf_maxloadfactor
        return -1 * difference
    
    def get_observation(self, _profile_key_prefix: str = "") -> List[float]:
        """観測変数の取得"""
        p = self.enable_step_profiling and _profile_key_prefix
        grouping = self.grouping.copy()
        candidate_list = []

        t0 = time.perf_counter()
        self.old_maxloadfactor = self.max_load_factor(grouping)
        if p:
            self.step_phase_times[f"{_profile_key_prefix}_initial_mlf"] = \
                self.step_phase_times.get(f"{_profile_key_prefix}_initial_mlf", 0) + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        for pair in self.pair_list:
            c, path = pair
            if self.reward_state == 1:
                cost = self.get_reward_maxload(self.exchange_path_pair(grouping, c, path))
                if cost >= -1:
                    candidate_list.append([c, path, cost])
            elif self.reward_state == 2:
                cost = self.get_difference(self.exchange_path_pair(grouping, c, path))
                candidate_list.append([c, path, cost])
        if p:
            self.step_phase_times[f"{_profile_key_prefix}_pair_loop"] = \
                self.step_phase_times.get(f"{_profile_key_prefix}_pair_loop", 0) + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        self.candidate_list = sorted(candidate_list, key=lambda x: -x[2])[:self.n_action]
        if p:
            self.step_phase_times[f"{_profile_key_prefix}_sort"] = \
                self.step_phase_times.get(f"{_profile_key_prefix}_sort", 0) + (time.perf_counter() - t0)

        mask = [cand[2] for cand in self.candidate_list]

        if len(mask) < self.n_action:
            i = self.n_action - len(mask)
            for n in range(i):
                mask.append(-100.0)

        return mask
    
    def has_no_candidate(self) -> bool:
        """有効な経路入れ替え候補が 1 つも無いか（観測が全てパディング）."""
        return all(val == INVALID_OBS_VALUE for val in self.observation)

    def best_improvement(self) -> float:
        """現在の観測から、1 品種の経路入れ替えで得られる最大改善量を返す.

        ``reward_state=2`` の観測値は ``-(新しい MLU - 現在の MLU)`` なので、
        正なら MLU が下がる（改善する）。候補リストは改善量の降順に
        ソート済みなので先頭が最大改善量だが、パディング（``-100.0``）だけの
        場合もあるので max を取る。``get_observation`` が既に計算した値を
        読むだけで、追加の負荷率計算は行わない。
        """
        if not self.observation:
            return 0.0
        return max(self.observation)

    def is_local_optimum(self) -> bool:
        """局所最適か（最大改善量が ``improve_eps`` 以下）."""
        return self.best_improvement() <= self.improve_eps

    def check_is_done(self) -> bool:
        """終了条件の判定.

        ``step_stop_mode='max_step'``（既定）は従来どおり ``max_step`` 回で
        打ち切る。``'local_optimum'`` では局所最適に達した時点で打ち切り、
        ``max_step`` は安全弁（上限）としてのみ働く。
        """
        if self.step_stop_mode == STOP_MODE_LOCAL_OPTIMUM:
            if self.has_no_candidate():
                self.last_stop_reason = 'no_candidate'
                return True
            if self.is_local_optimum():
                self.last_stop_reason = STOP_MODE_LOCAL_OPTIMUM
                return True
            if self.time >= self.max_step:
                self.last_stop_reason = STOP_MODE_MAX_STEP
                self.max_step_reached_count += 1
                return True
            self.last_stop_reason = None
            return False

        # 既定（後方互換）: 判定の順序も従来どおり max_step を先に見る
        if self.time >= self.max_step:
            self.last_stop_reason = STOP_MODE_MAX_STEP
            self.max_step_reached_count += 1
            return True
        if self.has_no_candidate():
            self.last_stop_reason = 'no_candidate'
            return True
        self.last_stop_reason = None
        return False

    def reset_stop_stats(self) -> None:
        """打ち切り理由の集計をリセットする."""
        self.last_stop_reason = None
        self.max_step_reached_count = 0


    def reset_step_phase_times(self) -> None:
        """step内フェーズ計測をリセット"""
        self.step_phase_times = {}

    def step(self, action: int) -> Tuple[List[float], float, bool, dict, float]:
        """1ステップの実行"""
        self.time += 1
        p = self.enable_step_profiling

        t0 = time.perf_counter()
        observation = self.get_observation(_profile_key_prefix="obs1" if p else "")
        if p:
            self.step_phase_times["obs1_total"] = self.step_phase_times.get("obs1_total", 0) + (time.perf_counter() - t0)

        t0 = time.perf_counter()
        oldmaxload = self.max_load_factor(self.grouping)
        if p:
            self.step_phase_times["oldmaxload"] = self.step_phase_times.get("oldmaxload", 0) + (time.perf_counter() - t0)

        if all(val == INVALID_OBS_VALUE for val in observation):
            done = True
            self.last_stop_reason = 'no_candidate'
            info = {}
            if self.reward_state == 1:
                self.reward = self.get_reward_maxload(self.grouping)
            elif self.reward_state == 2:
                self.reward = self.get_reward_difference(self.grouping, oldmaxload)
            self.observation = self.get_observation(_profile_key_prefix="obs2" if p else "")
        else:
            t0 = time.perf_counter()
            self.grouping = self.exchange_path_action(self.grouping, action).copy()
            if p:
                self.step_phase_times["exchange"] = self.step_phase_times.get("exchange", 0) + (time.perf_counter() - t0)

            t0 = time.perf_counter()
            if self.reward_state == 1:
                self.reward = self.get_reward_maxload(self.grouping)
            elif self.reward_state == 2:
                self.reward = self.get_reward_difference(self.grouping, oldmaxload)
            if p:
                self.step_phase_times["reward"] = self.step_phase_times.get("reward", 0) + (time.perf_counter() - t0)

            t0 = time.perf_counter()
            self.observation = self.get_observation(_profile_key_prefix="obs2" if p else "")
            if p:
                self.step_phase_times["obs2_total"] = self.step_phase_times.get("obs2_total", 0) + (time.perf_counter() - t0)

            done = self.check_is_done()
            info = {}

        t0 = time.perf_counter()
        maxload = self.max_load_factor(self.grouping)
        if p:
            self.step_phase_times["final_mlf"] = self.step_phase_times.get("final_mlf", 0) + (time.perf_counter() - t0)

        return self.observation, self.reward, done, info, maxload
    
    def reset(self, mode: str = 'train') -> List[float]:
        """エピソードの初期化"""
        self.time = 0
        self.last_stop_reason = None
        self.phase_times: Dict[str, float] = {}
        # 毎エピソードで新しいグラフ・品種を生成
        self.grouping = self.get_random_grouping(mode)
        self.pair_list = self.get_pair_list()

        t0 = time.perf_counter()
        self.observation = self.get_observation()
        self.phase_times['initial_observation'] = time.perf_counter() - t0

        count = 0

        # 初期状態から全ての行動のエントリーが一つも存在しない場合
        while all(val == -100.0 for val in self.observation):
            combination = self.search_random_combination(self.allcommodity_ksps)
            self.grouping = combination[0]
            count += 1
            self.observation = self.get_observation()
            if count == self.count_limit:
                break

        return self.observation
    
    def get_random_grouping(self, mode: str = 'train') -> List[List[int]]:
        """状態の初期化 - 既存データを使用"""
        # 現在のdata_idxを保存（このデータを実際に使用する）
        self.current_used_data_idx = self.data_idx

        # データ読込み
        t0 = time.perf_counter()
        self.load_data_from_files(self.data_idx, mode)
        self.phase_times['data_loading'] = time.perf_counter() - t0

        # データインデックスの循環処理
        if mode == 'train':
            self.data_idx = (self.data_idx + 1) % self.max_train_data
        elif mode == 'test':
            max_test_data = self.config.get('num_test_data', 20)
            self.data_idx = (self.data_idx + 1) % max_test_data
        else:
            self.data_idx = (self.data_idx + 1) % self.max_train_data

        # K最短経路探索
        t0 = time.perf_counter()
        self.allcommodity_ksps = self.ksp_finder.search_k_shortest_paths(
            self.G, self.commodity_list, self.K
        )
        self.phase_times['k_shortest_paths'] = time.perf_counter() - t0

        # 初期解生成
        t0 = time.perf_counter()
        if self.initial_state == 1:
            combination = self.search_combination(self.allcommodity_ksps)
        elif self.initial_state == 2:
            combination = self.search_random_combination(self.allcommodity_ksps)
        else:
            combination = self.search_combination(self.allcommodity_ksps)
        self.phase_times['initial_solution'] = time.perf_counter() - t0

        self.grouping = combination[0]
        return self.grouping
    
    def load_data_from_files(self, data_idx: int, mode: str = 'train') -> None:
        """
        dataディレクトリから既存のデータを読み込み
        
        Args:
            data_idx: データインデックス
            mode: データモード ('train', 'test', 'val')
        """
        # グラフファイルの読み込み（GCNモードと同じ形式）
        graph_file = str(get_graph_file(mode, data_idx, self.config))
        self.G = nx.read_gml(graph_file, destringizer=int)

        # 品種ファイルの読み込み（GCNモードと同じ形式）
        commodity_file = str(get_commodity_file(mode, data_idx, self.config))
        
        # デバッグ出力: RLがどのファイルを読み込んでいるか
        # print(f"    RL loading: graph={graph_file}, commodity={commodity_file}")
        self.commodity_list = []
        available_nodes = set(self.G.nodes())
        
        with open(commodity_file, 'r') as f:
            reader = csv.reader(f)
            for row_idx, row in enumerate(reader):
                if len(row) >= 3:
                    source, target, demand = int(row[0]), int(row[1]), int(row[2])
                    
                    # ノードID不一致の検出と強制終了
                    if source not in available_nodes:
                        raise ValueError(f"FATAL ERROR: Source node {source} in commodity data (file: {commodity_file}, row: {row_idx}) does not exist in graph (available nodes: {sorted(available_nodes)})")
                    
                    if target not in available_nodes:
                        raise ValueError(f"FATAL ERROR: Target node {target} in commodity data (file: {commodity_file}, row: {row_idx}) does not exist in graph (available nodes: {sorted(available_nodes)})")
                    
                    if source == target:
                        raise ValueError(f"FATAL ERROR: Source and target are the same node {source} in commodity data (file: {commodity_file}, row: {row_idx})")
                    
                    self.commodity_list.append([source, target, demand])
        
        # 品種データが空の場合もエラー
        if len(self.commodity_list) == 0:
            raise ValueError(f"FATAL ERROR: No valid commodities found in file {commodity_file}")
        
        self.commodity = len(self.commodity_list)
        self.node = len(self.G.nodes())
        
        # グラフの属性取得
        self.capacity_list = nx.get_edge_attributes(self.G, 'capacity')
        self.edge_list = list(enumerate(self.G.edges()))
        self.edges_notindex = [self.edge_list[z][1] for z in range(len(self.edge_list))]
    
    
    def render(self, mode='human'):
        """画面への描画・可視化"""
        pass
    
    def close(self):
        """終了時の処理"""
        pass
    
    def seed(self, seed=None):
        """乱数の固定"""
        random.seed(seed)
        np.random.seed(seed)
        return [seed]