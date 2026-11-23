#!/usr/bin/env python3
"""
最適化版 RL 環境 - MinMaxLoadKSPsEnv の高速化実装

主な最適化:
  1. edge_index_map (dict) でエッジ検索を O(E) -> O(1) に
  2. capacity_array (NumPy) を事前計算
  3. _path_edge_cache でパスのエッジインデックスを遅延キャッシュ
  4. edge_usage (NumPy) をキャッシュし exchange 時に差分更新
  5. get_observation をコモディティ別バッチ処理（old_path 除去が K 回 -> 1 回）
  6. step() の get_observation 呼び出しを 2 回 -> 1 回に削減
"""

import numpy as np
import time
from typing import List, Tuple, Dict

from src.rl_ksp.environment.rl_environment import (
    INVALID_OBS_VALUE,
    MinMaxLoadKSPsEnv,
)


class MinMaxLoadKSPsEnvFast(MinMaxLoadKSPsEnv):
    """
    高速化版 RL 環境。インタフェースは MinMaxLoadKSPsEnv と完全に同一。
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self._path_edge_cache: Dict[tuple, List[int]] = {}
        self.edge_usage: np.ndarray = None
        self.edge_index_map: Dict[tuple, int] = {}
        self.capacity_array: np.ndarray = None

    # ------------------------------------------------------------------
    # データ読み込み時に高速検索用の構造を構築
    # ------------------------------------------------------------------

    def load_data_from_files(self, data_idx: int, mode: str = 'train') -> None:
        super().load_data_from_files(data_idx, mode)

        # エッジ辞書: (u,v) -> index（逆方向は登録しない）
        # DiGraph では (u,v) と (v,u) が別インデックスになるため、
        # 逆方向を同じインデックスに上書きすると誤った使用量が計上される。
        # _get_path_edge_indices 側で zero_one() と同じ forward->reverse fallback を行う。
        self.edge_index_map = {}
        for idx, (u, v) in enumerate(self.edges_notindex):
            self.edge_index_map[(u, v)] = idx

        # エッジ容量 NumPy 配列
        self.capacity_array = np.array(
            [self.capacity_list[self.edge_list[e][1]] for e in range(len(self.edge_list))],
            dtype=np.float64,
        )

        # グラフが変わったのでパスキャッシュをクリア
        self._path_edge_cache = {}

    # ------------------------------------------------------------------
    # ヘルパー
    # ------------------------------------------------------------------

    def _get_path_edge_indices(self, path: List[int]) -> List[int]:
        """パス -> エッジインデックスリスト（遅延キャッシュ）

        zero_one() と同じロジック: (u,v) を先に探し、なければ逆方向 (v,u) を探す。
        DiGraph では (u,v) と (v,u) が別インデックスのため、逆方向は fallback のみ。
        """
        key = tuple(path)
        if key not in self._path_edge_cache:
            indices = []
            for i in range(len(path) - 1):
                u, v = path[i], path[i + 1]
                idx = self.edge_index_map.get((u, v))
                if idx is None:
                    idx = self.edge_index_map.get((v, u))  # undirected fallback
                if idx is not None:
                    indices.append(idx)
            self._path_edge_cache[key] = indices
        return self._path_edge_cache[key]

    def _compute_edge_usage(self, grouping: List[List[int]]) -> np.ndarray:
        """grouping からエッジ使用量配列を計算"""
        usage = np.zeros(len(self.edges_notindex), dtype=np.float64)
        for c, path in enumerate(grouping):
            demand = float(self.commodity_list[c][2])
            for e_idx in self._get_path_edge_indices(path):
                usage[e_idx] += demand
        return usage

    # ------------------------------------------------------------------
    # get_observation: コモディティ別バッチ + in-place 差分評価
    # ------------------------------------------------------------------

    def get_observation(self, _profile_key_prefix: str = "") -> List[float]:
        load_per_edge = self.edge_usage / self.capacity_array
        self.old_maxloadfactor = float(load_per_edge.max())

        candidate_list = []
        grouping = self.grouping

        for c in range(self.commodity):
            old_path = grouping[c]
            demand = float(self.commodity_list[c][2])
            old_edge_indices = self._get_path_edge_indices(old_path)

            # 現在のパスの寄与を除去（in-place）
            for e_idx in old_edge_indices:
                self.edge_usage[e_idx] -= demand

            for path in self.allcommodity_ksps[c]:
                new_edge_indices = self._get_path_edge_indices(path)

                # 候補パスを仮適用
                for e_idx in new_edge_indices:
                    self.edge_usage[e_idx] += demand

                new_max = float((self.edge_usage / self.capacity_array).max())

                if self.reward_state == 1:
                    cost = -new_max
                    if cost >= -1:
                        candidate_list.append([c, path, cost])
                else:  # reward_state == 2
                    cost = -(new_max - self.old_maxloadfactor)
                    candidate_list.append([c, path, cost])

                # 候補パスを元に戻す
                for e_idx in new_edge_indices:
                    self.edge_usage[e_idx] -= demand

            # 現在のパスを元に戻す
            for e_idx in old_edge_indices:
                self.edge_usage[e_idx] += demand

        self.candidate_list = sorted(candidate_list, key=lambda x: -x[2])[: self.n_action]
        mask = [cand[2] for cand in self.candidate_list]
        while len(mask) < self.n_action:
            mask.append(-100.0)
        return mask

    # ------------------------------------------------------------------
    # exchange_path_action: grouping 更新と同時に edge_usage を差分更新
    # ------------------------------------------------------------------

    def exchange_path_action(self, grouping: List[List[int]], action: int) -> List[List[int]]:
        new_grouping = list(grouping)
        if action >= len(self.candidate_list):
            return new_grouping
        c, path, _ = self.candidate_list[action]
        old_path = new_grouping[c]
        new_grouping[c] = path

        demand = float(self.commodity_list[c][2])
        for e_idx in self._get_path_edge_indices(old_path):
            self.edge_usage[e_idx] -= demand
        for e_idx in self._get_path_edge_indices(path):
            self.edge_usage[e_idx] += demand

        return new_grouping

    # ------------------------------------------------------------------
    # step: get_observation を 2 回 -> 1 回に削減
    # ------------------------------------------------------------------

    def step(self, action: int) -> Tuple[List[float], float, bool, dict, float]:
        self.time += 1

        # self.observation / self.candidate_list / self.old_maxloadfactor は
        # 前ステップ（または reset）末尾でキャッシュ済み
        observation = self.observation
        oldmaxload = self.old_maxloadfactor

        if all(val == INVALID_OBS_VALUE for val in observation):
            done = True
            self.last_stop_reason = 'no_candidate'
            if self.reward_state == 1:
                self.reward = -oldmaxload
            else:
                self.reward = 0.0
            maxload = oldmaxload
        else:
            self.grouping = self.exchange_path_action(self.grouping, action)

            # edge_usage は exchange_path_action 内で更新済み
            new_max = float((self.edge_usage / self.capacity_array).max())
            if self.reward_state == 1:
                self.reward = -new_max
            else:
                self.reward = -(new_max - oldmaxload)

            self.observation = self.get_observation()
            maxload = self.old_maxloadfactor  # get_observation 内で更新済み
            done = self.check_is_done()

        return self.observation, self.reward, done, {}, maxload

    # ------------------------------------------------------------------
    # reset: edge_usage を初期化してからキャッシュ済み observation を構築
    # ------------------------------------------------------------------

    def reset(self, mode: str = 'train') -> List[float]:
        self.time = 0
        self.last_stop_reason = None
        self.phase_times: Dict[str, float] = {}

        self.grouping = self.get_random_grouping(mode)
        self.pair_list = self.get_pair_list()

        # load_data_from_files で edge_index_map / capacity_array が構築済み
        self.edge_usage = self._compute_edge_usage(self.grouping)

        t0 = time.perf_counter()
        self.observation = self.get_observation()
        self.phase_times['initial_observation'] = time.perf_counter() - t0

        count = 0
        while all(val == -100.0 for val in self.observation):
            combination = self.search_random_combination(self.allcommodity_ksps)
            self.grouping = combination[0]
            self.edge_usage = self._compute_edge_usage(self.grouping)
            count += 1
            self.observation = self.get_observation()
            if count == self.count_limit:
                break

        return self.observation
