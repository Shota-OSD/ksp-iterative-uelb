#!/usr/bin/env python3
# Portions derived from RL-KSPs by Himeno Takahashi (2023-2025). Used with permission.
# (TODO: permission pending; see README "Provenance")
# Training/evaluation flow follows RL-KSPs deepRLmain.py (reimplemented in PyTorch).
"""
Reinforcement Learning Trainer for Graph Convolutional Network UELB
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Tuple, Optional, Dict, Any
import csv
import os
import time
import datetime
import hashlib
import json
from pathlib import Path

from src.rl_ksp.environment.rl_environment import MinMaxLoadKSPsEnv
from src.rl_ksp.models.dqn_model import DQNModel
from src.common.data_management.dataset_reader import DatasetReader
from src.rl_ksp.train.metrics import RLKSPMetricsLogger
from src.common.solvers.exact_ilp import SolveExactSolution
from src.common.config.paths import (
    get_model_root,
    get_graph_file,
    get_commodity_file,
    get_exact_solution_file,
    get_ksp_ilp_solution_file,
)


# DQNModel is now imported from src.rl_ksp.models.dqn_model


class RLTrainer:
    """
    強化学習トレーナークラス
    """
    
    def __init__(self, config: Dict[str, Any], env_class=None):
        """
        トレーナーの初期化

        Args:
            config: 設定辞書
            env_class: 使用する環境クラス（None の場合は MinMaxLoadKSPsEnv）
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # モデル保存設定
        models_dir_cfg = config.get('models_dir')
        if models_dir_cfg:
            self.models_dir = Path(models_dir_cfg).expanduser()
        else:
            self.models_dir = get_model_root(config)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        # データセットリーダーの初期化
        num_train_data = config.get('num_train_data', 100)
        batch_size = 1  # RL用には1つずつ処理
        self.train_dataset = DatasetReader(num_train_data, batch_size, 'train', config)
        self.test_dataset = DatasetReader(config.get('num_test_data', 20), batch_size, 'test', config)

        # 環境の初期化（既存データを使用）
        _env_class = env_class if env_class is not None else MinMaxLoadKSPsEnv
        self.env = _env_class(config)
        
        # ニューラルネットワークの初期化
        input_dim = self.env.observation_space.shape[0]
        output_dim = self.env.action_space.n
        hidden_dims = config.get('hidden_dims', [32, 32, 32])
        
        # モデルとオプティマイザーの初期化（保存済みモデルの読み込みを考慮）
        self.model, self.optimizer = self._instantiate_model(input_dim, output_dim, hidden_dims)
        
        # 学習パラメータ
        self.epsilon = config.get('epsilon', 0.8)
        self.epsilon_decay = config.get('epsilon_decay', 0.995)
        self.gamma = config.get('gamma', 0.85)
        self.episodes = config.get('episodes', 1000)
        
        # 結果保存とメトリクス
        self.results_dir = Path('./results')
        self.results_dir.mkdir(exist_ok=True)
        self.metrics_logger = RLKSPMetricsLogger(save_dir="logs")
        
        # 厳密解計算用の設定
        self.solver_type = config.get('solver_type', 'pulp')
        self.config = config
    
    def _instantiate_model(self, input_dim: int, output_dim: int, hidden_dims: List[int]) -> Tuple[nn.Module, optim.Optimizer]:
        """
        モデルとオプティマイザーを初期化（保存済みモデルの読み込みを考慮）
        
        Args:
            input_dim: 入力次元
            output_dim: 出力次元
            hidden_dims: 隠れ層の次元リスト
            
        Returns:
            (model, optimizer): モデルとオプティマイザーのタプル
        """
        # 既存の保存済みモデルをチェック
        if self.config.get('load_saved_model', False):
            loaded_model, loaded_optimizer = self._try_load_saved_model(input_dim, output_dim, hidden_dims)
            if loaded_model is not None:
                return loaded_model, loaded_optimizer
        
        # 新しいモデルを作成
        model = DQNModel(input_dim, output_dim, hidden_dims).to(self.device)
        
        # オプティマイザーの設定
        learning_rate = self.config.get('learning_rate', 0.0001)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        
        print(f"Created new RL model with {sum(p.numel() for p in model.parameters())} parameters")
        print(f"Model architecture: {input_dim} -> {hidden_dims} -> {output_dim}")
        print(f"Device: {self.device}")
        
        return model, optimizer
    
    def _get_config_hash(self) -> str:
        """設定のハッシュを生成してモデル識別に使用"""
        # すべての設定を含むハッシュ計算
        config_for_hash = {}
        
        # 設定オブジェクトから辞書に変換（Settingsはdictを継承）
        config_dict = dict(self.config)
        
        # ハッシュ計算に使用する設定を選択
        # モデル構造に影響する設定とデータ関連の設定を含める
        hash_keys = [
            # モデル構造関連
            'hidden_dims', 'learning_rate', 'gamma', 'epsilon', 'epsilon_decay',
            'n_action', 'obs_low', 'obs_high', 'K', 'max_step',
            # 打ち切り条件（未指定なら辞書に無いので既存ハッシュは変わらない）
            'step_stop_mode', 'improve_eps',

            # データ関連
            'num_commodities', 'capacity_lower', 'capacity_higher',
            'demand_lower', 'demand_higher', 'num_nodes', 'sample_size',
            
            # 学習関連
            'batch_size', 'max_epochs', 'episodes', 'test_episodes',
            
            # その他の重要な設定
            'solver_type', 'graph_model', 'expt_name'
        ]
        
        for key in hash_keys:
            if key in config_dict:
                value = config_dict[key]
                # 数値、文字列、ブール値、リストのみを含める
                if isinstance(value, (int, float, str, bool, list)) or value is None:
                    config_for_hash[key] = value
        
        config_str = json.dumps(config_for_hash, sort_keys=True)
        return hashlib.md5(config_str.encode()).hexdigest()[:8]
    
    def _get_model_filename(self, episode: Optional[int] = None) -> str:
        """モデルファイル名を生成"""
        config_hash = self._get_config_hash()
        if episode is not None:
            return f"rl_model_{config_hash}_episode_{episode}.pt"
        else:
            return f"rl_model_{config_hash}_latest.pt"
    
    def _try_load_saved_model(self, input_dim: int, output_dim: int, hidden_dims: List[int]) -> Tuple[Optional[nn.Module], Optional[optim.Optimizer]]:
        """保存済みモデルの読み込みを試行"""
        if not self.models_dir.exists():
            return None, None
        
        # 特定のエピソードが指定されている場合はそれを優先
        load_episode = self.config.get('load_model_episode', None)
        if load_episode is not None:
            model_filename = self._get_model_filename(episode=load_episode)
        else:
            model_filename = self._get_model_filename()
        
        model_path = self.models_dir / model_filename
        
        if not model_path.exists():
            print(f"No saved RL model found at {model_path}")
            self._show_available_models()
            return None, None
        
        try:
            print(f"Loading saved RL model from {model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # モデル構造の検証
            expected_config = checkpoint.get('config_hash')
            current_config = self._get_config_hash()
            if expected_config != current_config:
                print(f"Config mismatch: expected {expected_config}, got {current_config}")
                return None, None
            
            # モデルとオプティマイザーの復元
            model = DQNModel(input_dim, output_dim, hidden_dims).to(self.device)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            learning_rate = self.config.get('learning_rate', 0.0001)
            optimizer = optim.Adam(model.parameters(), lr=learning_rate)
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # 追加パラメータの復元
            if 'epsilon' in checkpoint:
                self.epsilon = checkpoint['epsilon']
            
            print(f"Successfully loaded RL model from episode {checkpoint.get('episode', 'unknown')}")
            print(f"Previous training loss: {checkpoint.get('loss', 'unknown')}")
            print(f"Previous epsilon: {checkpoint.get('epsilon', 'unknown')}")
            
            return model, optimizer
            
        except Exception as e:
            print(f"Failed to load RL model: {e}")
            return None, None
    
    def _show_available_models(self):
        """利用可能なモデルファイルを表示"""
        if not self.models_dir.exists():
            print("No saved models directory found.")
            return
        
        config_hash = self._get_config_hash()
        matching_models = []
        
        for model_file in self.models_dir.glob("rl_model_*.pt"):
            if f"rl_model_{config_hash}_" in model_file.name:
                matching_models.append(model_file.name)
        
        if matching_models:
            print("Available RL models for current configuration:")
            for model in sorted(matching_models):
                model_path = self.models_dir / model
                try:
                    checkpoint = torch.load(model_path, map_location='cpu')
                    episode = checkpoint.get('episode', 'unknown')
                    loss = checkpoint.get('loss', 'unknown')
                    epsilon = checkpoint.get('epsilon', 'unknown')
                    if isinstance(loss, (int, float)):
                        print(f"  - {model} (episode: {episode}, loss: {loss:.4f}, epsilon: {epsilon})")
                    else:
                        print(f"  - {model} (episode: {episode}, loss: {loss}, epsilon: {epsilon})")
                except:
                    print(f"  - {model} (info unavailable)")
        else:
            print(f"No RL models found for current configuration (hash: {config_hash})")
            # 他の設定のモデルがある場合は表示
            all_models = list(self.models_dir.glob("rl_model_*.pt"))
            if all_models:
                print("Available RL models for other configurations:")
                for model in sorted(all_models)[:5]:
                    print(f"  - {model.name}")
                if len(all_models) > 5:
                    print(f"  ... and {len(all_models) - 5} more")
        
    def choose_action(self, state: np.ndarray) -> int:
        """
        行動選択（action_mode設定で切り替え可能）

        action_mode:
            "dqn" (default): DQNによるQ値ベースの行動選択
            "greedy_index0": 常にindex 0を選択（候補リストは降順ソート済みなので最大改善量）

        Args:
            state: 現在の状態

        Returns:
            選択された行動
        """
        action_mode = self.config.get('action_mode', 'dqn')

        if action_mode == 'greedy_index0':
            # 降順ソート済みなのでindex 0が最大改善量
            # ただし-100.0（無効候補）の場合はスキップ
            for i, val in enumerate(state):
                if val != -100.0:
                    return i
            return 0

        # DQNによる行動選択
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.model(state_tensor)

            # 観測変数が-100.0の場合は、その行動を選択しない
            filtered_q_values = torch.where(
                torch.FloatTensor(state).to(self.device) == -100.0,
                torch.FloatTensor([-float('inf')]).to(self.device),
                q_values.squeeze(0)
            )

            action = torch.argmax(filtered_q_values).item()
            return action
    
    def train_episode(self, episode: int) -> Tuple[float, float]:
        """
        1エピソードの学習
        
        Args:
            episode: エピソード番号
            
        Returns:
            (total_reward, loss)
        """
        total_reward = 0.0
        total_loss = 0.0
        step_count = 0
        
        state = self.env.reset()
        state = np.reshape(state, [1, self.env.observation_space.shape[0]])
        done = False
        
        while not done:
            # ε-greedy行動選択
            if np.random.rand() <= self.epsilon:
                # 探索: ランダム行動
                action = np.random.randint(self.env.action_space.n)
            else:
                # 活用: モデルによる予測
                action = self.choose_action(state[0])
            
            # 行動実行
            next_state, reward, done, _, max_load = self.env.step(action)
            next_state = np.reshape(next_state, [1, self.env.observation_space.shape[0]])
            total_reward += reward
            
            # Q学習の更新
            state_tensor = torch.FloatTensor(state).to(self.device)
            next_state_tensor = torch.FloatTensor(next_state).to(self.device)
            
            target = reward
            if not done:
                with torch.no_grad():
                    next_q_values = self.model(next_state_tensor)
                    target = reward + self.gamma * torch.max(next_q_values).item()
            
            # 現在の状態でのQ値予測
            current_q_values = self.model(state_tensor)
            target_q_values = current_q_values.clone()
            target_q_values[0][action] = target
            
            # 損失計算と逆伝播
            loss = nn.MSELoss()(current_q_values, target_q_values)
            
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            step_count += 1
            
            # 状態の更新
            state = next_state
            
            # εの更新
            self.epsilon = max(0.01, self.epsilon * self.epsilon_decay)
        
        avg_loss = total_loss / step_count if step_count > 0 else 0.0
        return total_reward, avg_loss
    
    def train(self) -> None:
        """
        学習メインループ
        """
        print(f"Starting RL training for {self.episodes} episodes")
        
        # 学習履歴保存用
        training_history = []
        
        for episode in range(self.episodes):
            start_time = time.time()
            total_reward, loss = self.train_episode(episode)
            episode_time = time.time() - start_time
            
            # メトリクス記録（損失値、報酬改善率、時間）
            reward_improvement = abs(total_reward)  # 負の報酬なので絶対値が改善率
            self.metrics_logger.log_train_metrics(loss, reward_improvement, episode_time)
            
            # 履歴の保存
            training_history.append({
                'episode': episode + 1,
                'total_reward': total_reward,
                'loss': loss,
                'epsilon': self.epsilon,
                'time': episode_time
            })
            
            # 進捗表示（10エピソード刻み）
            if (episode + 1) % 10 == 0 or episode == 0:
                print(f"Episode {episode + 1}/{self.episodes}, "
                      f"Total Reward: {total_reward:.4f}, "
                      f"Loss: {loss:.4f}, "
                      f"Epsilon: {self.epsilon:.4f}, "
                      f"Time: {episode_time:.2f}s")
            
            # 定期的なモデル保存
            save_every = self.config.get('save_every_n_episodes', 0)
            if save_every > 0 and (episode + 1) % save_every == 0:
                self.save_model(episode + 1, loss, save_latest=False)
                print(f"Checkpoint saved at episode {episode + 1}")
        
        # 学習履歴の保存
        self._save_training_history(training_history)
        
        # モデルの保存
        final_loss = training_history[-1]['loss'] if training_history else 0.0
        self.save_model(self.episodes, final_loss, save_latest=True)
        
        print("Training completed!")
    
    @staticmethod
    def _load_solution_csv(path) -> Dict[int, Tuple[float, Optional[float], Optional[float]]]:
        """ソルバー結果 CSV（[MLU, solve_time, mip_gap] 形式）を行番号 → タプルで読み込む。

        exact_solution.csv / ksp_ilp_K{K}_solution.csv が対象。
        計算失敗行（空値）はスキップする。
        """
        result: Dict[int, Tuple[float, Optional[float], Optional[float]]] = {}
        if not path.exists():
            return result

        def _to_float(parts: List[str], col: int) -> Optional[float]:
            if len(parts) <= col:
                return None
            try:
                return float(parts[col])
            except ValueError:
                return None

        with open(str(path), 'r') as f:
            for idx, row in enumerate(csv.reader(f)):
                if not row:
                    continue
                mlu = _to_float(row, 0)
                if mlu is None:
                    continue
                result[idx] = (mlu, _to_float(row, 1), _to_float(row, 2))
        return result

    def test(self, test_episodes: int = 100) -> None:
        """
        テストの実行

        Args:
            test_episodes: テストエピソード数
        """
        print(f"Starting RL testing for {test_episodes} episodes")

        # step内フェーズ計測を有効化
        self.env.enable_step_profiling = True
        self.env.reset_step_phase_times()

        # 1 episode = 1 インスタンスの保証（per-instance 記録の前提）
        num_test_data = self.config.get('num_test_data', 20)
        if test_episodes != num_test_data:
            print(f"\n⚠️  WARNING: test_episodes ({test_episodes}) != num_test_data ({num_test_data}).")
            if test_episodes > num_test_data:
                print(f"    data_idx が {num_test_data} 件で循環するため、同じインスタンスが複数回評価されます。")
            else:
                print(f"    後半 {num_test_data - test_episodes} 件のインスタンスが評価されません。")
            print(f"    per-instance CSV を手法間で突き合わせる場合は両者を一致させてください。\n")

        # 厳密解の存在確認
        exact_file = get_exact_solution_file('test', self.config)
        # [MLU, solve_time, mip_gap] を per-instance でキャッシュ
        # DatasetReader は列0しか保持しないため CSV を直接読む
        exact_cache = self._load_solution_csv(exact_file)
        has_exact = bool(exact_cache)
        if not has_exact:
            print("[Info] exact_solution.csv が存在しません。厳密解ベースのメトリクスは N/A になります。")

        # KSP-ILP ベースラインをキャッシュ（config に K が設定されていれば）
        ksp_ilp_cache: Dict[int, Tuple[float, Optional[float], Optional[float]]] = {}
        K = self.config.get('K', None)
        if K is not None:
            ksp_ilp_file = get_ksp_ilp_solution_file('test', self.config, K)
            if ksp_ilp_file.exists():
                ksp_ilp_cache = self._load_solution_csv(ksp_ilp_file)
            else:
                print(f"[Warning] KSP-ILP solution file not found: {ksp_ilp_file}")

        test_results = []
        episode_approx_rates: List[float] = []        # KSP-ILP ベース (ksp_ilp / rl) × 100 — 主要メトリクス
        episode_exact_approx_rates: List[float] = []  # 厳密解ベース (exact / rl) × 100 — exact がある場合のみ
        episode_gt_loads: List[float] = []
        episode_ksp_ilp_loads: List[float] = []
        episode_ksp_ilp_approx_rates: List[float] = []  # 同一サンプルの gt/ksp_ilp 比（exact がある場合のみ）
        total_test_time = 0.0
        # フェーズ別累積時間
        phase_totals = {
            'data_loading': 0.0,
            'k_shortest_paths': 0.0,
            'initial_solution': 0.0,
            'initial_observation': 0.0,
            'dqn_inference': 0.0,
            'env_step': 0.0,
        }

        for episode in range(test_episodes):
            episode_phase_times = {key: 0.0 for key in phase_totals}
            start_time = time.time()
            state = self.env.reset('test')  # テストモードを指定
            # reset 内のフェーズ時間を集計
            for key in ('data_loading', 'k_shortest_paths', 'initial_solution', 'initial_observation'):
                episode_phase_times[key] = self.env.phase_times.get(key, 0.0)
                phase_totals[key] += episode_phase_times[key]

            # Shortest Path ベースラインの MLU（初期解の MLU。step で上書きされる前に退避する）
            # initial_state == 1（最短経路で初期解を構成）のとき SP ベースラインと一致する
            sp_mlu = getattr(self.env, 'old_maxloadfactor', None)
            if sp_mlu is None:
                sp_mlu = self.env.max_load_factor(self.env.grouping)
            sp_mlu = float(sp_mlu)

            state = np.reshape(state, [1, self.env.observation_space.shape[0]])
            done = False
            total_reward = 0.0
            steps = 0

            while not done:
                t_inf = time.perf_counter()
                action = self.choose_action(state[0])
                episode_phase_times['dqn_inference'] += time.perf_counter() - t_inf

                t_step = time.perf_counter()
                next_state, reward, done, _, max_load = self.env.step(action)
                episode_phase_times['env_step'] += time.perf_counter() - t_step

                next_state = np.reshape(next_state, [1, self.env.observation_space.shape[0]])

                total_reward += reward
                steps += 1
                state = next_state

            phase_totals['dqn_inference'] += episode_phase_times['dqn_inference']
            phase_totals['env_step'] += episode_phase_times['env_step']

            episode_time = time.time() - start_time
            total_test_time += episode_time

            # 実際にRLが使用したデータのインデックスを取得
            current_data_idx = getattr(self.env, 'current_used_data_idx', self.env.data_idx - 1)

            # KSP-ILP ベースの近似率（主要メトリクス）
            ksp_ilp_time = None
            ksp_ilp_gap = None
            if current_data_idx in ksp_ilp_cache:
                ksp_ilp_lf, ksp_ilp_time, ksp_ilp_gap = ksp_ilp_cache[current_data_idx]
                episode_ksp_ilp_loads.append(ksp_ilp_lf)
                if ksp_ilp_lf > 0 and max_load > 0:
                    ksp_ilp_approx = ksp_ilp_lf / max_load * 100
                    episode_approx_rates.append(ksp_ilp_approx)
                else:
                    ksp_ilp_approx = None
            else:
                ksp_ilp_lf = None
                ksp_ilp_approx = None

            # 厳密解ベースの近似率（exact_solution.csv がある場合のみ）
            exact_time = None
            exact_gap = None
            gt_load_factor = None
            if has_exact and current_data_idx in exact_cache:
                gt_load_factor, exact_time, exact_gap = exact_cache[current_data_idx]
            if gt_load_factor is not None and gt_load_factor > 0 and max_load > 0:
                exact_approx = gt_load_factor / max_load * 100
                episode_exact_approx_rates.append(exact_approx)
                episode_gt_loads.append(gt_load_factor)
                # KSP-ILP vs 厳密解
                if ksp_ilp_lf is not None and ksp_ilp_lf > 0:
                    episode_ksp_ilp_approx_rates.append(gt_load_factor / ksp_ilp_lf * 100)
            else:
                exact_approx = None

            # デバッグ情報
            ksp_str = f"{ksp_ilp_approx:.2f}%" if ksp_ilp_approx is not None else "N/A"
            exact_str = f"{exact_approx:.2f}%" if exact_approx is not None else "N/A"
            print(f"  Debug: data_idx={current_data_idx}, rl_load={max_load:.6f},"
                  f" ksp_ilp_approx={ksp_str}, exact_approx={exact_str}")

            # KSP-ILP ベース近似率が 100% を超えた場合（RL が KSP-ILP より良い）はワーニングのみ
            if ksp_ilp_approx is not None and ksp_ilp_approx > 100.01:
                print(f"\n⚠️  WARNING: RL outperformed KSP-ILP ({ksp_ilp_approx:.2f}%)"
                      f" at episode {episode + 1}, data_idx={current_data_idx}. Continuing...")

            test_results.append({
                'episode': episode + 1,
                'data_idx': current_data_idx,
                'total_reward': total_reward,
                'max_load': max_load,
                'steps': steps,
                'time': episode_time,
                'sp_mlu': sp_mlu,
                'ksp_ilp_mlu': ksp_ilp_lf,
                'ksp_ilp_time': ksp_ilp_time,
                'ksp_ilp_gap': ksp_ilp_gap,
                'exact_mlu': gt_load_factor,
                'exact_time': exact_time,
                'exact_gap': exact_gap,
                'approx_rate': ksp_ilp_approx,
                'exact_approx_rate': exact_approx,
                't_data_loading': episode_phase_times['data_loading'],
                't_k_shortest_paths': episode_phase_times['k_shortest_paths'],
                't_initial_solution': episode_phase_times['initial_solution'],
                't_initial_observation': episode_phase_times['initial_observation'],
                't_dqn_inference': episode_phase_times['dqn_inference'],
                't_env_step': episode_phase_times['env_step'],
            })
            
            # テスト進捗表示（10エピソード刻み）
            if (episode + 1) % 10 == 0 or episode == 0:
                print(f"Test Episode {episode + 1}/{test_episodes}, "
                      f"Total Reward: {total_reward:.4f}, "
                      f"Max Load: {max_load:.4f}, "
                      f"Steps: {steps}, "
                      f"Time: {episode_time:.2f}s")
        
        # テスト結果の保存
        self._save_test_results(test_results)

        # KSP-ILP ベースの近似率（主要メトリクス）。KSP-ILP がない場合は厳密解ベースへフォールバック
        mean_exact_approx_rate = float(np.mean(episode_exact_approx_rates)) if episode_exact_approx_rates else None
        if episode_approx_rates:
            mean_approx_rate = float(np.mean(episode_approx_rates))
        elif mean_exact_approx_rate is not None:
            print("[Info] KSP-ILP baseline unavailable. Falling back to exact-based approx rate for primary metric.")
            mean_approx_rate = mean_exact_approx_rate
        else:
            mean_approx_rate = 0.0

        # ベースライン比較メトリクスの計算
        avg_exact_load = float(np.mean(episode_gt_loads)) if episode_gt_loads else None
        avg_ksp_ilp_load = float(np.mean(episode_ksp_ilp_loads)) if episode_ksp_ilp_loads else None
        # ksp_ilp_approx_rate はエピソード毎の gt/ksp_ilp 比（exact がある場合のみ）
        ksp_ilp_approx_rate = float(np.mean(episode_ksp_ilp_approx_rates)) if episode_ksp_ilp_approx_rates else None

        # 統計の表示（GCNと同じスタイル）
        avg_reward = np.mean([r['total_reward'] for r in test_results])
        avg_max_load = float(np.mean([r['max_load'] for r in test_results]))

        self.metrics_logger.log_test_metrics(
            mean_approx_rate, total_test_time,
            avg_rl_load=avg_max_load,
            avg_exact_load=avg_exact_load,
            avg_ksp_ilp_load=avg_ksp_ilp_load,
            ksp_ilp_approx_rate=ksp_ilp_approx_rate,
            exact_approx_rate=mean_exact_approx_rate,
        )
        avg_steps = np.mean([r['steps'] for r in test_results])
        avg_time = total_test_time / test_episodes

        print(f"\n" + "="*50)
        print(f"RL TEST RESULTS SUMMARY")
        print(f"="*50)
        print(f"Average Total Reward: {avg_reward:.6f}")
        print(f"Average RL Load Factor: {avg_max_load:.6f}")
        print(f"Average Approx Rate (KSP-ILP base): {mean_approx_rate:.2f}%")
        print(f"Average Approx Rate (Exact base):    "
              f"{mean_exact_approx_rate:.2f}%" if mean_exact_approx_rate is not None else
              f"Average Approx Rate (Exact base):    N/A")
        if avg_ksp_ilp_load is not None:
            print(f"Avg KSP-ILP Load Factor: {avg_ksp_ilp_load:.6f}")
        if avg_exact_load is not None:
            print(f"Avg Exact Solution Load Factor: {avg_exact_load:.6f}")
        else:
            print(f"Avg Exact Solution Load Factor: N/A")
        if ksp_ilp_approx_rate is not None:
            print(f"KSP-ILP Approx Rate (Exact/KSP-ILP): {ksp_ilp_approx_rate:.2f}%")
        else:
            print(f"KSP-ILP Approx Rate (Exact/KSP-ILP): N/A")
        print(f"Average Steps per Episode: {avg_steps:.2f}")
        print(f"Average Time per Episode: {avg_time:.4f}s")
        print(f"Total Test Time: {total_test_time:.2f}s")
        print(f"="*50)

        # フェーズ別時間の表示
        print(f"\n" + "="*50)
        print(f"PHASE TIMING BREAKDOWN ({test_episodes} episodes)")
        print(f"="*50)
        for phase, total_sec in phase_totals.items():
            avg_ms = total_sec / test_episodes * 1000
            pct = total_sec / total_test_time * 100 if total_test_time > 0 else 0.0
            print(f"  {phase:<25s}: {total_sec:8.3f}s total, {avg_ms:8.2f}ms/ep, {pct:5.1f}%")
        accounted = sum(phase_totals.values())
        other = total_test_time - accounted
        print(f"  {'other':<25s}: {other:8.3f}s total")
        print(f"  {'TOTAL':<25s}: {total_test_time:8.3f}s")
        print(f"="*50)

        # step内フェーズ詳細（env_stepのボトルネック内訳）
        env_step_total = phase_totals['env_step']
        spt = self.env.step_phase_times
        if spt:
            print(f"\n" + "="*50)
            print(f"ENV_STEP INTERNAL BREAKDOWN ({test_episodes} episodes)")
            print(f"  (env_step total: {env_step_total:.3f}s)")
            print(f"="*50)
            # キーの定義順で表示
            step_keys = [
                ("obs1_total",          "get_observation #1 (total)"),
                ("obs1_initial_mlf",    "  └ initial max_load_factor"),
                ("obs1_pair_loop",      "  └ pair_list loop"),
                ("obs1_sort",           "  └ sort"),
                ("oldmaxload",          "oldmaxload (reward前計算)"),
                ("exchange",            "exchange_path_action"),
                ("reward",              "reward calculation"),
                ("obs2_total",          "get_observation #2 (total)"),
                ("obs2_initial_mlf",    "  └ initial max_load_factor"),
                ("obs2_pair_loop",      "  └ pair_list loop"),
                ("obs2_sort",           "  └ sort"),
                ("final_mlf",           "final max_load_factor"),
            ]
            for key, label in step_keys:
                val = spt.get(key, 0.0)
                avg_ms = val / test_episodes * 1000
                pct = val / env_step_total * 100 if env_step_total > 0 else 0.0
                print(f"  {label:<40s}: {val:8.3f}s, {avg_ms:7.2f}ms/ep, {pct:5.1f}%")
            print(f"="*50)
    
    def _save_training_history(self, history: List[Dict]) -> None:
        """学習履歴の保存"""
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = self.results_dir / f'rl_training_history_{timestamp}.csv'
        
        with open(filename, 'w', newline='') as f:
            if history:
                writer = csv.DictWriter(f, fieldnames=history[0].keys())
                writer.writeheader()
                writer.writerows(history)
    
    def _save_test_results(self, results: List[Dict]) -> None:
        """テスト結果の保存"""
        timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = self.results_dir / f'rl_test_results_{timestamp}.csv'
        
        with open(filename, 'w', newline='') as f:
            if results:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
    
    def save_model(self, episode: int, loss: float, save_latest: bool = True) -> None:
        """
        モデルを保存（GCN同様の機能を持つ拡張版）
        
        Args:
            episode: 現在のエピソード
            loss: 現在の損失
            save_latest: 最新モデルとして保存するかどうか
        """
        checkpoint = {
            'episode': episode,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'loss': loss,
            'epsilon': self.epsilon,
            'config_hash': self._get_config_hash(),
            'config': {
                'hidden_dims': self.config.get('hidden_dims', [32, 32, 32]),
                'learning_rate': self.config.get('learning_rate', 0.0001),
                'gamma': self.config.get('gamma', 0.85),
                'epsilon_initial': self.config.get('epsilon', 0.8),
                'epsilon_decay': self.config.get('epsilon_decay', 0.995),
                'n_action': self.config.get('n_action', 20),
                'obs_low': self.config.get('obs_low', -20),
                'obs_high': self.config.get('obs_high', 20),
            }
        }
        
        # エピソード別保存
        if self.config.get('save_every_episode', False):
            episode_filename = self._get_model_filename(episode)
            episode_path = self.models_dir / episode_filename
            torch.save(checkpoint, episode_path)
            print(f"RL model saved to {episode_path}")
        
        # 最新モデル保存
        if save_latest:
            latest_filename = self._get_model_filename()
            latest_path = self.models_dir / latest_filename
            torch.save(checkpoint, latest_path)
            print(f"Latest RL model saved to {latest_path}")
        
        # 古いモデルファイルのクリーンアップ
        if self.config.get('cleanup_old_models', False):
            self.cleanup_old_models()
    
    def _save_model(self) -> None:
        """モデルの保存（後方互換性のため）"""
        # 学習終了時の保存として呼び出される
        self.save_model(self.episodes, 0.0, save_latest=True)
    
    def cleanup_old_models(self, keep_last_n: int = 5):
        """古いモデルファイルを削除"""
        if not self.models_dir.exists():
            return
        
        config_hash = self._get_config_hash()
        pattern = f"rl_model_{config_hash}_episode_"
        
        # エピソード別ファイルを取得してソート
        epoch_files = []
        for model_file in self.models_dir.glob("rl_model_*.pt"):
            filename = model_file.name
            if filename.startswith(pattern):
                try:
                    episode_str = filename[len(pattern):-3]  # .ptを除く
                    episode_num = int(episode_str)
                    epoch_files.append((episode_num, filename))
                except ValueError:
                    continue
        
        # エピソード番号でソート
        epoch_files.sort(key=lambda x: x[0])
        
        # 古いファイルを削除
        if len(epoch_files) > keep_last_n:
            for episode_num, filename in epoch_files[:-keep_last_n]:
                filepath = self.models_dir / filename
                if filepath.exists():
                    filepath.unlink()
                    print(f"Removed old RL model: {filename}")
    
    def load_model(self, model_path: str) -> None:
        """
        保存されたモデルの読み込み（後方互換性のため）
        
        Args:
            model_path: モデルファイルのパス
        """
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # 追加パラメータの復元
        if 'epsilon' in checkpoint:
            self.epsilon = checkpoint['epsilon']
        
        print(f"RL model loaded from {model_path}")
    
    def list_available_models(self):
        """利用可能なモデルを一覧表示（外部から呼び出し可能）"""
        self._show_available_models()
    
    def _get_actual_load_factor(self, data_idx: int) -> float:
        """
        GCNと同じ方法で実際のデータから負荷率を取得
        
        Args:
            data_idx: データインデックス
            
        Returns:
            実際の負荷率（gt_load_factor）
        """
        # データセットリーダーを使用してバッチを取得（GCNと同じ方法）
        batch_size = 1
        dataset = DatasetReader(self.config.get('num_test_data', 20), batch_size, 'test', self.config, shuffle=False)
        
        # 指定されたdata_idxのデータを取得
        for i, batch in enumerate(dataset):
            if i == data_idx:
                # GCNと同じ方法: np.mean(batch.load_factor)
                gt_load_factor = np.mean(batch.load_factor)
                # print(f"    Actual data: data_idx={data_idx}, gt_load_factor={gt_load_factor:.6f}")
                return gt_load_factor
        
        # データが見つからない場合はエラー
        raise ValueError(f"Could not find actual load factor for data_idx={data_idx}. Expected data range: 0 to {self.config.get('num_test_data', 20)-1}")
    
    def _read_approximation_from_file(self, rl_max_load: float, data_idx: int) -> float:
        """
        既存の厳密解ファイルから近似率を計算（GCNと同じ方法）
        CSVファイル形式: 各行は `load_factor,time` (行番号=data_idx+1)
        GCNの計算方法: gt_load_factor / predicted_load_factor * 100
        """
        try:
            exact_solution_file = str(get_exact_solution_file('test', self.config))
            
            with open(exact_solution_file, 'r') as f:
                lines = f.readlines()
                
                # data_idxは0-indexed、CSVも0-indexedとして扱う
                if 0 <= data_idx < len(lines):
                    line = lines[data_idx].strip()
                    
                    # 形式: "0.26725906,0.10788202285766602" 
                    parts = line.split(',')
                    if len(parts) >= 1:
                        gt_load_factor = float(parts[0])
                        
                        # デバッグ情報
                        print(f"    CSV found: data_idx={data_idx}, gt_load={gt_load_factor:.6f}, rl_load={rl_max_load:.6f}")
                        
                        # GCNと同じ計算方法: 厳密解 / 予測値 * 100
                        if rl_max_load > 0:
                            approximation_rate = gt_load_factor / rl_max_load * 100
                            print(f"    Calculated approximation rate: {approximation_rate:.2f}%")
                            return approximation_rate
                        else:
                            return 0.0
                else:
                    print(f"    CSV debug: data_idx={data_idx} out of range (file has {len(lines)} lines)")
            
            # データが見つからない場合は0.0を返す（GCNと同じ処理）
            return 0.0
            
        except Exception as e:
            print(f"Warning: Error reading exact solution file: {e}")
            return 0.0