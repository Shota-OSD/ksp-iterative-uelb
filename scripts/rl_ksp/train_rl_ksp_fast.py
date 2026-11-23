#!/usr/bin/env python3
"""
最適化版 RL-KSP 学習・テストスクリプト

MinMaxLoadKSPsEnvFast（高速化環境）を使用する点のみ通常版と異なる。
設定ファイルやその他の引数は train_rl_ksp.py と完全に同一。

使用例:
    python scripts/rl_ksp/train_rl_ksp_fast.py --config configs/rl_ksp/rl_config.json
"""

import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from scripts.rl_ksp.train_rl_ksp import main
from src.rl_ksp.environment.rl_environment_fast import MinMaxLoadKSPsEnvFast

if __name__ == "__main__":
    main(env_class=MinMaxLoadKSPsEnvFast)
