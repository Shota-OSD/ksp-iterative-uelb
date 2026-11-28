# ksp-iterative-uelb

KSP-Iterative による Unsplittable flow Edge Load factor Balancing (UELB) 問題のコード・インスタンス・結果。
IEEE Access 論文（KSP-Iterative）の再現用リポジトリ。

- ライセンス: **コードは MIT**（`LICENSE`）、**データは CC BY 4.0**（`LICENSE-data`）
  - MIT: `src/`、`scripts/`、`configs/`、`figures/make_figures.py`
  - CC BY 4.0: `instances/`、`results/`（図・表 `figures/*.pdf|png|tex` も結果の一部として同じ扱い）
  - `LICENSE` の著作権者は Shota Osada, Himeno Takahashi。Norihiko Shinomiya は並べない（コードの執筆者ではないため。2026-11-28 決定）
- DOI: [10.5281/zenodo.24614909](https://doi.org/10.5281/zenodo.24614909)（全版を指す Concept DOI。v1.0.0 は 10.5281/zenodo.24614915）

## 中身

| パス | 内容 |
|---|---|
| `src/rl_ksp/environment/` | KSP-Iterative（`rl_environment.py`, 高速版 `rl_environment_fast.py`） |
| `src/common/solvers/` | ILP baseline（arc-based MILP, `exact_ilp.py`）、KSP-ILP（`ksp_ilp.py`） |
| `src/common/graph/` | K 最短路（`k_shortest_path.py`）、NSFNET 生成・インスタンス生成（`graph_making.py`, `graph_utils.py`） |
| `src/common/data_management/` | インスタンス生成・読み込み |
| `scripts/common/` | `generate_data.py`（生成）、`compute_exact_solution.py`（ILP）、`compute_ksp_ilp.py`（KSP-ILP）、`summarize_solve_time.py`（計算時間集計） |
| `scripts/rl_ksp/` | `train_rl_ksp_fast.py`（評価入口）、`eval_step_stop.py`（T 固定 / T 無制限）、`sweep_max_step.py` |
| `configs/` | 6 規模（\|D\| = 30, 60, 90, 120, 150, 180）の config |
| `instances/` | 評価用 1,920 インスタンス（6 規模 × 320、約 19 MB）と、ILP / KSP-ILP の解（`exact_solution.csv`, `ksp_ilp_K10_solution.csv`） |
| `results/fast/` | 論文の結果 CSV（`fast_c*.csv`。SP・ILP・KSP-ILP・KSP-Iterative の負荷率と計算時間） |
| `results/perT/` | T 無制限（局所最適で打ち切り）の結果 `perT_nsfnet_c*_rho03.csv` |
| `figures/` | `make_figures.py` と、生成済みの図・`table_summary.tex` |

最短路（SP）の値は `sp_mlu` 列に入っている（インスタンス生成時に計算）。

## 環境

- Python 3.9、NetworkX 2.7.1、PuLP 2.7.0（CBC 2.10.3、単一スレッド）、PyTorch 2.5.1（推論に NN は使わないが import する）
- 実験機: AMD Ryzen Threadripper 3960X、256 GB、Ubuntu Linux
- `pip install -r requirements.txt`（conda でも可）

## インスタンス

NSFNET（14 ノード）。容量は [500, 2500) の一様整数。需要は [5, u_max] の一様整数で
u_max = 2 × 8400 / |D| − 5（四捨五入。config の `demand_higher`）。送受信対は全順序対から非復元抽出
（`random.sample`）。

**シード: 固定していない。** 生成コードは Python 標準の `random` を乱数シード無しで使うため、
`generate_data.py` を再実行しても同じインスタンスにはならない。論文のインスタンスは
`instances/` に同梱したものを使うこと（論文の数値はこれで再現される）。

データの置き場所: 約 19 MB（git 圧縮後 約 1.4 MB）なので、このリポジトリにそのまま含めた。
Zenodo の release にも同じ内容が入る。

## 再現手順

**同梱の `instances/` を正として評価する。** 論文の数値はこのインスタンスで出したもの。

> 生成コード（`generate_data.py`）は乱数シードを固定していないため、再実行しても同一のインスタンスにはならない。
> 生成し直したデータで評価しても、論文の数値とは（統計的に同等でも）一致しない。

データ置き場を環境変数で指定する（`instances/<dataset_name>/test_data/` の形）。

```bash
export GCN_UELB_DATA_ROOT=$PWD/instances
```

1. **評価（KSP-Iterative, T = 20）**
   ```bash
   python scripts/rl_ksp/train_rl_ksp_fast.py --config configs/nsfnet_c30_rho03.json --action-mode greedy_index0
   ```
   結果は `results/rl_test_results_<時刻>.csv`。`results/fast/fast_c30.csv` と同じ形式。
   ILP と KSP-ILP の解は `instances/` の `exact_solution.csv`・`ksp_ilp_K10_solution.csv` に入っているので、解き直す必要はない。
2. **T 無制限（局所最適で打ち切り）**
   ```bash
   python scripts/rl_ksp/eval_step_stop.py --config configs/nsfnet_c30_rho03.json \
       --max-step 20 --safety-max-step 500 --out-dir logs/stepstop
   ```
   `perT_*.csv` が出る（同梱の `results/perT/` と同じ形式）。
3. **図・表**
   ```bash
   python figures/make_figures.py   # results/fast/fast_c*.csv → figures/*.pdf, *.png, table_summary.tex
   ```

動作確認: 同梱インスタンスの C30 先頭 5 件を手順 1 で評価し、`results/fast/fast_c30.csv` の先頭 5 件と
`max_load`・`sp_mlu`・`ksp_ilp_mlu`・`exact_mlu` が一致することを確認済み（計算時間は実行環境で変わる）。

### 参考: インスタンスの再生成（論文の数値は再現されない）

別のインスタンスで試したい場合のみ。

```bash
python scripts/common/generate_data.py --config configs/nsfnet_c30_rho03.json --modes test --force --skip-exact
python scripts/common/compute_exact_solution.py --config configs/nsfnet_c30_rho03.json   # ILP (gap<=5%, 300 s)
python scripts/common/compute_ksp_ilp.py --config configs/nsfnet_c30_rho03.json --K 10   # KSP-ILP
```

## 出典（Provenance）

KSP-Iterative の環境・ILP baseline・グラフ生成の一部は、Himeno Takahashi 氏の RL-KSPs（2023-2025）に由来する。
該当ファイルの冒頭に出典コメントを入れてある。

| ファイル | 由来 | 確度 |
|---|---|---|
| `src/common/graph/flow.py` | RL-KSPs `flow.py`（コメントのみ変更） | 確認済み |
| `src/common/graph/graph_making.py` | RL-KSPs `graph_making.py`（約 55 行が一致、L72-91 は連続一致） | 確認済み |
| `src/rl_ksp/environment/rl_environment.py` | RL-KSPs `deepRLmain.py` の環境クラスを再構成 | 確認済み（docstring にも明記） |
| `src/common/solvers/exact_ilp.py` | arc-based MILP（変数 `x{l}_{m}`、目的 `L`）が `deepexactsolution.py` と同じ | 確認済み |
| `src/rl_ksp/train/rl_trainer.py` | 学習・評価の流れが `deepRLmain.py` に準拠（PyTorch で再実装） | 要確認 |

上記以外（`dqn_model.py`・`k_shortest_path.py` 含む）で逐語的な一致は見つかっていない。

> 出典コメントの "Used with permission" は、Himeno Takahashi 氏の了承を得ている（2026-11-28）。

## 注意

- config の `skip_exact` / `solver_*` は元の実験設定のまま。ILP・KSP-ILP の時間制限は 300 s、gap 5%。
- `GCN_UELB_DATA_ROOT` などの名前は元プロジェクトの名残。
