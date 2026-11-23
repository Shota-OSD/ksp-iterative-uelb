# ksp-iterative-uelb

KSP-Iterative によるユーザ・エッジ負荷分散（Urban Edge Load Balancing, UELB）のコード・インスタンス・結果。
IEEE Access 論文（KSP-Iterative）の再現用リポジトリ。

- ライセンス: **コードは MIT**（`LICENSE`）、**データは CC BY 4.0**（`LICENSE-data`）
  - MIT: `src/`、`scripts/`、`configs/`、`figures/make_figures.py`
  - CC BY 4.0: `instances/`、`results/`（図・表 `figures/*.pdf|png|tex` も結果の一部として同じ扱い）
  - TODO: `LICENSE` の著作権者は Shota Osada のみ。共著者を並べるかは未決
- DOI: TBD（release 後に Zenodo で取得）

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
- 実験機: AMD Ryzen Threadripper 3960X、256 GB、Ubuntu（実験時の版は要確認。現在は 24.04）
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

## 注意

- config の `skip_exact` / `solver_*` は元の実験設定のまま。ILP・KSP-ILP の時間制限は 300 s、gap 5%。
- `GCN_UELB_DATA_ROOT` などの名前は元プロジェクトの名残。
