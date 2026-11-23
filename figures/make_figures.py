#!/usr/bin/env python3
"""Section VI の論文掲載用の図と Table VI-1 を data/fast_c*.csv から作る。

既存の図（../*.png）からの変更点:
  - 用語: MLU → maximum load factor L、Full-path ILP → ILP (gap ≤ 5%)
  - 図タイトルを削除（キャプションで説明する）
  - 図幅を IEEE 2 段組の全幅（7.16 in）に統一
  - 箱ひげのひげ = 最小値〜最大値（whis=(0, 100)、外れ値ドットなし）

使い方:
  python make_figures.py            # このディレクトリに png / pdf / tex を出力
"""
import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, '..', 'results', 'fast')
SCALES = [30, 60, 90, 120, 150, 180]
LABELS = [str(c) for c in SCALES]
XLABEL = r'Number of commodities $|D|$'
WIDTH = 7.16  # IEEE 2 段組の全幅 [in]

METHODS = {
    'ILP': (r'ILP (gap $\leq$ 5%)', '#4C72B0'),
    'KSP-ILP': (r'KSP-ILP (gap $\leq$ 5%)', '#55A868'),
    'KSP-Iter': ('KSP-Iterative', '#DD8452'),
    'SP': ('Shortest path', '#937860'),
}
HATCH = {'ILP': '', 'KSP-ILP': '\\\\\\', 'KSP-Iter': '...', 'SP': 'xx'}  # 白黒印刷でも区別できるようにする（細線）
HATCH_BY_LABEL = {METHODS[k][0]: h for k, h in HATCH.items()}
HATCH_BY_LABEL[r'$r_{\mathrm{ILP}}$ (vs. ILP)'] = HATCH['ILP']
HATCH_BY_LABEL[r'$r_{\mathrm{KSP{-}ILP}}$ (vs. KSP-ILP)'] = HATCH['KSP-ILP']
L_COL = {'ILP': 'exact_mlu', 'KSP-ILP': 'ksp_ilp_mlu', 'KSP-Iter': 'max_load', 'SP': 'sp_mlu'}
T_COL = {'ILP': 'exact_time', 'KSP-ILP': 'ksp_ilp_time', 'KSP-Iter': 'time'}

BOX = dict(whis=(0, 100), showfliers=False, showmeans=True, patch_artist=True,
           medianprops=dict(color='#C44E52', linewidth=1.4),
           meanprops=dict(marker='D', markerfacecolor='white',
                          markeredgecolor='black', markersize=3.5),
           whiskerprops=dict(linewidth=0.9), capprops=dict(linewidth=0.9))

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    'mathtext.fontset': 'custom', 'mathtext.rm': 'Times New Roman',
    'mathtext.it': 'Times New Roman:italic', 'mathtext.bf': 'Times New Roman:bold',
    'hatch.linewidth': 0.5, 'font.size': 9, 'legend.fontsize': 8,
    'axes.labelsize': 9, 'pdf.fonttype': 42, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
})


def load():
    out = {}
    for c in SCALES:
        with open(os.path.join(DATA, f'fast_c{c}.csv'), newline='') as f:
            rows = list(csv.DictReader(f))
        out[c] = {k: np.array([float(r[k]) if r[k] not in ('', 'None') else np.nan
                               for r in rows]) for k in rows[0]}
    return out


def finite(a):
    return a[np.isfinite(a)]


def grouped_box(ax, series, colors, names, gap=1.0):
    """series[m][s] = スケール s における手法 m の配列。スケールごとに手法を並べる。"""
    m = len(series)
    w = 0.8 / m
    base = np.arange(len(SCALES)) * gap
    for i, (data, color, name) in enumerate(zip(series, colors, names)):
        pos = base + (i - (m - 1) / 2) * w
        bp = ax.boxplot([finite(d) for d in data], positions=pos, widths=w * 0.85, **BOX)
        for p in bp['boxes']:
            p.set_facecolor(matplotlib.colors.to_rgba(color, 0.6))  # 塗りだけ半透明にし、枠線とハッチは不透明の黒
            p.set_edgecolor('black')
            p.set_linewidth(0.8)
            p.set_hatch(HATCH_BY_LABEL.get(name))
        bp['boxes'][0].set_label(name)
    ax.set_xticks(base)
    ax.set_xticklabels(LABELS)
    ax.set_xlim(base[0] - 0.5, base[-1] + 0.5)
    ax.set_xlabel(XLABEL)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.set_axisbelow(True)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(HERE, f'{name}.{ext}'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('saved:', name)


def fig_load_factor(d):
    keys = ['ILP', 'KSP-ILP', 'KSP-Iter', 'SP']
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    grouped_box(ax, [[d[c][L_COL[k]] for c in SCALES] for k in keys],
                [METHODS[k][1] for k in keys], [METHODS[k][0] for k in keys])
    ax.axhline(1.0, color='black', linewidth=0.9, linestyle='--', alpha=0.7)
    ax.set_ylabel(r'Maximum load factor $L$')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=False)
    ax.set_ylim(0, 4.0)
    save(fig, 'fig_load_factor')


def fig_rel_ilp(d):
    """相対差 r = (L_KSP-Iter - L_baseline) / L_baseline [%]"""
    it = lambda c: d[c]['max_load']
    series = [[100 * (it(c) - d[c]['exact_mlu']) / d[c]['exact_mlu'] for c in SCALES],
              [100 * (it(c) - d[c]['ksp_ilp_mlu']) / d[c]['ksp_ilp_mlu'] for c in SCALES]]
    names = [r'$r_{\mathrm{ILP}}$ (vs. ILP)', r'$r_{\mathrm{KSP{-}ILP}}$ (vs. KSP-ILP)']
    fig, ax = plt.subplots(figsize=(WIDTH, 2.1))
    grouped_box(ax, series, [METHODS['ILP'][1], METHODS['KSP-ILP'][1]], names)
    ax.axhline(0.0, color='black', linewidth=0.9, linestyle='--', alpha=0.7)
    ax.set_ylabel('Relative difference (%)')
    ax.legend(loc='upper left', ncol=2)
    save(fig, 'fig_rel_ilp')


def fig_time(d):
    keys = ['ILP', 'KSP-ILP', 'KSP-Iter']
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8))
    grouped_box(ax, [[d[c][T_COL[k]] for c in SCALES] for k in keys],
                [METHODS[k][1] for k in keys], [METHODS[k][0] for k in keys])
    ax.set_yscale('log')
    ax.axhline(300, color='gray', linewidth=0.8, linestyle='-.', alpha=0.8)
    ax.text(ax.get_xlim()[1] - 0.05, 300 * 1.15, 'time limit (300 s)',
            ha='right', va='bottom', fontsize=8, color='gray')
    ax.set_ylim(0.03, 700)
    ax.set_ylabel('Computation time (s)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    save(fig, 'fig_time')


def fig_rel_sp(d):
    """SP からの相対削減 r_SP = (L_SP - L_KSP-Iter) / L_SP [%]"""
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    grouped_box(ax, [[100 * (d[c]['sp_mlu'] - d[c]['max_load']) / d[c]['sp_mlu'] for c in SCALES]],
                ['#8172B2'], [None])
    ax.set_ylim(0, 100)
    ax.set_ylabel(r'Relative reduction $r_{\mathrm{SP}}$ (%)')
    save(fig, 'fig_rel_sp')


def fig_violation(d):
    keys = ['ILP', 'KSP-ILP', 'KSP-Iter', 'SP']
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    w = 0.8 / len(keys)
    base = np.arange(len(SCALES))
    for i, k in enumerate(keys):
        rates = [100 * np.mean(finite(d[c][L_COL[k]]) > 1.0) for c in SCALES]
        pos = base + (i - (len(keys) - 1) / 2) * w
        ax.bar(pos, rates, width=w * 0.92, color=METHODS[k][1], alpha=0.85, label=METHODS[k][0],
               hatch=HATCH[k], edgecolor='black', linewidth=0.5)
        if k == 'KSP-Iter':
            for x, r in zip(pos, rates):
                ax.annotate(f'{r:.1f}', (x, r), textcoords='offset points', xytext=(0, 1.5),
                            ha='center', fontsize=8,
                            bbox=dict(fc='white', ec='none', pad=0.3, alpha=0.85))
    ax.set_xticks(base)
    ax.set_xticklabels(LABELS)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel(r'Instances with $L > 1$ (%)')
    ax.set_ylim(0, 135)
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='upper right', fontsize=8, ncol=2)
    save(fig, 'fig_violation')


def fig_time_trend(d):
    """計算時間の中央値（実線）と平均値（破線）の |D| に対する推移"""
    from matplotlib.lines import Line2D
    keys = ['ILP', 'KSP-ILP', 'KSP-Iter']
    markers = {'ILP': 'o', 'KSP-ILP': 's', 'KSP-Iter': '^'}
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k in keys:
        name, color = METHODS[k]
        med = [np.median(finite(d[c][T_COL[k]])) for c in SCALES]
        mean = [np.mean(finite(d[c][T_COL[k]])) for c in SCALES]
        ax.plot(SCALES, med, color=color, marker=markers[k], markersize=4, linewidth=1.4)
        ax.plot(SCALES, mean, color=color, marker=markers[k], markersize=4, linewidth=1.2,
                linestyle='--', markerfacecolor='white')
    ax.set_yscale('log')
    ax.set_xticks(SCALES)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel('Computation time (s)')
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], color=METHODS[k][1], marker=markers[k], markersize=4,
                      label=METHODS[k][0]) for k in keys]
    handles += [Line2D([], [], color='black', linewidth=1.4, label='Median'),
                Line2D([], [], color='black', linewidth=1.2, linestyle='--', label='Mean')]
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
              fontsize=8, frameon=False)
    save(fig, 'fig_time_trend')


def fig_time_trend_iqr(d):
    """計算時間の中央値（線）と IQR（帯）の |D| に対する推移"""
    keys = ['ILP', 'KSP-ILP', 'KSP-Iter']
    markers = {'ILP': 'o', 'KSP-ILP': 's', 'KSP-Iter': '^'}
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for k in keys:
        name, color = METHODS[k]
        q1, med, q3 = np.array([np.percentile(finite(d[c][T_COL[k]]), [25, 50, 75])
                                for c in SCALES]).T
        ax.fill_between(SCALES, q1, q3, color=color, alpha=0.18, linewidth=0)
        ax.plot(SCALES, med, color=color, marker=markers[k], markersize=4, linewidth=1.4,
                label=name)
    ax.set_yscale('log')
    ax.set_xticks(SCALES)
    ax.set_xlabel(XLABEL)
    ax.set_ylabel('Computation time (s)')
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2, fontsize=8,
              frameon=False)
    save(fig, 'fig_time_trend_iqr')


def table_summary(d):
    """Table VI-1: スケール別サマリ（LaTeX）"""
    def med(a):
        return np.median(finite(a))
    lines = [
        r'\begin{table*}[t]',
        r'\centering',
        r'\caption{Summary of results per commodity scale (median over 320 instances; '
        r'computation time is given as median / maximum)}',
        r'\label{tab:summary}',
        r'\begin{tabular}{r cccc c c ccc}',
        r'\toprule',
        r' & \multicolumn{4}{c}{Median $L$} & Median & Violation & '
        r'\multicolumn{3}{c}{Computation time (s)} \\',
        r'\cmidrule(lr){2-5} \cmidrule(lr){8-10}',
        r'$|D|$ & ILP & KSP-ILP & KSP-Iter. & SP & $r_{\mathrm{ILP}}$ (\%) & rate (KSP-Iter.) '
        r'& ILP & KSP-ILP & KSP-Iter. \\',
        r'\midrule',
    ]
    for c in SCALES:
        x = d[c]
        t = lambda k, nd=1: f'{med(x[k]):.2f} / {np.nanmax(x[k]):.{nd}f}'
        viol = 100 * np.mean(finite(x['max_load']) > 1.0)
        lines.append(
            f'{c} & {med(x["exact_mlu"]):.3f} & {med(x["ksp_ilp_mlu"]):.3f} & '
            f'{med(x["max_load"]):.3f} & {med(x["sp_mlu"]):.3f} & {med(100 * (x["max_load"] - x["exact_mlu"]) / x["exact_mlu"]):.1f} & '
            f'{viol:.1f}\\% & {t("exact_time")} & {t("ksp_ilp_time")} & {t("time", 2)} \\\\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table*}']
    path = os.path.join(HERE, 'table_summary.tex')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('saved: table_summary.tex')


if __name__ == '__main__':
    data = load()
    fig_load_factor(data)
    fig_rel_ilp(data)
    fig_time(data)
    fig_rel_sp(data)
    fig_violation(data)
    fig_time_trend(data)
    fig_time_trend_iqr(data)
    table_summary(data)
