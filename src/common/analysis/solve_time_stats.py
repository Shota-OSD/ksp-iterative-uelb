"""solution CSV から ILP 計算時間・mip_gap を集計するモジュール.

対象ファイル (いずれも 1 行 = 1 インスタンス, 列は ``[MLU, solve_time, mip_gap]``)::

    <dataset>/<mode>_data/exact_solution.csv
    <dataset>/<mode>_data/ksp_ilp_K{K}_solution.csv

空欄 (ソルバー失敗時に書かれる ``None``) は欠損として扱い、集計から除外する。
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

# solve_time が time_limit のこの割合以上ならタイムアウト到達とみなす
TIMEOUT_RATIO = 0.99


@dataclass
class SolutionRow:
    """solution CSV の 1 行."""

    index: int
    mlu: Optional[float]
    solve_time: Optional[float]
    mip_gap: Optional[float]


@dataclass
class SolveTimeStats:
    """1 ファイル分の集計結果."""

    path: Path
    num_rows: int
    expected_rows: Optional[int]
    # solve time
    num_times: int
    mean: Optional[float]
    median: Optional[float]
    q1: Optional[float]
    q3: Optional[float]
    iqr: Optional[float]
    minimum: Optional[float]
    maximum: Optional[float]
    stdev: Optional[float]
    # mip gap
    num_gaps: int
    gap_missing: int
    gap_zero: int
    gap_positive: int
    gap_mean: Optional[float]
    gap_max: Optional[float]
    gap_over_target: Optional[int]
    ratio_gap: Optional[float]
    # timeout
    time_limit: Optional[float]
    timeout_count: Optional[int]
    # 欠損 (ソルバー失敗などで値が書かれていない行)
    missing_rows: int

    @property
    def row_count_ok(self) -> bool:
        """期待行数と一致するか (期待値未指定なら True)."""
        return self.expected_rows is None or self.num_rows == self.expected_rows

    @property
    def timeout_rate(self) -> Optional[float]:
        """タイムアウト到達率 [%]."""
        if self.timeout_count is None or self.num_times == 0:
            return None
        return 100.0 * self.timeout_count / self.num_times


def _parse_float(value: str) -> Optional[float]:
    """CSV セルを float に変換する (空欄・NaN・不正値は None)."""
    text = value.strip()
    if not text or text.lower() in ('none', 'nan', 'null'):
        return None
    try:
        parsed = float(text)
    except ValueError:
        return None
    return None if math.isnan(parsed) else parsed


def load_solution_csv(path: Path) -> List[SolutionRow]:
    """solution CSV を読み込んで ``SolutionRow`` のリストを返す."""
    rows: List[SolutionRow] = []
    with open(path, 'r', newline='') as f:
        for idx, raw in enumerate(csv.reader(f)):
            # 完全な空行のみ読み飛ばす。``,,`` (ソルバー失敗時の None 行) は
            # インデックス整合のため欠損行として保持する。
            if not raw:
                continue
            values = [_parse_float(cell) for cell in raw[:3]]
            values += [None] * (3 - len(values))
            rows.append(SolutionRow(idx, values[0], values[1], values[2]))
    return rows


def quantile(sorted_values: Sequence[float], q: float) -> float:
    """線形補間による分位点 (numpy.percentile のデフォルトと同じ定義)."""
    if not sorted_values:
        raise ValueError("quantile() には 1 つ以上の値が必要です")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * q
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return float(sorted_values[int(pos)])
    frac = pos - lower
    return float(sorted_values[lower] * (1.0 - frac) + sorted_values[upper] * frac)


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def _stdev(values: Sequence[float]) -> Optional[float]:
    """標本標準偏差 (n<2 なら None)."""
    if len(values) < 2:
        return None
    avg = sum(values) / len(values)
    return math.sqrt(sum((v - avg) ** 2 for v in values) / (len(values) - 1))


def summarize_rows(
    rows: Sequence[SolutionRow],
    path: Path,
    expected_rows: Optional[int] = None,
    time_limit: Optional[float] = None,
    ratio_gap: Optional[float] = None,
) -> SolveTimeStats:
    """``SolutionRow`` のリストを集計する.

    Args:
        rows: 対象行
        path: 集計対象の CSV パス (表示用)
        expected_rows: 期待行数 (例: 320)。None なら検証しない
        time_limit: ソルバー制限時間 [秒]。タイムアウト到達率の判定に使う
        ratio_gap: 目標 MIP ギャップ (例: 0.05)。超過件数の判定に使う
    """
    times = sorted(r.solve_time for r in rows if r.solve_time is not None)
    gaps = [r.mip_gap for r in rows if r.mip_gap is not None]
    missing_rows = sum(1 for r in rows if r.mlu is None and r.solve_time is None)

    timeout_count = None
    if time_limit is not None and times:
        threshold = time_limit * TIMEOUT_RATIO
        timeout_count = sum(1 for t in times if t >= threshold)

    gap_over_target = None
    if ratio_gap is not None and gaps:
        gap_over_target = sum(1 for g in gaps if g > ratio_gap)

    return SolveTimeStats(
        path=path,
        num_rows=len(rows),
        expected_rows=expected_rows,
        num_times=len(times),
        mean=_mean(times),
        median=quantile(times, 0.5) if times else None,
        q1=quantile(times, 0.25) if times else None,
        q3=quantile(times, 0.75) if times else None,
        iqr=(quantile(times, 0.75) - quantile(times, 0.25)) if times else None,
        minimum=times[0] if times else None,
        maximum=times[-1] if times else None,
        stdev=_stdev(times),
        num_gaps=len(gaps),
        gap_missing=len(rows) - len(gaps),
        gap_zero=sum(1 for g in gaps if g == 0.0),
        gap_positive=sum(1 for g in gaps if g > 0.0),
        gap_mean=_mean(gaps),
        gap_max=max(gaps) if gaps else None,
        gap_over_target=gap_over_target,
        ratio_gap=ratio_gap,
        time_limit=time_limit,
        timeout_count=timeout_count,
        missing_rows=missing_rows,
    )


def summarize_file(
    path: Path,
    expected_rows: Optional[int] = None,
    time_limit: Optional[float] = None,
    ratio_gap: Optional[float] = None,
) -> SolveTimeStats:
    """CSV を読み込んで集計する."""
    return summarize_rows(
        load_solution_csv(path),
        path=path,
        expected_rows=expected_rows,
        time_limit=time_limit,
        ratio_gap=ratio_gap,
    )
