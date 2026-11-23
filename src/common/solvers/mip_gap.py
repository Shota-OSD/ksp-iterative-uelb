"""MIP gap の記録ルール.

``ratioGap`` を付けて CBC を走らせると、探索木が枯れて "Optimal" が返った時点で
CBC がログに出す best possible は **incumbent と同じ値に崩れる**。cutoff
``incumbent * (1 - ratioGap)`` より良い解が無いことしか示していないのに、
そのまま下界として使うと gap が 0.0 と誤記録される（#105 の所見6）。

実際に #105 では NSFNet C30 の 20 件すべてが gap 0.0000 と記録されていたが、
HiGHS を gap 0 で解くと 10/20 でより小さい最適値が出た（最大 3.8%）。

ここでは「記録する gap は常に **真の gap の上界**」という規約に統一し、
その値が実測なのか要求許容値なのかを ``gap_kind`` で区別する。

====================  ==========================================================
``gap_kind``          意味
====================  ==========================================================
``proven``            有効な双対下界から計算した gap。真の gap はこの値以下
``gap_bound``         ``ratioGap`` で打ち切った。真の gap は不明だがこの値以下
``unknown``           gap を決められなかった（目的関数値が無い等）
====================  ==========================================================
"""

from __future__ import annotations

from typing import Optional, Tuple

GAP_PROVEN = 'proven'
GAP_BOUND = 'gap_bound'
GAP_UNKNOWN = 'unknown'


# CBC が「解が無い」と判断したときの PuLP ステータス
_CBC_NO_SOLUTION = ('Infeasible', 'Unbounded', 'Undefined')
# 時間切れで打ち切られたときに CBC が返しうる PuLP ステータス
_CBC_STOPPED = ('Optimal', 'Not Solved', 'Undefined')


def cbc_has_solution(status_str: str, obj_val: Optional[float]) -> bool:
    """CBC が実際に実行可能解を持って終わったか.

    CBC は解が無くても ``L.value()`` に LP 緩和の値を残すことがあるため、
    目的関数値の有無だけでは判定できない（Germany50 C60 idx 1 は
    ``Infeasible`` なのに 1.032 が返る）。
    """
    if obj_val is None:
        return False
    return status_str not in _CBC_NO_SOLUTION


def cbc_status_label(status_str: str, hit_time_limit: bool) -> str:
    """記録用のステータス文字列。時間切れを 'TimeLimit' に寄せる.

    CBC は時間切れを PuLP 側では 'Optimal'（incumbent あり）や 'Not Solved'
    として返すので、経過時間で判定し直す。
    """
    if hit_time_limit and status_str in _CBC_STOPPED:
        return 'TimeLimit'
    return status_str


def gap_from_bound(obj_val: Optional[float],
                   dual_bound: Optional[float]) -> Optional[float]:
    """``(obj - bound) / obj`` を返す。計算できなければ None."""
    if obj_val is None or obj_val <= 0 or dual_bound is None:
        return None
    return (obj_val - dual_bound) / obj_val


def resolve_cbc_gap(obj_val: Optional[float],
                    log_bound: Optional[float],
                    ratio_gap: Optional[float],
                    hit_time_limit: bool) -> Tuple[Optional[float], str]:
    """CBC の結果から (gap, gap_kind) を決める.

    Args:
        obj_val: CBC が返した目的関数値（incumbent）
        log_bound: ``parse_cbc_log_for_bound`` が返した best possible
        ratio_gap: 渡した ``ratioGap``（None なら真の最適解を要求した）
        hit_time_limit: 制限時間に達して打ち切られたか

    場合分けは「時間切れしたか」が先に立つ。

    時間切れした場合、ログの best possible は原則として有効な全体下界である。
    ``ratioGap`` の cutoff で枝刈りされた部分木には cutoff より良い解が無く、
    残った open node の下界はその cutoff より小さいからである。よって
    ``log_gap`` は真の gap の上界であり ``proven`` として記録できる。
    ただし ``log_gap < ratio_gap`` なら本来その時点で終了しているはずで、
    bound が incumbent に崩れている（Germany50 C60 idx 0 の 300 s 打ち切りで
    bound == incumbent、gap 0.0000 が記録されていた）。この矛盾した組み合わせは
    数値をでっち上げずに ``unknown`` とする。bound が取れなかった場合も同じ。

    時間内に終了した場合、

    * ``ratio_gap`` が無ければ真の最適解なので gap は 0（``proven``）。
    * ``ratio_gap`` があれば、言えるのは「真の gap $\\le$ ratio_gap」だけ
      （``gap_bound``）。打ち切り時の CBC の bound は incumbent に崩れたり、
      最後の改善より前の進捗行のまま古くなっていたりして当てにならないので
      使わない。実測で ``ratio_gap`` より大きい値が出ていても、それは
      bound が古いだけで真の gap の上界としては ``ratio_gap`` のほうが tight。
    """
    if obj_val is None or obj_val <= 0:
        return None, GAP_UNKNOWN

    log_gap = gap_from_bound(obj_val, log_bound)

    if hit_time_limit:
        if log_gap is None:
            return None, GAP_UNKNOWN
        if ratio_gap is not None and log_gap < ratio_gap:
            # 時間切れなのに要求 gap を満たしている = bound が崩れている
            return None, GAP_UNKNOWN
        return log_gap, GAP_PROVEN
    if ratio_gap is None:
        return 0.0, GAP_PROVEN
    return ratio_gap, GAP_BOUND


def resolve_highs_gap(obj_val: Optional[float],
                      dual_bound: Optional[float],
                      reported_gap: Optional[float],
                      ratio_gap: Optional[float]) -> Tuple[Optional[float], str]:
    """HiGHS の結果から (gap, gap_kind) を決める.

    HiGHS は ``mip_rel_gap`` で打ち切っても ``mip_dual_bound`` に有効な双対下界を
    残すため、報告された gap をそのまま ``proven`` として使える。
    双対下界が取れなかった場合だけ ``ratio_gap`` を上界として記録する。
    """
    if obj_val is None:
        return None, GAP_UNKNOWN

    gap = reported_gap
    if gap is None:
        gap = gap_from_bound(obj_val, dual_bound)
    if gap is None:
        return (ratio_gap, GAP_BOUND) if ratio_gap is not None else (None, GAP_UNKNOWN)
    return max(gap, 0.0), GAP_PROVEN
