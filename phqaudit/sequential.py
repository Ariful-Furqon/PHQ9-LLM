# P(answer to item j | sum of the answers to items before j): shared by the KG (arm A7) and baseline B4.
import numpy as np

BANDS = ((0, 0), (1, 2), (3, 5), (6, 9), (10, 27))  # preceding-sum bands
MIN_N = 30  # cells with fewer respondents fall back to the nearest band with enough data
LEVELS = 4


def band_label(lo, hi):
    return f"{lo}" if lo == hi else f"{lo}-{hi}" if hi < 27 else f"{lo}+"


def band_of(s):
    return next(i for i, (lo, hi) in enumerate(BANDS) if lo <= s <= hi)


def conditional_tables(x, min_n=MIN_N):
    # tables[j][b] = (P(0..3), n) for item j among respondents whose items before j sum into band b.
    x = np.asarray(x, dtype=int)
    tables = []
    for j in range(x.shape[1]):
        pre = x[:, :j].sum(1)
        cells = {}
        for b, (lo, hi) in enumerate(BANDS):
            m = (pre >= lo) & (pre <= hi)
            if m.sum() >= min_n:
                cells[b] = ((np.bincount(x[m, j], minlength=LEVELS) / m.sum()).tolist(), int(m.sum()))
        tables.append(cells)
    return tables


def lookup(tables, j, s):
    # Cell for item j given preceding sum s; nearest band with data (lower bands first on ties).
    b = band_of(s)
    for d in range(len(BANDS)):
        for c in (b - d, b + d):
            if c in tables[j]:
                return c, tables[j][c]
    raise ValueError(f"no data for item {j}")
