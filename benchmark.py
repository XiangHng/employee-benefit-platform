"""Loaders and validators for external data (MEPS-IC, FRED) plus the bundled copies."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"
BENCH_COLS = ["view", "group", "single_premium", "source_table"]
BENCH_VIEWS = {"industry", "size", "state"}


def bundled_benchmark():
    """All data/meps_*.csv benchmark files combined, or None if none exist.

    Files may cover different years; the year is part of each row's source_table.
    """
    files = sorted(DATA_DIR.glob("meps_*.csv"))
    if not files:
        return None
    return pd.concat([load_benchmark(p) for p in files], ignore_index=True)

def bundled_cpi():
    """Medical-care CPI shipped in data/, or None if the file is absent."""
    p = DATA_DIR / "CPIMEDSL.csv"
    return load_fred(p) if p.exists() else None


def load_benchmark(src):
    """Read a MEPS-IC benchmark CSV and return a clean frame.

    Required columns: view (industry, size or state), group, single_premium,
    source_table. Suppressed cells ("--", "*", blank) become NaN and are dropped.
    Raises ValueError with a readable message on any contract violation.
    """
    d = pd.read_csv(src, dtype={"view": str, "group": str, "source_table": str})
    d.columns = [c.strip().lower() for c in d.columns]
    missing = [c for c in BENCH_COLS if c not in d.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")
    d = d[BENCH_COLS].copy()
    d["view"] = d["view"].str.strip().str.lower()
    d["group"] = d["group"].str.strip()
    bad = sorted(set(d["view"].dropna()) - BENCH_VIEWS)
    if bad:
        raise ValueError(f"Unknown view value(s): {', '.join(bad)}; use industry, size or state")
    d["single_premium"] = pd.to_numeric(
        d["single_premium"].astype(str).str.replace(",", "").str.replace("$", "", regex=False),
        errors="coerce")
    d = d.dropna(subset=["view", "group", "single_premium"])
    if d.empty:
        raise ValueError("No usable rows after removing suppressed or non-numeric premiums")
    if (d["single_premium"] <= 0).any():
        raise ValueError("single_premium must be positive")
    if d.duplicated(["view", "group"]).any():
        raise ValueError("Duplicate (view, group) rows; keep one source table per view")
    return d.reset_index(drop=True)


def load_fred(src):
    """Read a FRED CSV (date, value) into a monthly float Series with a DatetimeIndex."""
    d = pd.read_csv(src, index_col=0)
    if d.shape[1] < 1:
        raise ValueError("Expected two columns: date and value")
    idx = pd.to_datetime(d.index, errors="coerce")
    if idx.isna().any():
        raise ValueError("First column must hold dates")
    s = pd.Series(pd.to_numeric(d.iloc[:, 0], errors="coerce").to_numpy(), index=idx)
    if s.index.duplicated().any():
        raise ValueError("Duplicate dates")
    s = s.sort_index().asfreq("MS")
    first, last = s.first_valid_index(), s.last_valid_index()
    if first is None:
        raise ValueError("No numeric values")
    return s.loc[first:last]

