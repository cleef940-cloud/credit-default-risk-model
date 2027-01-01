"""Weight-of-evidence binning and information value."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


EPS = 0.5  # Laplace-style smoothing for empty good/bad counts


@dataclass
class BinSpec:
    feature: str
    kind: str  # "categorical" or "continuous"
    edges: list[float] | None = None
    categories: list | None = None
    table: pd.DataFrame = field(default_factory=pd.DataFrame)
    iv: float = 0.0


def _woe_iv_from_counts(n_good: np.ndarray, n_bad: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    n_good = n_good.astype(float) + EPS
    n_bad = n_bad.astype(float) + EPS
    dist_good = n_good / n_good.sum()
    dist_bad = n_bad / n_bad.sum()
    # Higher WoE = safer (more goods relative to bads), the usual scorecard sign.
    woe = np.log(dist_good / dist_bad)
    iv_parts = (dist_good - dist_bad) * woe
    return woe, iv_parts, float(iv_parts.sum())


def _assign_continuous(series: pd.Series, edges: list[float]) -> pd.Series:
    bins = pd.cut(series, bins=edges, include_lowest=True, duplicates="drop")
    return bins.astype(str)


def fit_categorical(feature: str, x: pd.Series, y: pd.Series, min_share: float = 0.01) -> BinSpec:
    tmp = pd.DataFrame({"x": x.astype(str), "y": y.astype(int)})
    shares = tmp["x"].value_counts(normalize=True)
    rare = set(shares[shares < min_share].index)
    tmp["bin"] = tmp["x"].where(~tmp["x"].isin(rare), other="RARE")
    table = _bin_table(tmp["bin"], tmp["y"])
    spec = BinSpec(feature=feature, kind="categorical", categories=sorted(tmp["bin"].unique()))
    spec.table = table
    spec.iv = float(table["iv_part"].sum())
    spec._rare = rare  # type: ignore[attr-defined]
    return spec


def fit_continuous(
    feature: str,
    x: pd.Series,
    y: pd.Series,
    n_bins: int = 6,
    min_share: float = 0.05,
) -> BinSpec:
    x = pd.to_numeric(x, errors="coerce")
    qs = np.linspace(0, 1, n_bins + 1)
    edges = np.unique(np.nanquantile(x, qs))
    if len(edges) < 3:
        edges = np.array([x.min() - 1e-9, x.max() + 1e-9])
    edges[0] = -np.inf
    edges[-1] = np.inf
    labels = _assign_continuous(x, edges.tolist())
    tmp = pd.DataFrame({"bin": labels, "y": y.astype(int), "x": x})
    # Merge sparse bins with the neighbour that has the closer event rate.
    tmp = _merge_sparse_bins(tmp, min_share=min_share)
    # Rebuild edges from merged labels is awkward; store the original edges and
    # the final mapping via the table's bin labels after a second cut+merge map.
    table = _bin_table(tmp["bin"], tmp["y"])
    spec = BinSpec(feature=feature, kind="continuous", edges=edges.tolist())
    spec.table = table
    spec.iv = float(table["iv_part"].sum())
    spec._merge_map = tmp.attrs.get("merge_map", {})  # type: ignore[attr-defined]
    return spec


def _merge_sparse_bins(tmp: pd.DataFrame, min_share: float) -> pd.DataFrame:
    """Merge bins below min_share into an adjacent bin. Labels stay strings."""
    work = tmp.copy()
    changed = True
    merge_map: dict[str, str] = {}
    while changed:
        changed = False
        counts = work["bin"].value_counts(normalize=True)
        sparse = counts[counts < min_share]
        if sparse.empty or work["bin"].nunique() <= 2:
            break
        # Merge the sparsest bin into the adjacent bin with closer default rate.
        b = sparse.sort_values().index[0]
        order = (
            work.groupby("bin")["x"].median().sort_values().index.tolist()
        )
        if b not in order:
            break
        i = order.index(b)
        neighbours = []
        if i > 0:
            neighbours.append(order[i - 1])
        if i < len(order) - 1:
            neighbours.append(order[i + 1])
        if not neighbours:
            break
        rate_b = work.loc[work["bin"] == b, "y"].mean()
        target = min(
            neighbours,
            key=lambda nb: abs(work.loc[work["bin"] == nb, "y"].mean() - rate_b),
        )
        new_label = f"{target}|{b}" if target < b else f"{b}|{target}"
        # Keep a stable readable label: union of the two original labels.
        new_label = f"{min(target, b)} ∪ {max(target, b)}"
        work.loc[work["bin"].isin([b, target]), "bin"] = new_label
        merge_map[b] = new_label
        merge_map[target] = new_label
        changed = True
    work.attrs["merge_map"] = merge_map
    return work


def _bin_table(bins: pd.Series, y: pd.Series) -> pd.DataFrame:
    rows = []
    for label, idx in bins.groupby(bins).groups.items():
        yy = y.loc[idx]
        n = int(len(yy))
        n_bad = int(yy.sum())
        n_good = n - n_bad
        rows.append({"bin": str(label), "n": n, "n_good": n_good, "n_bad": n_bad})
    table = pd.DataFrame(rows)
    woe, iv_parts, _ = _woe_iv_from_counts(table["n_good"].to_numpy(), table["n_bad"].to_numpy())
    table["event_rate"] = table["n_bad"] / table["n"]
    table["woe"] = woe
    table["iv_part"] = iv_parts
    table["_sort"] = table["bin"].map(_bin_sort_key)
    table = table.sort_values("_sort").drop(columns="_sort").reset_index(drop=True)
    return table


def _bin_sort_key(label: str):
    text = str(label)
    if text == "RARE":
        return (2, 0.0, text)
    try:
        return (0, float(text), text)
    except ValueError:
        return (1, 0.0, text)


class WoeEncoder:
    """Fit WoE maps on the training sample and transform later samples."""

    def __init__(self, categorical: list[str], continuous: list[str], n_bins: int = 6):
        self.categorical = categorical
        self.continuous = continuous
        self.n_bins = n_bins
        self.specs: dict[str, BinSpec] = {}

    def fit(self, df: pd.DataFrame, y: pd.Series) -> "WoeEncoder":
        for col in self.categorical:
            self.specs[col] = fit_categorical(col, df[col], y)
        for col in self.continuous:
            self.specs[col] = fit_continuous(col, df[col], y, n_bins=self.n_bins)
        return self

    def iv_table(self) -> pd.DataFrame:
        rows = [
            {"feature": name, "iv": spec.iv, "n_bins": len(spec.table)}
            for name, spec in self.specs.items()
        ]
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)

    def transform(self, df: pd.DataFrame, features: list[str] | None = None) -> pd.DataFrame:
        cols = features if features is not None else list(self.specs)
        out = pd.DataFrame(index=df.index)
        for col in cols:
            spec = self.specs[col]
            woe_map = dict(zip(spec.table["bin"], spec.table["woe"]))
            bins = self._bins_for(df[col], spec)
            # Unseen bins get WoE 0 (neutral).
            out[col] = bins.map(woe_map).fillna(0.0).astype(float)
        return out

    def _bins_for(self, series: pd.Series, spec: BinSpec) -> pd.Series:
        if spec.kind == "categorical":
            raw = series.astype(str)
            rare = getattr(spec, "_rare", set())
            mapped = raw.where(~raw.isin(rare), other="RARE")
            known = set(spec.table["bin"])
            return mapped.where(mapped.isin(known), other="RARE")
        labels = _assign_continuous(pd.to_numeric(series, errors="coerce"), spec.edges or [])
        merge_map = getattr(spec, "_merge_map", {})
        if merge_map:
            labels = labels.map(lambda v: merge_map.get(v, v))
        known = set(spec.table["bin"])
        # After merges, labels may still be original cut labels; map through merge_map again.
        labels = labels.map(lambda v: merge_map.get(v, v) if v not in known else v)
        return labels.astype(str)


def iv_strength(iv: float) -> str:
    if iv < 0.02:
        return "not useful"
    if iv < 0.10:
        return "weak"
    if iv < 0.30:
        return "medium"
    if iv < 0.50:
        return "strong"
    return "very strong"
