"""Group comparison on batch means (avoids pseudo-replication).

Typical design: several formulations (groups), each produced in >= 3
independent batches, each batch photographed one or more times.  Individual
capsules are pooled per batch; the batch mean is the experimental unit.
"""
from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

DEFAULT_PATTERN = r"^(?P<group>[^_]+)_(?P<batch>[^_.]+)"


def parse_name(name: str, pattern: str = DEFAULT_PATTERN) -> dict:
    m = re.search(pattern, name)
    if not m:
        return {"group": None, "batch": None}
    d = m.groupdict()
    return {"group": d.get("group"), "batch": d.get("batch")}


def batch_table(capsules: pd.DataFrame, sf_threshold: float = 0.05,
                shape_from_isolated: bool = True) -> pd.DataFrame:
    """One row per (group, batch): pooled capsule statistics."""
    rows = []
    for (g, b), d in capsules.groupby(["group", "batch"], dropna=False):
        iso = d[~d.touching]
        shp = iso if (shape_from_isolated and len(iso) >= 5) else d
        rows.append({
            "group": g, "batch": b, "n_images": d["image"].nunique(),
            "n_capsules": len(d), "n_isolated": len(iso),
            "eq_diameter_mm": d.eq_diameter_mm.mean(),
            "eq_diameter_cv_pct": 100 * d.eq_diameter_mm.std() / d.eq_diameter_mm.mean(),
            "span": (np.percentile(d.eq_diameter_mm, 90) - np.percentile(d.eq_diameter_mm, 10))
                    / np.percentile(d.eq_diameter_mm, 50),
            "SF": shp.SF.mean(),
            f"pct_SF_below_{sf_threshold:g}": 100 * (shp.SF < sf_threshold).mean(),
            "aspect_ratio": shp.aspect_ratio.mean(),
            "solidity": shp.solidity.mean(),
        })
    return pd.DataFrame(rows)


def compact_letters(groups_sorted: list, sig_pairs: set) -> dict:
    """Compact letter display (insert-and-absorb, Piepho 2004)."""
    cols = [set(groups_sorted)]
    for a, b in sig_pairs:
        new = []
        for c in cols:
            if a in c and b in c:
                new += [c - {a}, c - {b}]
            else:
                new.append(c)
        # absorb columns that are subsets of others
        new = [c for i, c in enumerate(new)
               if not any((c < o) or (c == o and j < i) for j, o in enumerate(new) if j != i)]
        cols = new
    # order columns by first group (in sorted order) they contain
    cols.sort(key=lambda c: min(groups_sorted.index(g) for g in c))
    letters = {g: "" for g in groups_sorted}
    for i, c in enumerate(cols):
        ch = chr(ord("a") + i) if i < 26 else f"[{i}]"
        for g in c:
            letters[g] += ch
    return letters


def compare_groups(batches: pd.DataFrame, variables=("eq_diameter_mm", "SF"),
                   alpha: float = 0.05):
    """One-way ANOVA + Tukey HSD on batch means for each variable.

    Returns (summary DataFrame, pairwise DataFrame, text report).
    """
    summary_rows, pair_rows, lines = [], [], []
    for var in variables:
        d = batches.dropna(subset=[var, "group"])
        groups = [g for g in d.group.unique()]
        samples = [d[d.group == g][var].values for g in groups]
        means = {g: s.mean() for g, s in zip(groups, samples)}
        sds = {g: s.std(ddof=1) if len(s) > 1 else np.nan for g, s in zip(groups, samples)}
        ns = {g: len(s) for g, s in zip(groups, samples)}
        lines.append(f"== {var} ==")
        letters = {g: "" for g in groups}
        if len(groups) >= 2 and all(len(s) >= 2 for s in samples):
            F, p = stats.f_oneway(*samples)
            lev = stats.levene(*samples).pvalue
            resid = np.concatenate([s - s.mean() for s in samples])
            with np.errstate(divide="ignore", invalid="ignore"):
                shp = stats.shapiro(resid).pvalue if len(resid) >= 3 else np.nan
            kw = stats.kruskal(*samples).pvalue
            lines.append(f"One-way ANOVA: F = {F:.3f}, p = {p:.4g}  "
                         f"(Shapiro-Wilk residuals p = {shp:.3g}; Levene p = {lev:.3g}; "
                         f"Kruskal-Wallis p = {kw:.4g})")
            tk = stats.tukey_hsd(*samples)
            sig = set()
            for i, j in combinations(range(len(groups)), 2):
                pv = tk.pvalue[i, j]
                ci = tk.confidence_interval(1 - alpha)
                pair_rows.append({"variable": var, "group_1": groups[i], "group_2": groups[j],
                                  "diff": means[groups[i]] - means[groups[j]],
                                  "ci_low": ci.low[i, j], "ci_high": ci.high[i, j],
                                  "p_tukey": pv, "significant": pv < alpha})
                if pv < alpha:
                    sig.add((groups[i], groups[j]))
            order = sorted(groups, key=lambda g: -means[g])
            letters = compact_letters(order, sig)
            lines.append("Tukey HSD letters (groups sharing a letter do not differ): " +
                         ", ".join(f"{g}: {letters[g]}" for g in order))
        else:
            lines.append("Not enough groups/batches for ANOVA (need >= 2 groups with >= 2 batches each).")
        for g in groups:
            summary_rows.append({"variable": var, "group": g, "n_batches": ns[g],
                                 "mean": means[g], "sd": sds[g], "letter": letters.get(g, "")})
        lines.append("")
    return pd.DataFrame(summary_rows), pd.DataFrame(pair_rows), "\n".join(lines)
