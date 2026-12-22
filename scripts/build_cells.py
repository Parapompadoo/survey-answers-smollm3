"""Build the truth table: weighted answer distribution of every item in every group ("cell").

Output: <interim>/cells.parquet, one row per (year, var, scheme, group) with
  n (respondents), neff (Kish effective sample), p0..p7 (weighted share of each option, in the order of opt_codes).
Pre-election items use commonweight, post-election items commonpostweight.
Usage: python scripts/build_cells.py data/interim
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd
from attitudes import recode_respondents

interim = sys.argv[1]
items = pd.read_csv(f"{interim}/items.csv")
SCHEMES = {"all": [], "pid3": ["pid3"], "ideo5": ["ideo5"], "pid3xideo5": ["pid3", "ideo5"], "race5": ["race5"], "age4": ["age4"],
           "educ4": ["educ4"], "gender": ["gender"], "region": ["region"], "bornagain": ["bornagain"], "income4": ["income4"],
           "urban": ["urban"]}
out = []
for year, its in items.groupby("year"):
    df = pd.read_parquet(f"{interim}/ces{year}.parquet")
    R = recode_respondents(df, year)
    groups = {s: (R[k].astype(str).agg(" | ".join, axis=1) if k else pd.Series("all", index=R.index)) for s, k in SCHEMES.items()}
    for it in its.itertuples():
        codes = [int(c) for c in it.opt_codes.split()]
        y = df[it.var].where(df[it.var].isin(codes))
        w = (df["commonpostweight"] if it.wave_part == "post" and "commonpostweight" in df else df["commonweight"]).where(y.notna())
        ind = pd.DataFrame({f"p{j}": (y == c) * w for j, c in enumerate(codes)})
        for s, g in groups.items():
            tot = w.groupby(g).sum()
            t = ind.groupby(g).sum().div(tot, axis=0)
            t["n"] = y.notna().groupby(g).sum(); t["neff"] = tot ** 2 / (w ** 2).groupby(g).sum()
            t = t[t.n > 0].reset_index(names="group")
            t.insert(0, "scheme", s); t.insert(0, "var", it.var); t.insert(0, "year", year)
            out.append(t)
cells = pd.concat(out, ignore_index=True)
cells = cells[["year", "var", "scheme", "group", "n", "neff"] + [f"p{j}" for j in range(8)]]
cells.to_parquet(f"{interim}/cells.parquet", index=False)
print(len(cells), "cells;", cells.groupby("scheme").size().to_dict())
print(cells[cells.scheme == "all"].merge(items[["year", "var", "format"]]).groupby("format")[["p0", "p1"]].mean().round(3))
