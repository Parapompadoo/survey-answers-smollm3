"""Question inventory: one row per coded variable per survey year, with its wording, answer options, the share of
respondents who answered and the weighted share of each option.

Reads <interim>/codebook_<year>.json (scripts/build_codebook.py) and <interim>/ces<year>.parquet; writes
<interim>/inventory.csv, from which scripts/build_items.py picks the attitude questions.

Usage: python scripts/inventory.py <interim folder>      e.g. python scripts/inventory.py data/interim
"""
import json, sys
import pandas as pd

interim = sys.argv[1]
rows = []
for y in (2022, 2023, 2024):
    book = json.load(open(f"{interim}/codebook_{y}.json"))
    df = pd.read_parquet(f"{interim}/ces{y}.parquet")
    for var, b in book.items():
        if not b["options"] or var not in df or not pd.api.types.is_numeric_dtype(df[var]):
            continue
        codes = sorted(int(c) for c in b["options"])
        w = df["commonpostweight"] if (b["section"] == "post" and "commonpostweight" in df) else df["commonweight"]
        valid = df[var].isin(codes) & w.notna()
        if valid.sum() == 0:
            continue
        sh = (w[valid].groupby(df.loc[valid, var].astype(int)).sum() / w[valid].sum()).reindex(codes).fillna(0)
        text = " ".join([b["stem"], b["item"], b["stata_label"]])
        rows.append(dict(year=y, var=var, parent=b["parent"] or var, section=b["section"], qtype=b["qtype"],
                         stata_label=b["stata_label"], stem=b["stem"], item=b["item"], cond=b["cond"],
                         n_opt=len(codes), options=" | ".join(f"{c}={b['options'][str(c)]}" for c in codes),
                         n_valid=int(valid.sum()), frac_valid=round(valid.mean(), 3), piped="$" in text,
                         shares=" ".join(f"{s:.2f}" for s in sh)))
inv = pd.DataFrame(rows)
inv.to_csv(f"{interim}/inventory.csv", index=False)
print(inv.groupby("year").size())
