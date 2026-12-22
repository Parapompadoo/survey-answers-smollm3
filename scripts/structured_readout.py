"""The baseline "base model plus a fitted correction": no fine-tuning, a few straight lines fitted on other questions.

Two quantities are read from the untrained model's raw answers (probe_lm.py) for every two-option question, and each
is corrected by a line fitted on the questions of the four other parts, as a model trains on them:
  level      : logit of the share for all adults      <- the model's answer for all adults (and, if given, a direct question)
  party gap  : logit(Democrats) - logit(Republicans)  <- the model's answers for the parties (and, if given, a direct question)
The three parties are then rebuilt from (level, gap) by how the real parties relate to them in the fitting questions.
It answers for all adults and the three parties only, on two-option questions.

Usage: python scripts/structured_readout.py data/interim <model name> [model name of probe_direct.py]
  <model name> is the file <interim>/preds/zeroshot/<model name>.parquet written by probe_lm.py
Writes <interim>/preds/baselines/<model name>[_direct]_corrected.parquet for all five parts; the table printed scores
the development parts only (score any part with two_errors.py).
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import evalkit as ek

interim, name = sys.argv[1], sys.argv[2]
direct = sys.argv[3] if len(sys.argv) > 3 else None
items, truth = ek.load(interim, locked=True)     # fitted on the other parts, as a model trains on them; scored on development parts only
lg = lambda p: np.log(np.clip(p, .005, .995) / (1 - np.clip(p, .005, .995)))
sig = lambda x: 1 / (1 + np.exp(-x))
t = truth[(truth.n_opt == 2) & truth.cellset.isin(["population", "party"])]
m = t.merge(pd.read_parquet(f"{interim}/preds/zeroshot/{name}.parquet"), on=ek.KEYS)
d = m.pivot_table(index=["year", "var", "format", "fold", "n_waves"], columns="cid", values=["p0", "q0"]).reset_index()
o = pd.DataFrame({"year": d.year, "var": d["var"], "sa": d.format.eq("select_all") * 1.0, "fold": d.fold, "w": 1 / d.n_waves,
                  "lev": lg(d[("p0", "all::all")]), "gap": lg(d[("p0", "pid3::Democrat")]) - lg(d[("p0", "pid3::Republican")]),
                  "rlev": lg(d[("q0", "all::all")]), "rgap": lg(d[("q0", "pid3::Democrat")]) - lg(d[("q0", "pid3::Republican")])})
for g in ("Democrat", "Republican", "Independent"):
    o[g] = lg(d[("p0", f"pid3::{g}")]) - o.lev                              # true group offset from the population logit
fl, fg = ["rlev"], ["rgap"]
if direct:
    dd = pd.read_csv(f"{interim}/direct_{direct}.csv")
    o = o.merge(dd[["year", "var", "dir_score", "lev_score"]], on=["year", "var"]); o["dgap"], o["dlev"] = lg(o.dir_score), lg(o.lev_score)
    fl, fg = ["rlev", "dlev"], ["rgap", "dgap"]


def fit(X, y, w):
    return np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]


rows = []
for f in range(5):
    tr, te = (o.fold != f).values, (o.fold == f).values
    D = lambda cols, r: np.column_stack([np.ones(r.sum()), o.sa[r]] + [o[c][r] for c in cols])
    lev = D(fl, te) @ fit(D(fl, tr), o.lev[tr].values, o.w[tr].values)
    gap = D(fg, te) @ fit(D(fg, tr), o.gap[tr].values, o.w[tr].values)
    cell = {"all::all": lev}
    for g in ("Democrat", "Republican", "Independent"):                  # how each group's offset follows the TRUE gap, learned on training questions
        c = fit(np.column_stack([np.ones(tr.sum()), o.sa[tr], o.gap[tr]]), o[g][tr].values, o.w[tr].values)
        cell[f"pid3::{g}"] = lev + c[0] + c[1] * o.sa[te].values + c[2] * gap
    for cid, v in cell.items():
        s, g = cid.split("::")
        rows.append(pd.DataFrame({"year": o.year[te].values, "var": o["var"][te].values, "scheme": s, "group": g, "q0": sig(v), "q1": 1 - sig(v)}))
pred = pd.concat(rows, ignore_index=True)
for j in range(2, 8):
    pred[f"q{j}"] = np.nan
tag = name + ("_direct" if direct else "") + "_corrected"
folder = pathlib.Path(interim) / "preds" / "baselines"
folder.mkdir(parents=True, exist_ok=True)
pred.to_parquet(folder / f"{tag}.parquet", index=False)
pd.set_option("display.width", 250)
print(f"wrote {folder / (tag + '.parquet')}; development parts only (parts 3 and 4 are the locked test: predicted, not scored here), error in points:")
print(ek.wide([ek.summarise(truth[truth.fold.isin([0, 1, 2])], pred, tag)]).round(1).to_string())
