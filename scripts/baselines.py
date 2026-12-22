"""The baseline "knows nothing": each group's average answer over the trained questions of the same type.

For a question of one part, the baseline is fitted on the true answers to the questions of the four other parts, the
locked parts among them: the same questions a model that holds that part out trains on. It sees nothing of the
question itself but its type.
  two options (support/oppose; an option of a tick-list): the group's mean share of the first option over the trained
      questions of the same type. Every new proposal gets the same answer.
  a scale: the group's mean share of each option over the trained scales with the same answer options; a scale whose
      options no trained scale has gets an equal split.
A question asked in several years counts once in every mean.

Writes <interim>/preds/baselines/knows_nothing.parquet for the questions of all five parts and prints the error
table for parts 0-2 (parts 3 and 4, the locked test, only with --unlock-test).

Usage: python scripts/baselines.py data/interim [--unlock-test]
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import evalkit as ek

interim = [a for a in sys.argv[1:] if a != "--unlock-test"][0]
items, truth = ek.load(interim, locked=True)     # all parts: what the baseline is fitted on
w = (1 / items.n_waves).to_numpy()
two = items.format.isin(["binary", "select_all"]).to_numpy()

# the truth as arrays: S[question-year, group] = share of the first option; D = the full distribution
row = {k: i for i, k in enumerate(zip(items.year, items["var"]))}
truth["i"] = [row[k] for k in zip(truth.year, truth["var"])]
cids = sorted(truth.cid.unique())
truth["j"] = truth.cid.map({c: j for j, c in enumerate(cids)})
S = np.full((len(items), len(cids)), np.nan)
S[truth.i, truth.j] = truth.p0
D = {(i, j): v for i, j, v in zip(truth.i, truth.j, truth[ek.P].values)}
POP = cids.index("all::all")


def wmean(v, weight):
    ok = ~np.isnan(v)
    return (v[ok] * weight[ok]).sum() / weight[ok].sum() if ok.any() else np.nan


def mean_distribution(rows, j, k):
    """Weighted mean distribution over the first k options of group j, over the question-years `rows` that have it."""
    vs = [D[(t, j)][:k] * w[t] for t in rows if (t, j) in D]
    return np.sum(vs, axis=0) / np.sum(vs) if vs else None


preds = []
for f in range(5):
    test, train = np.where(items.fold == f)[0], np.where(items.fold != f)[0]
    for i in test:
        cells = truth[truth.i == i]
        js, k = cells.j.values, int(items.n_opt[i])
        if two[i]:
            same = train[items.format.values[train] == items.format[i]]
            everyone = wmean(S[same, POP], w[same])
            first = np.nan_to_num(np.array([wmean(S[same, j], w[same]) for j in js]), nan=everyone)
            q = np.column_stack([first, 1 - first])
        else:
            same = train[items.opt_labels.values[train] == items.opt_labels[i]]
            everyone = mean_distribution(same, POP, k)
            base = np.tile(everyone, (len(js), 1)) if everyone is not None else np.full((len(js), k), 1 / k)
            means = [mean_distribution(same, j, k) for j in js]
            q = np.array([m if m is not None else b for m, b in zip(means, base)])
        out = cells[ek.KEYS].copy()
        for o in range(8):
            out[f"q{o}"] = q[:, o] if o < q.shape[1] else np.nan
        preds.append(out)

pred = pd.concat(preds, ignore_index=True)
folder = pathlib.Path(interim) / "preds" / "baselines"
folder.mkdir(parents=True, exist_ok=True)
pred.to_parquet(folder / "knows_nothing.parquet", index=False)
scored = truth if ek.UNLOCKED else truth[truth.fold.isin(ek.DEV_FOLDS)]
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"wrote {folder / 'knows_nothing.parquet'} ({len(pred)} rows). Scored: "
      + ("all five parts (--unlock-test)" if ek.UNLOCKED else "the development parts 0-2 (parts 3 and 4 are the locked test)") + "; error in points")
print(ek.wide([ek.summarise(scored, pred, "knows nothing")]).round(1).to_string())
