"""The errors of the results table, for any number of prediction files side by side.

  all adults       : error of the answer for all adults, in points
  as predicted     : the plain error on the groups of a kind (parties; party x ideology; demographic groups)
  who error        : the error left on those groups once each question's answer for all adults is set to the truth:
                     every group's prediction is moved by the same shift on the logit scale, the one that takes the
                     predicted answer for all adults to the true one. It says whether the model knows who differs from
                     whom. Scales: the same with one shift per option on the log scale.
  same answer for every group : the error of giving every group the true answer for all adults (knowing how popular
                     and nothing about who)
  side right       : of the questions with a clear party gap (over 5 points), the share with the right party on top

One column per label and one table per question type; a question asked in several years counts once. With several
labels only the questions every label predicts are scored, so the columns can be compared.

Usage: python scripts/two_errors.py data/interim [--unlock-test] <label>=<file>[,<file>][+<file>[,<file>]...] [...]
  a,b   two files joined by a comma are the two option orders of one run: they are averaged cell by cell, which is
        the answer that ships
  a+b   a plus joins runs that held out different parts of the questions
  e.g. the three development parts, each in both option orders:
       tuned=f0.parquet,f0_reversed.parquet+f1.parquet,f1_reversed.parquet+f2.parquet,f2_reversed.parquet
Parts 3 and 4 of the questions are scored only with --unlock-test.
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import evalkit as ek

P, Q = ek.P, ek.Q
GROUP_SETS = ["party", "party x ideology", "demographic"]


def read(files):
    """One prediction table from "a.parquet,b.parquet": the mean of the two tables, cell by cell."""
    tables = [pd.read_parquet(f).drop_duplicates(ek.KEYS)[ek.KEYS + Q] for f in files.split(",")]
    if len(tables) == 1:
        return tables[0]
    assert len(tables) == 2, "a comma joins the two option orders of one run"
    m = tables[0].merge(tables[1], on=ek.KEYS, suffixes=("", "_b"))
    m[Q] = (m[Q].to_numpy(float) + m[[q + "_b" for q in Q]].to_numpy(float)) / 2
    return m[ek.KEYS + Q]


def level_set_to_truth(m):
    """Predictions of every cell moved by one shift per option (log scale) so that the cell "all adults" equals the truth."""
    pop = m[m.cellset == "population"].set_index(["year", "var"])
    ix = pd.MultiIndex.from_frame(m[["year", "var"]])
    p0, q0 = pop[P].reindex(ix).to_numpy(float), pop[Q].reindex(ix).to_numpy(float)
    moved = m[Q].to_numpy(float) * np.clip(p0, 1e-4, None) / np.clip(q0, 1e-4, None)
    return moved / np.nansum(moved, axis=1, keepdims=True)


def two_errors(truth, pred, label):
    m = ek.score(truth, pred)
    p = m[P].fillna(0).to_numpy()
    m["who"] = 50 * np.abs(p - np.nan_to_num(level_set_to_truth(m))).sum(1)
    pop = m[m.cellset == "population"].set_index(["year", "var"])[P]
    same = pop.reindex(pd.MultiIndex.from_frame(m[["year", "var"]])).fillna(0).to_numpy()
    m["same"] = 50 * np.abs(p - same).sum(1)                              # the true answer for all adults given to every group
    per = m.groupby(["format", "item_key", "cellset"])[["tv", "who", "same"]].mean().groupby(["format", "cellset"]).mean()
    g = ek.gaps(m).assign(w=lambda d: 1 / d.n_waves)
    rows = []
    for f in per.index.get_level_values("format").unique():
        row = {"run": label, "type": f, "questions": m[m.format == f].item_key.nunique(), "all adults": per.tv.get((f, "population"))}
        for c in GROUP_SETS:
            if (f, c) in per.index:
                row.update({f"{c}: as predicted": per.tv[(f, c)], f"{c}: who error": per.who[(f, c)], f"{c}: same answer for every group": per.same[(f, c)]})
        d = g[(g.format == f) & g.sign_ok.notna()]
        if len(d):
            row["side right %"] = 100 * np.average(d.sign_ok, weights=d.w)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = [a for a in sys.argv[1:] if a != "--unlock-test"]
    if len(args) < 2:
        sys.exit(__doc__)
    interim, sets = args[0], [a.split("=", 1) for a in args[1:]]
    if any(len(s) != 2 for s in sets):
        sys.exit("Every argument after the data folder is label=file[,file][+file[,file]...]")
    _, truth = ek.load(interim)
    preds = {label: pd.concat([read(f) for f in files.split("+")]).drop_duplicates(ek.KEYS) for label, files in sets}
    common = None
    for pr in preds.values():
        qy = pr[["year", "var"]].drop_duplicates()
        common = qy if common is None else common.merge(qy)
    truth = truth.merge(common)
    if truth.empty:
        sys.exit("No question is predicted under every label and may be scored here (questions of the locked parts 3 and 4 need --unlock-test).")
    out = pd.concat([two_errors(truth, pr, label) for label, pr in preds.items()])
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
    print(f"{truth.item_key.nunique()} questions ({len(truth[['year', 'var']].drop_duplicates())} question-years) scored for every label; error in points")
    for f, d in out.groupby("type", sort=False):
        d = d.drop(columns="type").dropna(axis=1, how="all").set_index("run")
        print(f"\n{f} ({int(d.questions.iloc[0])} questions)")
        print(d.drop(columns="questions").round(1).T.to_string())


if __name__ == "__main__":
    main()
