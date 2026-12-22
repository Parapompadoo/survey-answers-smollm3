"""One scoring harness for every predictor (the fine-tuned model, the base model, the baselines).

A prediction is a table with the columns year, var, scheme, group, q0..q7 (the share of each option, in questionnaire
order). The error is the total variation distance in percentage points, 50 * sum_k |p_k - q_k|. For two options that
is |p - q| * 100; for a scale it is the share of people put in the wrong box.

Kinds of group that are scored
  population      : all adults
  party           : Democrat / Republican / Independent
  party x ideology: cells of 4 party values x 6 ideology values with at least 100 respondents
  demographic     : single race, age, education, gender and region groups with at least 100 respondents

The locked test (parts 3 and 4 of the questions) is guarded here, for every script that scores: load() returns the
truth of the development parts only, and score() refuses a table that holds a question of the locked parts, unless the
script was started with --unlock-test. A script that needs the true answers of locked questions for another purpose
than scoring them (to fit a baseline on, as a model trains on them) asks for them with load(..., locked=True) and
must still leave them out of what it scores.
"""
import sys
import numpy as np, pandas as pd

DEV_FOLDS, LOCKED_FOLDS = (0, 1, 2), (3, 4)
UNLOCKED = "--unlock-test" in sys.argv      # the one switch that allows scoring parts 3 and 4

P = [f"p{j}" for j in range(8)]
Q = [f"q{j}" for j in range(8)]
KEYS = ["year", "var", "scheme", "group"]
CELLSETS = ["population", "party", "party x ideology", "demographic"]


def load(interim, locked=None):
    """Question table and truth table. The truth holds the development parts only, unless the script runs with
    --unlock-test or `locked` is True."""
    items = pd.read_csv(f"{interim}/items.csv").fillna("")
    cells = pd.read_parquet(f"{interim}/cells.parquet")
    s, g = cells.scheme, cells.group
    cellset = np.select(
        [s.eq("all"), s.eq("pid3") & g.isin(["Democrat", "Republican", "Independent"]), s.eq("pid3xideo5") & (cells.n >= 100),
         s.isin(["race5", "age4", "educ4", "region"]) & (cells.n >= 100), s.eq("gender") & g.isin(["Man", "Woman"])],
        ["population", "party", "party x ideology", "demographic", "demographic"], "")
    truth = cells[cellset != ""].assign(cellset=cellset[cellset != ""])
    truth = truth.merge(items[["year", "var", "format", "item_key", "cluster", "fold", "domain", "n_waves", "n_opt", "opt_labels"]], on=["year", "var"])
    pv = truth[P].fillna(0).values                   # the error a perfect model would still show: the truth is a sample
    truth["floor"] = 50 * (np.sqrt(2 / np.pi) * np.sqrt(pv * (1 - pv) / truth.neff.values[:, None])).sum(axis=1)
    truth["cid"] = truth.scheme + "::" + truth.group
    if not (UNLOCKED if locked is None else locked):
        truth = truth[truth.fold.isin(DEV_FOLDS)]
    return items, truth.reset_index(drop=True)


def score(truth, pred):
    """The truth merged with the predictions, one row per cell, with the error `tv` and the error on the difference
    between the group and all adults, `dev`."""
    m = truth.merge(pred[KEYS + Q], on=KEYS, how="inner")
    if not UNLOCKED and "fold" in m and m.fold.isin(LOCKED_FOLDS).any():
        raise SystemExit("Refusing to score questions of parts 3 and 4: they are the locked test, scored once after the "
                         "recipe was frozen (--unlock-test). Leave them out of the truth table that is scored.")
    p, q = m[P].fillna(0).values, m[Q].fillna(0).values
    m["tv"] = 50 * np.abs(p - q).sum(axis=1)
    pop = m[m.cellset == "population"].set_index(["year", "var"])
    ix = pd.MultiIndex.from_frame(m[["year", "var"]])
    p0, q0 = pop[P].fillna(0).reindex(ix).values, pop[Q].fillna(0).reindex(ix).values
    m["dev"] = 50 * np.abs((q - q0) - (p - p0)).sum(axis=1)
    return m


def gaps(m):
    """Democrats minus Republicans on the first option, true and predicted, per question-year (two options only)."""
    d = m[(m.scheme == "pid3") & (m.n_opt == 2)].pivot_table(index=["year", "var", "format", "cluster", "n_waves"], columns="group", values=["p0", "q0"])
    if d.empty:                              # no two-option question among those scored
        return pd.DataFrame(columns=["year", "var", "format", "cluster", "n_waves", "true", "pred", "gap_err", "sign_ok"])
    g = pd.DataFrame({"true": d[("p0", "Democrat")] - d[("p0", "Republican")], "pred": d[("q0", "Democrat")] - d[("q0", "Republican")]}).reset_index()
    g["gap_err"] = 100 * (g.pred - g.true).abs()
    g["sign_ok"] = np.where(g.true.abs() > .05, (np.sign(g.pred) == np.sign(g.true)) * 1.0, np.nan)
    return g


def _boot(df, col, rng, B=500):
    """Mean in which a question asked in several years counts once, with a 90% interval from resampling grids."""
    df = df.dropna(subset=[col])
    if df.empty:
        return np.nan, np.nan, np.nan
    w = 1 / df.n_waves
    by = pd.DataFrame({"s": df[col] * w, "w": w, "c": df.cluster}).groupby("c")[["s", "w"]].sum().values
    est = by[:, 0].sum() / by[:, 1].sum()
    idx = rng.integers(0, len(by), (B, len(by)))
    bs = by[idx, 0].sum(axis=1) / by[idx, 1].sum(axis=1)
    return est, np.quantile(bs, .05), np.quantile(bs, .95)


def summarise(truth, pred, name="", seed=0):
    """One row per (question type, kind of group): the error, its 90% interval, the group-difference error, the floor."""
    rng = np.random.default_rng(seed)
    m = score(truth, pred)
    per = m.groupby(["year", "var", "item_key", "format", "cluster", "n_waves", "cellset"])[["tv", "dev", "floor"]].mean().reset_index()
    rows = []
    for (f, c), d in per.groupby(["format", "cellset"]):
        tv = _boot(d, "tv", rng)
        rows.append(dict(model=name, format=f, cellset=c, tv=tv[0], lo=tv[1], hi=tv[2], dev=_boot(d, "dev", rng)[0], floor=_boot(d, "floor", rng)[0],
                         items=d.item_key.nunique(), clusters=d.cluster.nunique()))
    g = gaps(m)
    for f, d in g.groupby("format"):
        rows.append(dict(model=name, format=f, cellset="gap", tv=_boot(d, "gap_err", rng)[0], dev=_boot(d, "sign_ok", rng)[0], clusters=d.cluster.nunique()))
    return pd.DataFrame(rows)


def wide(summaries, value="tv"):
    """Predictors as rows, (question type, kind of group) as columns."""
    s = pd.concat(summaries)
    t = s[s.cellset != "gap"].pivot_table(index="model", columns=["format", "cellset"], values=value, sort=False)
    t = t.reindex(columns=[(f, c) for f in ("binary", "select_all", "ordinal") for c in CELLSETS if (f, c) in t.columns])
    g = s[s.cellset == "gap"].pivot_table(index="model", columns="format", values=["tv", "dev"], sort=False)
    for f in ("binary", "select_all"):
        if ("tv", f) in g:
            t[(f, "gap err")] = g[("tv", f)]
        if ("dev", f) in g:                      # absent when no scored question of this type has a clear party gap
            t[(f, "sign ok")] = 100 * g[("dev", f)]
    return t
