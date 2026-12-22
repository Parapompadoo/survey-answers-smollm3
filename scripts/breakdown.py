"""Two closer looks at prediction files, beside the averages of two_errors.py. Support/oppose questions only.

  1. every single group (each party, race, age band, education level, gender, region, party x ideology cell):
       error         the plain error for the group, in points
       who error     the error left once the question's answer for all adults is set to the truth
       no pattern    the error of giving the group the true answer for all adults: how far the group differs from everyone
       mean miss     predicted minus true share of the first option, averaged with its sign (is the group too high or too low?)
     shown for the first label, with the plain error of every other label beside it
  2. the answer for all adults, for every label: its error, its mean beside the true mean, and how far it follows the
     truth from question to question (rank correlation; points the answer moves per 10 points of truth; share of pairs
     of questions put in the right order; the lowest and the highest answer)

A question asked in several years counts once. With several labels only the questions every label predicts are used.

Usage: python scripts/breakdown.py data/interim [--unlock-test] <label>=<files> [<label>=<files> ...]
  <files> as in two_errors.py: a,b are the two option orders of one run (averaged); a+b joins runs of different parts
Parts 3 and 4 of the questions are scored only with --unlock-test.
"""
import itertools, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy.stats import spearmanr
import evalkit as ek
from two_errors import read, level_set_to_truth

KINDS = ["all", "pid3", "race5", "age4", "educ4", "gender", "region", "pid3xideo5"]      # the order the groups are printed in
IDEOLOGY = {"1": "very liberal", "2": "liberal", "3": "moderate", "4": "conservative", "5": "very conservative", "6": "not sure"}


def by_group(truth, pred):
    """One row per scored group: questions, respondents, true mean, error, who error, no pattern, mean miss, worst question."""
    m = ek.score(truth, pred)
    p = m[ek.P].fillna(0).to_numpy()
    m["who"] = 50 * np.abs(p - np.nan_to_num(level_set_to_truth(m))).sum(1)
    everyone = m[m.cellset == "population"].set_index(["year", "var"])[ek.P]
    same = everyone.reindex(pd.MultiIndex.from_frame(m[["year", "var"]])).fillna(0).to_numpy()
    m["no_pattern"] = 50 * np.abs(p - same).sum(1)
    m["true"], m["miss"] = 100 * m.p0, 100 * (m.q0 - m.p0)
    per = m.groupby(["scheme", "group", "item_key"])[["tv", "who", "no_pattern", "true", "miss", "n"]].mean()      # a question at its mean over its years
    return per.groupby(["scheme", "group"]).agg(questions=("tv", "size"), respondents=("n", "mean"), true_mean=("true", "mean"), error=("tv", "mean"),
                                                who_error=("who", "mean"), no_pattern=("no_pattern", "mean"), mean_miss=("miss", "mean"), worst_question=("tv", "max"))


def all_adults(truth, pred):
    """How the answer for all adults follows the truth from question to question."""
    m = truth[truth.cellset == "population"].merge(pred[ek.KEYS + ek.Q], on=ek.KEYS)
    q = 100 * m.groupby("item_key")[["p0", "q0"]].mean()
    true, said = q.p0.to_numpy(), q.q0.to_numpy()
    pairs = [(a, b) for a, b in itertools.combinations(range(len(q)), 2) if true[a] != true[b]]
    return {"questions": len(q), "error": np.abs(true - said).mean(), "true mean": true.mean(), "mean answer": said.mean(),
            "rank correlation with the truth": spearmanr(true, said)[0], "points of answer per 10 points of truth": 10 * np.polyfit(true, said, 1)[0],
            "pairs of questions in the right order %": 100 * np.mean([np.sign(true[a] - true[b]) == np.sign(said[a] - said[b]) for a, b in pairs]),
            "lowest answer": said.min(), "highest answer": said.max(), "lowest truth": true.min(), "highest truth": true.max()}


def main():
    args = [a for a in sys.argv[1:] if a != "--unlock-test"]
    sets = [a.split("=", 1) for a in args[1:]]
    if len(args) < 2 or any(len(s) != 2 for s in sets):
        sys.exit(__doc__)
    _, truth = ek.load(args[0])
    truth = truth[truth.format == "binary"]
    preds = {label: pd.concat([read(f) for f in files.split("+")]).drop_duplicates(ek.KEYS) for label, files in sets}
    for pred in preds.values():                                      # only the questions every label predicts
        truth = truth.merge(pred[["year", "var"]].drop_duplicates())
    if truth.empty:
        sys.exit("No support/oppose question is predicted under every label and may be scored here (the locked parts 3 and 4 need --unlock-test).")
    first = sets[0][0]
    table = by_group(truth, preds[first]).rename(columns={"error": f"error: {first}"})
    for label in list(preds)[1:]:
        table[f"error: {label}"] = by_group(truth, preds[label]).error
    table = table.reset_index()
    table["kind"] = table.scheme.map(KINDS.index)
    table = table.sort_values(["kind", "true_mean"], ascending=[True, False])
    table["group"] = [g if s != "pid3xideo5" else f"{g.split(' | ')[0]} / {IDEOLOGY[g.split(' | ')[1]]}" for s, g in zip(table.scheme, table.group)]
    errors = [c for c in table.columns if c.startswith("error: ")]
    table = table[["scheme", "group", "questions", "respondents", "true_mean"] + errors + ["who_error", "no_pattern", "mean_miss", "worst_question"]]
    pd.set_option("display.width", 320); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 40)
    print(f"{truth.item_key.nunique()} support/oppose questions; error in points. who error, no pattern, mean miss and worst question are for '{first}'.\n")
    print(table.round({"respondents": 0}).round(1).to_string(index=False))
    print("\nThe answer for all adults")
    print(pd.DataFrame({label: all_adults(truth, pred) for label, pred in preds.items()}).round(2).to_string())


if __name__ == "__main__":
    main()
