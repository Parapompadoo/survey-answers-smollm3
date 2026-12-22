"""Score a run of train.py on the questions it did not train on, the way predict.py answers.

1,000 built people for all adults (drawn from the fitted population table, at least 30 per party x ideology cell)
answer every held-out question; their probabilities are added up, with weights, into every group that is scored
(all adults, parties, party x ideology, race, age, education, gender, region). The predictions are written to
<interim>/preds/finetuned/<run name>[_reversed]_a<people>.parquet and scored against the weighted CES shares
(evalkit.py): the error table is printed and saved in <run>/eval_summary[...].json.

One call asks the questions in one option order. The answer that ships is the mean of both orders, so a run is
scored with two calls and one line of two_errors.py:
  python scripts/evaluate.py data/interim runs/core_f3 --unlock-test
  python scripts/evaluate.py data/interim runs/core_f3 --reverse-options --unlock-test
  python scripts/two_errors.py data/interim --unlock-test fine-tuned=data/interim/preds/finetuned/core_f3_a1000.parquet,data/interim/preds/finetuned/core_f3_reversed_a1000.parquet

Parts 3 and 4 of the questions are the locked test and are scored only with --unlock-test. For a run with a year
held out, the questions of that year in parts 3 and 4 are left out unless --unlock-test is given.
A quick look: --limit-questions 8 --agents 40.
"""
import argparse, json, pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import etlib as E
import evalkit as ek

EVAL_SEED = 0
SCHEMES = {"all": [], "pid3": ["pid3"], "pid3xideo5": ["pid3", "ideo5"], "race5": ["race5"], "age4": ["age4"],
           "educ4": ["educ4"], "gender": ["gender"], "region": ["region"]}       # the groups, named as in build_cells.py


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("interim", help="data folder with items.csv, cells.parquet and population.npz (built on first use)")
    ap.add_argument("run", help="run folder written by train.py")
    ap.add_argument("--agents", type=int, default=1000, help="built people (default 1000)")
    ap.add_argument("--reverse-options", action="store_true", help="show the options in reverse order")
    ap.add_argument("--limit-questions", type=int, help="score only this many held-out questions (a fixed sample)")
    ap.add_argument("--unlock-test", action="store_true", help="allow scoring the locked parts 3 and 4")
    return ap.parse_args()


def group_predictions(items, agents, probs, positions):
    """Weighted mean of the built people's probabilities in every group of SCHEMES, for every question:
    one row per (year, var, scheme, group) with q0..q7. `probs` is (questions, people, 8)."""
    weight, rows = agents.weight.to_numpy(), []
    keys = {s: (agents[a].agg(" | ".join, axis=1) if a else pd.Series("all", index=agents.index)) for s, a in SCHEMES.items()}
    for p, pos in zip(probs, positions):
        for scheme, key in keys.items():
            for group, members in key.groupby(key).indices.items():
                q = weight[members] @ p[members] / weight[members].sum()
                rows.append({"year": items.year[pos], "var": items["var"][pos], "scheme": scheme, "group": group, **dict(zip(ek.Q, q))})
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    run = pathlib.Path(args.run)
    config = json.loads((run / "config.json").read_text())
    fold, year_out = config.get("heldout_fold"), config.get("heldout_year")
    if fold is None and year_out is None:
        sys.exit("This run was trained on every question (--final): it has no held-out question to score.")
    if fold in E.LOCKED_FOLDS and not args.unlock_test:
        sys.exit(f"Refusing to score part {fold}: parts 3 and 4 are the locked test, scored once after the recipe was "
                 f"frozen. Rerun with --unlock-test to score it deliberately.")
    name = run.name + "_reversed" * args.reverse_options + f"_a{args.agents}"

    items = E.load_items(args.interim)
    held = items[(items.year == year_out) if year_out is not None else (items.fold == fold)]
    if year_out is not None and not args.unlock_test:                # a year holds questions of every part: the locked ones wait
        held = held[held.fold.isin(E.DEV_FOLDS)]
    if args.limit_questions:
        keys = np.random.default_rng([EVAL_SEED, 0]).permutation(sorted(set(held.item_key)))[:args.limit_questions]
        held = held[held.item_key.isin(keys)]
    print(f"run {run.name}: {'year ' + str(year_out) if year_out is not None else 'part ' + str(fold)} held out, "
          f"{held.item_key.nunique()} questions ({len(held)} question-years), options {'reversed' if args.reverse_options else 'as given'}")
    model, tok = E.load_model(config["model"], adapter=run)

    agents = E.load_population(args.interim).draw({}, n=args.agents, strata=("pid3", "ideo5"), min_per_stratum=30)
    persons = agents[E.ATTRS].to_dict("records")
    probs, started = [], time.time()
    for k, pos in enumerate(held.index, 1):                          # every built person answers every question
        probs.append(E.predict(model, tok, persons, [items.loc[pos].to_dict()] * len(persons), args.reverse_options))
        if k % 10 == 0 or k == len(held):
            print(f"  {k}/{len(held)} question-years, {k * len(persons) / (time.time() - started):.1f} prompts/s", flush=True)
    pred = group_predictions(items, agents, probs, held.index)
    out = pathlib.Path(args.interim) / "preds" / "finetuned"
    out.mkdir(parents=True, exist_ok=True)
    pred.to_parquet(out / f"{name}.parquet", index=False)

    _, truth = ek.load(args.interim)
    scores = ek.summarise(truth.merge(pred[["year", "var"]].drop_duplicates()), pred, name)
    print(f"\n{len(agents)} built people x {len(held)} question-years; error in points, by question type and kind of group "
          f"(predictions in {out / name}.parquet)")
    print(ek.wide([scores]).round(1).to_string())
    summary = {"run": run.name, "heldout_fold": fold, "heldout_year": year_out, "reversed": args.reverse_options,
               "agents": len(agents), "question_years": len(held), "scores": json.loads(scores.to_json(orient="records"))}
    (run / f"eval_summary{name[len(run.name):]}.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
