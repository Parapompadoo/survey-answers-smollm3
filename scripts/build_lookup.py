"""Two small tables that scripts/predict.py reads at use, so that it needs no CES file.

  <interim>/lookup.parquet   What CES found for every question the final model trains on (every question of items.csv,
                             all five parts, and the ten proposals with a dollar amount of items_dollar.csv): per wording
                             and year, the weighted share of each option for everyone and for each scored group
                             (parties; party x ideology, race, age, education and region groups of at least 100
                             respondents; men and women), with the number of respondents. predict.py matches a request's
                             wording against it: a repeated wording gets the real figure shown beside the model's answer.
                             Columns: wording (stem and item, lower case, letters and digits only, in full: the project's
                             question key is cut at 70 letters and merges two pairs of different wordings), options (the
                             same for the option names), stem, grid (the question is a row of a grid or an option of a
                             list), family (rows that are the same question: the same item text and options, whatever
                             the lead-in), twin (the same proposal in other words, marked by hand: TWINS below; never found by
                             similarity), opt_labels, format, source, fold, year, var, scheme, group, n, p0..p7.
  <interim>/makeup.json      For CES fields the model is never shown (union membership, a gun in the household, the 2020
                             vote, ...): the make-up of each of their groups on the ten attributes and on party x
                             ideology, the three years pooled with each year counting the same (as in the population
                             model). predict.py builds such a population by re-weighting built people to this make-up.
                             A group is kept when it has at least 300 respondents in one year.

Reading the true answers of every part for this table is a mechanical look-up, like the truth table itself; nothing is
scored here. Usage: python scripts/build_lookup.py data/interim
"""
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import etlib as E, evalkit as ek
from attitudes import norm_text

P = ek.P
SCHEMES = {"all": [], "pid3": ["pid3"], "pid3xideo5": ["pid3", "ideo5"], "race5": ["race5"], "age4": ["age4"],
           "educ4": ["educ4"], "gender": ["gender"], "region": ["region"]}       # the groups predict.py reports
SCORED = ["population", "party", "party x ideology", "demographic"]              # evalkit's cell sets among them
MIN_GROUP = 300
FIELDS = {      # CES variable: (name in a request, other accepted names, {raw code: short label} where the CES label is long)
    "union": ("Union member", ["union membership", "labor union"], {1: "Current member", 2: "Former member", 3: "Never a member"}),
    "gunown": ("Gun in the household", ["gun ownership", "gun owner"],
               {1: "Owns a gun", 2: "Someone else in the household owns a gun", 3: "No gun in the household"}),
    "presvote20post": ("Vote for President in 2020", ["vote20", "2020 vote"], {6: "Did not vote"}),
    "pid7": ("Party, in seven steps", ["seven-step party"], {}),
    "religpew": ("Religion", [], {}),
    "pew_religimp": ("Importance of religion", [], {}),
    "pew_churatd": ("Religious attendance", ["church attendance"], {}),
    "newsint": ("Interest in the news", ["news interest", "political interest"], {}),
    "sexuality": ("Sexuality", ["sexual orientation"], {}),
    "employ": ("Employment", ["employment status"], {}),
    "ownhome": ("Home ownership", ["owns or rents home"], {}),
    "marstat": ("Marital status", [], {}),
    "immstat": ("Immigration background", [],
                {1: "Immigrant, naturalized citizen", 2: "Immigrant, not a citizen", 3: "Born in the USA, a parent is an immigrant",
                 4: "Born in the USA, a grandparent was an immigrant", 5: "Family in the USA for three generations or more"}),
    "investor": ("Owns stocks", ["stock ownership"], {}),
    "child18": ("Children under 18 in the household", ["children under 18"], {}),
}
NOT_A_GROUP = ("skipped", "not asked")
# The same proposal asked in other words in another year, marked by reading the question list (development parts only).
# Two questions on renewable electricity are related but not the same proposal (one names a cost), so they are not here.
TWINS = ("abortion as a matter of choice", "provide arms to", "send food, medicine", "send military support staff", "negotiate a peace accord",
         "increase fossil fuel production")


def cells_of(items, people, answers):
    """The truth table of build_cells.py for further questions, from the people table: one row per question, year and
    group of SCHEMES with n and the weighted share of each option (p0..p7)."""
    out = []
    by_year = {y: g.reset_index(drop=True) for y, g in people.groupby("year")}
    for it in items.to_dict("records"):
        ppl, ans = by_year[it["year"]], answers[(it["year"], it["var"])]
        w = np.where(ans >= 0, E.answer_weights(ppl, it), 0.0)
        chose = pd.DataFrame({P[j]: (ans == j) * w for j in range(it["n_opt"])})
        for scheme, attrs in SCHEMES.items():
            group = ppl[attrs].agg(" | ".join, axis=1) if attrs else pd.Series("all", index=ppl.index)
            t = chose.groupby(group).sum().div(pd.Series(w).groupby(group).sum(), axis=0)
            t["n"] = pd.Series(ans >= 0).groupby(group).sum()
            t = t[t.n > 0].reset_index(names="group")
            out.append(t.assign(year=it["year"], var=it["var"], scheme=scheme))
    return pd.concat(out, ignore_index=True).reindex(columns=["year", "var", "scheme", "group", "n"] + P)


def scored(cells):
    """The rows of a cell table that evaluation scores (evalkit.load): everyone, the three parties, men and women, and
    the party x ideology, race, age, education and region groups with at least 100 respondents."""
    s, g = cells.scheme, cells.group
    return cells[s.eq("all") | (s.eq("pid3") & g.isin(["Democrat", "Republican", "Independent"])) | (s.eq("gender") & g.isin(["Man", "Woman"]))
                 | (s.isin(["pid3xideo5", "race5", "age4", "educ4", "region"]) & (cells.n >= 100))]


def build_lookup(interim):
    """lookup.parquet: the real CES figures of every trained question, with the columns that say which rows are the
    same question."""
    items, truth = ek.load(interim, locked=True)        # every part: read as a look-up table, nothing is scored
    truth = truth[truth.cellset.isin(SCORED)]
    people = E.load_people(interim)
    check = items.groupby("format").head(3)             # the people table must give the same figures as the cell file
    mine = scored(cells_of(check, people, E.load_answers(interim, check))).merge(truth, on=ek.KEYS, suffixes=("", "_t"))
    assert len(mine) > 300 and (mine.n == mine.n_t).all(), "cells_of does not reproduce the cell file"
    assert np.nanmax(np.abs(mine[P].to_numpy(float) - mine[[p + "_t" for p in P]].to_numpy(float))) < 1e-9
    dollar = pd.read_csv(f"{interim}/items_dollar.csv").fillna("")
    cells = pd.concat([truth[ek.KEYS + ["n"] + P], scored(cells_of(dollar, people, E.load_answers(interim, dollar)))], ignore_index=True)
    q = pd.concat([items.assign(source="items"), dollar.assign(source="dollar")], ignore_index=True)
    text = q["item"].where(q["item"] != "", q.stem)
    q["wording"] = [norm_text(f"{s} {i}") for s, i in zip(q.stem, q["item"])]
    q["options"] = [" | ".join(norm_text(o) for o in labels.split(" | ")) for labels in q.opt_labels]
    q["stem"], q["grid"] = q.stem.map(norm_text), q["item"] != ""
    q["family"] = q.item_key + " || " + text.map(norm_text) + " || " + q.options
    q["twin"] = ""
    for phrase in TWINS:                                 # development questions only
        same = text.str.lower().str.contains(phrase, regex=False) & q.fold.isin(E.DEV_FOLDS)
        assert q[same].family.nunique() > 1 and q[same].options.nunique() == 1, phrase
        q.loc[same, "twin"] = phrase
    out = q[["wording", "options", "stem", "grid", "family", "twin", "opt_labels", "format", "source", "fold", "year", "var"]].merge(cells, on=["year", "var"])
    assert out[["year", "var"]].drop_duplicates().shape[0] == len(q), "a question has no figures"
    out.to_parquet(f"{interim}/lookup.parquet", index=False)
    per = q.groupby("wording").agg(years=("year", "nunique"), family=("family", "first"))
    print(f"wrote {interim}/lookup.parquet: {len(out)} rows; {len(q)} questions in a year ({(q.source == 'dollar').sum()} of them the "
          f"proposals with a dollar amount), {q.wording.nunique()} distinct wordings in {q.family.nunique()} families; "
          f"{(per.years > 1).sum()} wordings asked in more than one year; {q[q.twin != ''].family.nunique()} families in {q[q.twin != ''].twin.nunique()} sets of twins")
    apart = sorted(k for k, d in q.assign(text=text.map(norm_text)).groupby("item_key") if d.text.nunique() > 1)
    print(f"question keys that hold more than one wording of the item (kept apart here): {apart}")


def build_makeup(interim):
    """makeup.json: for every group of every field of FIELDS, its share of adults and its make-up on the ten attributes
    and on party x ideology (weighted by commonweight, every year's weights adding up to the same total)."""
    people = E.load_people(interim)
    w = (people.w_pre / people.groupby("year").w_pre.transform("sum")).to_numpy()
    codes = {a: pd.Categorical(people[a], categories=E.LEVELS[a]).codes for a in E.ATTRS}
    n_ideo = len(E.LEVELS["ideo5"])
    meta = {y: json.loads((pathlib.Path(interim) / f"ces{y}_meta.json").read_text()) for y in E.YEARS}
    fields = {}
    for var, (name, aliases, short) in FIELDS.items():
        years = [y for y in E.YEARS if meta[y].get(var)]
        raw = pd.concat([pd.read_parquet(f"{interim}/ces{y}.parquet", columns=[var])[var] if y in years else
                         pd.Series(np.nan, index=range((people.year == y).sum())) for y in E.YEARS], ignore_index=True).to_numpy(float)
        asked = w[~np.isnan(raw)].sum()                  # respondents who were asked and answered
        values = {}
        for code in np.unique(raw[~np.isnan(raw)]).astype(int):
            labels = {meta[y][var]["values"].get(str(code)) for y in years} - {None}
            member = raw == code
            if not labels or labels & set(NOT_A_GROUP) or max((member & (people.year == y).to_numpy()).sum() for y in years) < MIN_GROUP:
                continue
            wm = w * member
            values[str(code)] = {
                "label": short.get(code, max(labels, key=len)), "ces_label": max(labels, key=len), "respondents": int(member.sum()),
                "share_of_adults": round(float(wm.sum() / asked), 5),
                "makeup": {a: (np.bincount(codes[a], wm, minlength=len(E.LEVELS[a])) / wm.sum()).round(6).tolist() for a in E.ATTRS},
                "party_x_ideology": (np.bincount(codes["pid3"] * n_ideo + codes["ideo5"], wm, minlength=len(E.LEVELS["pid3"]) * n_ideo) / wm.sum()).round(6).tolist()}
        fields[var] = {"name": name, "other_names": aliases, "ces_label": meta[years[0]][var]["label"], "years": years, "values": values}
        print(f"  {name} ({var}; CES {', '.join(map(str, years))}): " + "; ".join(f"{v['label']} {100 * v['share_of_adults']:.0f}%" for v in values.values()))
    out = {"about": "Make-up of groups defined by CES fields the model is not shown; written by scripts/build_lookup.py.",
           "levels": {a: E.LEVELS[a] for a in E.ATTRS}, "min_respondents_in_a_year": MIN_GROUP, "fields": fields}
    (pathlib.Path(interim) / "makeup.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {interim}/makeup.json: {len(fields)} fields, {sum(len(f['values']) for f in fields.values())} groups")


if __name__ == "__main__":
    build_lookup(sys.argv[1])
    build_makeup(sys.argv[1])
