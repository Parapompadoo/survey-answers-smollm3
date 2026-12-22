"""Which CES variables are attitude questions, and how respondents are coded into the ten attributes.

`ATTITUDE_PARENTS` lists the question groups (grids, tick-lists, single questions) treated as attitude questions in
each year: policy proposals, approval, placement. Everything else (demographics, media use, life events, turnout,
vote choice, political knowledge) describes the respondent or is out of scope.
"""
import re

import numpy as np
import pandas as pd

ATTITUDE_PARENTS = {
    2022: {
        "economy": ["CC22_302", "CC22_303", "CC22_304"],
        "policing": ["CC22_307", "CC22_334grid"],
        "approval": ["CC22_320grid"],
        "foreign": ["CC22_321", "CC22_420"],
        "healthcare": ["CC22_327grid"],
        "guns": ["CC22_330grid"],
        "immigration": ["CC22_331grid"],
        "abortion": ["CC22_332grid"],
        "environment": ["CC22_333", "CC22_333grid"],
        "ideology_placement": ["CC22_340grid"],
        "congress_bills": ["CC22_350grid"],
        "executive_orders": ["CC22_355grid"],
        "trust": ["CC22_423", "CC22_424"],
        "race_gender": ["CC22_440_grid", "CC22_441_grid"],
        "state_spending": ["CC22_443"],
    },
    2023: {
        "economy": ["CC23_301", "CC23_302", "CC23_303"],
        "foreign": ["CC23_307", "CC23_308"],
        "approval": ["CC23_312grid"],
        "guns": ["CC23_321grid"],
        "immigration": ["CC23_323grid"],
        "abortion": ["CC23_324grid"],
        "environment": ["CC23_326grid"],
        "welfare_housing": ["CC23_328grid", "CC23_328f"],
        "ideology_placement": ["CC23_330grid"],
        "congress_bills": ["CC23_340grid"],
        "scotus": ["CC23_342"],
        "lgbt": ["CC23_343"],
    },
    2024: {
        "economy": ["CC24_301", "CC24_302", "CC24_303"],
        "foreign": ["CC24_308a", "CC24_308b", "CC24_420"],
        "approval": ["CC24_312grid"],
        "guns": ["CC24_321grid"],
        "immigration": ["CC24_323grid"],
        "abortion": ["CC24_324grid"],
        "environment": ["CC24_326grid"],
        "welfare_housing": ["CC24_328grid"],
        "ideology_placement": ["CC24_330grid"],
        "congress_bills": ["CC24_340grid"],
        "taxes": ["CC24_341grid"],
        "elections": ["CC24_421_grid"],
        "trust": ["CC24_423", "CC24_424"],
        "race_gender": ["CC24_440_grid", "CC24_441_grid"],
        "state_spending": ["CC24_443"],
        "state_policies": ["CC24_444"],
        "scotus": ["CC24_445"],
    },
}
# Variables the questionnaire parser could not attach to a parent (wording patched by hand from the questionnaires).
PARENT_PATCH = {r"^CC23_308_\d+$": "CC23_308", r"^CC23_342[abc]$": "CC23_342", r"^CC24_323f$": "CC24_328grid"}
STEM_PATCH = {
    "CC22_302": "Would you say that OVER THE PAST YEAR the nation's economy has ...?",
    "CC23_308": "As you may know there is a war between Israel and Hamas taking place in Gaza. What do you think the United States should do?",
    "CC23_342": "Do you agree or disagree with each of the following decisions of the Supreme Court of the United States?",
    "CC23_328f": "Do you support or oppose each of the following proposals?",
    "CC23_343": "Some states are considering the following policies. Do you agree or disagree with each?",
}


def norm_text(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def attitude_items(inv):
    """Filter the inventory to attitude items; returns one row per (year, var) with topic and a canonical text key."""
    inv = inv.copy()
    for pat, parent in PARENT_PATCH.items():
        inv.loc[inv["var"].str.match(pat), "parent"] = parent
    topic = {(y, p): t for y, d in ATTITUDE_PARENTS.items() for t, ps in d.items() for p in ps}
    inv["topic"] = [topic.get((y, p)) for y, p in zip(inv.year, inv.parent)]
    a = inv[inv.topic.notna()].copy()
    for key, stem in STEM_PATCH.items():
        a.loc[(a.parent == key) | (a["var"] == key), "stem"] = stem
    miss = a["item"].eq("") & a.qtype.eq("")
    a.loc[miss, "item"] = a.loc[miss, "stata_label"].str.split(r" -- | - ", n=1, regex=True).str[-1]
    a.loc[a["item"].eq(a.stata_label) & a.qtype.eq(""), "item"] = ""
    a["piped"] = (a.stem + a["item"]).str.contains(r"\$")
    # Canonical wording key for matching the same item across waves. Select-all options such as "Do not get
    # involved" recur under different stems, so those are prefixed with the conflict / battery they belong to.
    tag = [next((k for k in ("ukrain", "israel", "troops") if k in s.lower()), "") for s in a.stem]
    a["item_key"] = [(t + " " if t else "") + norm_text(i if i else s)[:70] for t, s, i in zip(tag, a.stem, a["item"])]
    a["scale"] = np.select(
        [a.options.str.contains("selected"), a.n_opt.eq(2), a.n_opt.ge(3)], ["select_all", "binary", "ordinal"], "other")
    return a


def recode_respondents(df, year):
    """The ten attributes of a respondent, as level codes (etlib.LABELS gives each code its wording in the prompt)."""
    r = pd.DataFrame(index=df.index)
    age = year - df["birthyr"]
    r["age4"] = pd.cut(age, [17, 29, 44, 64, 120], labels=["18-29", "30-44", "45-64", "65+"]).astype(str)
    r["gender"] = df["gender4"].map({1: "Man", 2: "Woman"}).fillna("Other")
    r["race5"] = df["race"].map({1: "White", 2: "Black", 3: "Hispanic", 4: "Asian"}).fillna("Other")
    r["educ4"] = df["educ"].map({1: "HS or less", 2: "HS or less", 3: "Some college", 4: "Some college", 5: "4-year", 6: "Post-grad"})
    r["pid3"] = df["pid3"].map({1: "Democrat", 2: "Republican", 3: "Independent"}).fillna("Other/not sure")
    r["ideo5"] = df["ideo5"].where(df["ideo5"].between(1, 5)).fillna(6).astype(int).astype(str)
    r["region"] = df["region"].map({1: "Northeast", 2: "Midwest", 3: "South", 4: "West"})
    inc = df["faminc_new"]
    r["income4"] = pd.cut(inc.where(inc <= 16), [0, 3, 6, 9, 16], labels=["<30k", "30-60k", "60-100k", "100k+"]).astype(str).replace("nan", "Not stated")
    r["bornagain"] = df["pew_bornagain"].map({1: "Yes", 2: "No"}).fillna("NA")
    r["urban"] = df["urbancity"].where(df["urbancity"].between(1, 4)).fillna(5).astype(int).astype(str) if "urbancity" in df else "NA"
    return r
