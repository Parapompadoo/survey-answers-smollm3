"""Build the final item table: cleaned wording, format, linked clusters, content domain and cross-validation folds.

Output: <interim>/items.csv, one row per (year, variable).
  cluster : connected component over {same grid / battery in any wave, same wording in another wave, manual links}
  domain  : what the question is about (hand rules below)
  fold    : 0-4 over clusters: the five parts of the questions; parts 0-2 are for development, 3 and 4 are the locked test
Usage: python scripts/build_items.py data/interim
"""
import html, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from attitudes import attitude_items, norm_text

interim = sys.argv[1]
a = attitude_items(pd.read_csv(f"{interim}/inventory.csv").fillna(""))
a = a[~a.piped].copy()

# --- wording fixes found by proofreading against the questionnaires ------------------------------------------------
TEXT_PATCH = {  # truncated in the 2023 questionnaire PDF or taken from an 80-character Stata label
    "CC23_308_5": "Send the US Navy and troops to the region to keep the hostility from escalating",
    "CC23_308_9": "Send aid to the affected communities after the conflict to help rebuild destroyed schools, hospitals, and roads",
    "CC23_324b": "Permit abortion only in case of rape, incest or when the woman's life is in danger",
    "CC23_342a": "The use of race in university admissions violates Equal Protection under the Constitution and is illegal.",
    "CC23_342b": "The United States Constitution does not protect a woman's right to have an abortion. Roe v. Wade is overruled, and individual states can make their own laws governing abortion, including outlawing abortion.",
    "CC23_342c": "The President of the United States did not have the authority to forgive student loan debt.",
}
DROP = {"CC23_308_10"}  # select-all option "Other": no content


def clean(s):
    s = html.unescape(re.sub(r"<[^>]+>", "", str(s))).replace("’", "'").replace("‘", "'")
    s = re.sub(r"\s+;", ";", s); s = re.sub(r"(\w)- (bodied|appropriate)", r"\1-\2", s)
    return re.sub(r"\s+", " ", s).strip()


a = a[~a["var"].isin(DROP)]
a["item"] = [TEXT_PATCH.get(v, i) for v, i in zip(a["var"], a["item"])]
a["stem"], a["item"] = a.stem.map(clean), a["item"].map(clean)
a["format"] = a.scale
a["opt_codes"] = a.options.map(lambda o: " ".join(x.split("=")[0] for x in o.split(" | ")))
a["opt_labels"] = a.options.map(lambda o: " | ".join(clean(x.split("=", 1)[1]) for x in o.split(" | ")))
a["wave_part"] = np.where(a.section.eq("post"), "post", "pre")

# --- wording key: the same proposal asked in another wave -----------------------------------------------------------
tag = [next((k for k in ("ukrain", "israel", "troops") if k in s.lower()), "") for s in a.stem]
tag = [t if t else (tp if tp in ("approval", "ideology_placement") else "") for t, tp in zip(tag, a.topic)]
a["item_key"] = [(t + " " if t else "") + norm_text(i if i else s)[:70] for t, s, i in zip(tag, a.stem, a["item"])]

# --- clusters --------------------------------------------------------------------------------------------------------
# Rule: tie two questions only when they are the SAME proposal reworded. Same wording about a different target
# (trust in federal / state government, arms to Ukraine / Israel) stays apart: those are different questions.
MANUAL_LINKS = [("CC22_327c", "CC23_328d"),   # "Repeal the entire Affordable Care Act" / "Repeal the Affordable Care Act"
                ("CC23_343a", "CC24_444a")]   # gender-transition care for under-18s: 2023 wording / 2024 wording
par = {}
def find(x):
    par.setdefault(x, x)
    while par[x] != x:
        par[x] = par[par[x]]; x = par[x]
    return x
def union(x, y):
    par[find(x)] = find(y)
for y, p, k, v in zip(a.year, a.parent, a.item_key, a["var"]):
    union(("v", v), ("p", y, p)); union(("v", v), ("k", k))
for x, y in MANUAL_LINKS:
    union(("v", x), ("v", y))
root = [find(("v", v)) for v in a["var"]]
ids = {r: i for i, r in enumerate(dict.fromkeys(root))}
a["cluster"] = [ids[r] for r in root]

# --- content domain (what the question is about, regardless of which grid it sat in) -----------------------------------
RULES = [("abortion", r"abortion|contracepti|roe v"), ("guns", r"\bgun|assault rifle|concealed|background check"),
         ("policing", r"police|mandatory minimum|choke hold"), ("immigration", r"immigra|border|asylum|dreamers"),
         ("lgbt", r"gender transition|same-sex|sexual orientation|pronoun|gender dysphoria"),
         ("ukraine", r"ukrain|russia"), ("israel", r"israel|hamas|gaza"),
         ("environment", r"climate|environmental|renewable|fossil|oil and gas|fuel efficiency|clean energy|gas stove|carbon"),
         ("healthcare", r"medicare|medicaid|affordable care|prescription|vaccinat|world health"),
         ("race", r"\bwhite|black|racial|race in|slavery|african american"), ("gender", r"\bwomen\b"),
         ("housing", r"zoning|developers to build"), ("taxes", r"\btax"), ("tech", r"tiktok|online platform|surveillance|age verification"),
         ("education", r"voucher|student loan"), ("courts", r"supreme court|ketanji")]
def domain(row):
    if row.topic in ("economy", "approval", "ideology_placement", "trust", "elections", "state_spending"):
        return row.topic
    if "military troops" in row.stem:
        return "military_use"
    t = (row.stem + " " + row["item"]).lower()
    return next((d for d, pat in RULES if re.search(pat, t)), "other")
a["domain"] = a.apply(domain, axis=1)

# --- folds: greedy balance of distinct-item counts over clusters -------------------------------------------------------
first = a.drop_duplicates("item_key")
size = first.groupby(["cluster", "format"]).size().unstack(fill_value=0)
size = size.loc[size.sum(axis=1).sort_values(ascending=False).index]
load, fold = np.zeros((5, size.shape[1])), {}
for c, s in size.iterrows():                       # put each cluster where it adds least to same-format crowding
    cost = load @ s.values + 1e-3 * load.sum(axis=1)
    f = int(np.argmin(cost)); fold[c] = f; load[f] += s.values
a["fold"] = a.cluster.map(fold)
a["n_waves"] = a.groupby("item_key").year.transform("nunique")

cols = ["year", "var", "parent", "topic", "domain", "format", "wave_part", "stem", "item", "opt_codes", "opt_labels", "n_opt",
        "item_key", "n_waves", "cluster", "fold", "n_valid"]
a[cols].to_csv(f"{interim}/items.csv", index=False)
print(f"{len(a)} item-waves, {a.item_key.nunique()} distinct items, {a.cluster.nunique()} clusters, {a.domain.nunique()} domains")
print("distinct items per fold:", a.groupby("fold").item_key.nunique().to_dict(), "| clusters per fold:", a.groupby("fold").cluster.nunique().to_dict())
print("distinct items by format per fold:\n", a.drop_duplicates("item_key").groupby(["fold", "format"]).size().unstack(fill_value=0).to_string())
print("\nclusters:")
for c, g in a.groupby("cluster"):
    print(f"  c{c:02d} fold {g.fold.iloc[0]} items {g.item_key.nunique():3d}  topics {sorted(set(g.topic))}  domains {sorted(set(g.domain))}")
print("\ndomain 'other':", a[a.domain == "other"]["item"].drop_duplicates().str[:70].tolist())
print("domains:", a.drop_duplicates("item_key").domain.value_counts().to_dict())
