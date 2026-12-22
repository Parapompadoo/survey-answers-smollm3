"""Ten support/oppose proposals that the question table leaves out -> <interim>/items_dollar.csv

attitudes.py takes every "$" in a question's text for a name only the respondent saw ("$CurrentGovName") and leaves
the question out. That also caught ordinary proposals with a dollar amount ("Spend $150 billion a year for 8 years on
construction and repair of roads and bridges ..."): ten proposals, fourteen question-years. They are in neither the
training nor the scoring of any model that holds questions out. The final model trains on them (train.py --final),
and predict.py knows their CES results (build_lookup.py).

The table has the columns of items.csv; `fold` is -1, because the proposals are in no part of the questions.

Usage: python scripts/build_dollar.py data/interim
"""
import html, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from attitudes import attitude_items, norm_text

interim = sys.argv[1]
inv = pd.read_csv(f"{interim}/inventory.csv").fillna("")
items = pd.read_csv(f"{interim}/items.csv").fillna("")
PLACEHOLDER = r"\$[A-Za-z]"                    # "$CurrentGovName", "$inputstate": text only the respondent saw


def clean(s):
    s = html.unescape(re.sub(r"<[^>]+>", "", str(s))).replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", re.sub(r"\s+;", ";", s)).strip()


att = attitude_items(inv)
a = att[att.piped & ~(att.stem + att["item"] + att.options).str.contains(PLACEHOLDER)].copy()
a["stem"], a["item"] = a.stem.map(clean), a["item"].map(clean)
a["opt_codes"] = a.options.map(lambda o: " ".join(x.split("=")[0] for x in o.split(" | ")))
a["opt_labels"] = a.options.map(lambda o: " | ".join(clean(x.split("=", 1)[1]) for x in o.split(" | ")))
a["format"] = np.select([a.options.str.contains("selected"), a.n_opt.eq(2)], ["select_all", "binary"], "ordinal")
a["wave_part"] = np.where(a.section.eq("post"), "post", "pre")
a["item_key"] = [norm_text(i if i else s)[:70] for s, i in zip(a.stem, a["item"])]
cluster_of_grid = items.groupby(["year", "parent"]).cluster.first()
a["cluster"] = [cluster_of_grid.get((y, p), -1) for y, p in zip(a.year, a.parent)]
a["domain"] = a.topic
a["fold"] = -1                                 # in no part: never held out, never scored
a["n_waves"] = a.groupby("item_key").year.transform("nunique")
assert not set(a.item_key) & set(items.item_key) and not set(zip(a.year, a["var"])) & set(zip(items.year, items["var"]))
a[list(items.columns)].to_csv(f"{interim}/items_dollar.csv", index=False)
print(f"wrote {interim}/items_dollar.csv: {len(a)} question-years, {a.item_key.nunique()} proposals")
print(a[["year", "var", "item"]].to_string(index=False))
