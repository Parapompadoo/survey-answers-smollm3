"""Write the variable labels and the value labels of a CES Stata file to JSON (labels only, no answers).

The labels give the code of every answer option (1 = Support, 2 = Oppose, ...); scripts/build_codebook.py and
scripts/build_lookup.py read them. Run once per survey year.

Usage: python scripts/stata_meta.py <file.dta> <output.json>
  e.g. python scripts/stata_meta.py data/raw/ces2022/CCES22_Common_OUTPUT_vv_topost.dta data/interim/ces2022_meta.json
"""
import sys, json
from pandas.io.stata import StataReader
path, out = sys.argv[1], sys.argv[2]
with StataReader(path) as r:
    var_labels = r.variable_labels()
    val_labels = r.value_labels()
    # mapping variable -> value-label set name
    lblnames = dict(zip(r._varlist, r._lbllist)) if hasattr(r, "_varlist") else {}
meta = {v: {"label": var_labels.get(v, ""), "values": {str(k): s for k, s in val_labels.get(lblnames.get(v, ""), {}).items()}} for v in var_labels}
json.dump(meta, open(out, "w"), indent=1)
print(len(meta), "variables;", sum(1 for m in meta.values() if m["values"]), "with value labels")
