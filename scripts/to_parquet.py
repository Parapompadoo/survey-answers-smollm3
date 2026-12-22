"""Convert the three raw CES data files to parquet (answer codes kept as they are), for fast loading.

Expects the Dataverse file names: <raw>/ces2022/CCES22_Common_OUTPUT_vv_topost.csv, <raw>/ces2023/CCES23_Common_OUTPUT.tab
and <raw>/ces2024/CCES24_Common_OUTPUT_vv_topost_final.csv. Writes <out>/ces2022.parquet, ces2023.parquet, ces2024.parquet.

Usage: python scripts/to_parquet.py <raw folder> <output folder>      e.g. python scripts/to_parquet.py data/raw data/interim
"""
import sys, pandas as pd
raw, out = sys.argv[1], sys.argv[2]
files = {2022: ("ces2022/CCES22_Common_OUTPUT_vv_topost.csv", ","),
         2023: ("ces2023/CCES23_Common_OUTPUT.tab", "\t"),
         2024: ("ces2024/CCES24_Common_OUTPUT_vv_topost_final.csv", ",")}
for y, (f, sep) in files.items():
    df = pd.read_csv(f"{raw}/{f}", sep=sep, low_memory=False)
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    obj = df.select_dtypes("object").columns
    df[obj] = df[obj].astype("string")
    df.to_parquet(f"{out}/ces{y}.parquet")
    print(y, df.shape, "object cols:", len(obj), "| dtypes:", df.dtypes.value_counts().to_dict())
