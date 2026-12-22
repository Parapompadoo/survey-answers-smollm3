"""Extract the text of the CES questionnaires (PDF or DOCX) into plain text files, one per questionnaire.

scripts/build_codebook.py reads the wording of every question from these text files (2022, 2023) and from the DOCX
files (2024). Needs the packages pypdf and python-docx.

Usage: python scripts/extract_docs.py <output folder> <questionnaire.pdf or .docx> [more files]
  e.g. python scripts/extract_docs.py data/interim/docs_txt data/raw/ces2022/ces22_common_pre_qx.pdf \
           data/raw/ces2022/ces22_common_post_qx.pdf data/raw/ces2023/CES_2023_CC_Questionnaire.pdf
Writes <output folder>/<file name>.txt and prints, per file, its pages (or paragraphs) and its length.
"""
import sys, pathlib
from pypdf import PdfReader
import docx

out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
for p in map(pathlib.Path, sys.argv[2:]):
    if p.suffix == ".pdf":
        r = PdfReader(str(p))
        text = "\n".join(f"\n=== PAGE {i+1} ===\n" + (pg.extract_text() or "") for i, pg in enumerate(r.pages))
        n = len(r.pages)
    else:
        d = docx.Document(str(p))
        parts = [para.text for para in d.paragraphs]
        for t in d.tables:
            for row in t.rows:
                parts.append(" | ".join(c.text for c in row.cells))
        text = "\n".join(parts); n = len(parts)
    (out / (p.stem + ".txt")).write_text(text)
    print(p.name, n, len(text))
