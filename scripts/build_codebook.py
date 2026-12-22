"""Build a per-wave codebook: variable -> full question wording, item text, response options.

Sources
- Question stems / grid-row item text: the YouGov questionnaires (PDF for 2022, 2023; DOCX for 2024).
- Response-option labels and codes: Stata value labels (authoritative; they match the data codes).
- Stata variable labels (truncated at 80 chars) are kept as a cross-check on the parsed item text.

Usage: python build_codebook.py <raw_dir> <interim_dir> <txt_dir>
"""
import json
import pathlib
import re
import sys

import docx

RAW, INTERIM, TXT = map(pathlib.Path, sys.argv[1:4])
META_KEYS = r"(?:varlabel|tags|required|order|pii|width|roworder|cols|displaymax|required_text|max|collapsible|colorder|left)"


def squash(s):
    return re.sub(r"\s+", " ", s or "").strip()


def clean_html(s):
    s = re.sub(r"</li>\s*<li>", "; ", s)
    return squash(re.sub(r"<[^>]+>", " ", s))


def parse_pdf_text(text, section):
    """Parse the pypdf text dump of a 2022/2023 questionnaire."""
    text = text.replace("\t", " ")
    text = re.sub(r"^=== PAGE \d+ ===$", "", text, flags=re.M)
    text = re.sub(r"^\s*Page \d+\s*$", "", text, flags=re.M)
    out = {}
    heads = list(re.finditer(r"\[(\w+)\]\s*\{([\w-]+)\}", text))
    for i, h in enumerate(heads):
        name, qtype = h.group(1), h.group(2)
        body = text[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        body = re.split(r"\n\s*" + META_KEYS + r":", body)[0]
        cond = squash(" ".join(re.findall(r"shown if (.*)", body)[:1]))
        if qtype in ("grid", "dyngrid"):
            stem = squash(re.split(r"\[1\]|shown if", body)[0])
            rows = re.findall(r"\[([A-Za-z]\w*)\]\s*(.*?)\s*◯", body, flags=re.S)
            for var, item in rows:
                item = squash(item)
                rcond = squash(" ".join(re.findall(r"\(shown if (.*?)\)\s*$", item)))
                item = squash(re.sub(r"\(shown if .*?\)\s*$", "", item))
                out[var] = dict(parent=name, qtype=qtype, stem=stem, item=item, cond=rcond or cond, section=section)
        elif qtype == "multiple":
            stem = squash(re.split(r"\(Allows|shown if|▢", body)[0])
            for code, item in re.findall(r"▢\s*\[(\d+)\]\s*(.*?)(?=▢|\Z)", body, flags=re.S):
                item = squash(re.sub(r"\(shown if .*?\)", "", item))
                out[f"{name}_{code}"] = dict(parent=name, qtype=qtype, stem=stem, item=item, cond=cond, section=section)
        else:
            stem = squash(re.split(r"\(Allows|shown if|◯", body)[0])
            out[name] = dict(parent=name, qtype=qtype, stem=stem, item="", cond=cond, section=section)
    return out


TYPES = ("SINGLE CHOICE", "MULTIPLE CHOICE", "GRID", "DYNAMIC GRID", "DROPDOWN", "OPEN INTEGER TEXTBOX", "OPEN TEXTBOX")


def parse_docx(path, section):
    """Parse the 2024 questionnaire: a header table per question, followed by row / option tables."""
    out, cur = {}, None
    for t in docx.Document(str(path)).tables:
        rows = [[c.text.strip() for c in r.cells] for r in t.rows]
        if not rows:
            continue
        if len(rows[0]) >= 2 and rows[0][-1] in TYPES:
            name, _, cond = rows[0][0].partition("-")
            stem = clean_html(rows[1][0]) if len(rows) > 1 else ""
            cur = dict(name=name.strip(), qtype=rows[0][-1].lower(), stem=stem, cond=cond.strip())
            if "GRID" not in rows[0][-1] and rows[0][-1] != "MULTIPLE CHOICE":
                out[cur["name"]] = dict(parent=cur["name"], qtype=cur["qtype"], stem=stem, item="", cond=cur["cond"], section=section)
            continue
        if cur is None:
            continue
        for r in rows:
            first = r[0]
            if "grid" in cur["qtype"] and re.match(r"^[A-Za-z]\w*(\s*-.*)?$", first) and len(r) >= 2:
                var, _, rcond = first.partition("-")
                out[var.strip()] = dict(parent=cur["name"], qtype=cur["qtype"], stem=cur["stem"], item=clean_html(r[1]),
                                        cond=rcond.strip() or cur["cond"], section=section)
            elif cur["qtype"] == "multiple choice" and re.match(r"^\d+$", first) and len(r) >= 3:
                out[f"{cur['name']}_{first}"] = dict(parent=cur["name"], qtype=cur["qtype"], stem=cur["stem"],
                                                     item=clean_html(r[2]), cond=cur["cond"], section=section)
    return out


def build(year, parsed, meta):
    book = {}
    for var, m in meta.items():
        opts = {c: s for c, s in m["values"].items() if s.lower() not in ("skipped", "not asked")}
        q = parsed.get(var, {})
        book[var] = dict(var=var, year=year, stata_label=m["label"], options=opts, parsed=bool(q),
                         parent=q.get("parent", ""), qtype=q.get("qtype", ""), stem=q.get("stem", ""),
                         item=q.get("item", ""), cond=q.get("cond", ""), section=q.get("section", ""))
    return book


def main():
    parsed = {
        2022: {**parse_pdf_text((TXT / "ces22_common_pre_qx.txt").read_text(), "pre"),
               **parse_pdf_text((TXT / "ces22_common_post_qx.txt").read_text(), "post")},
        2023: parse_pdf_text((TXT / "CES_2023_CC_Questionnaire.txt").read_text(), "pre"),
        2024: {**parse_docx(RAW / "ces2024/CCES24_Common_pre.docx", "pre"),
               **parse_docx(RAW / "ces2024/CCES24_Common_post.docx", "post")},
    }
    for year, p in parsed.items():
        meta = json.load(open(INTERIM / f"ces{year}_meta.json"))
        book = build(year, p, meta)
        json.dump(book, open(INTERIM / f"codebook_{year}.json", "w"), indent=1)
        n_parsed = sum(b["parsed"] for b in book.values())
        orphans = [v for v in p if v not in meta]
        print(f"{year}: {len(book)} data vars, {n_parsed} matched to questionnaire text, "
              f"{len(p)} parsed questionnaire vars, {len(orphans)} parsed-but-not-in-data: {orphans[:12]}")


if __name__ == "__main__":
    main()
