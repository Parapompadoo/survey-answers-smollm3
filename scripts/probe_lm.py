"""What does a small language model say before any fine-tuning? Its raw answers for all adults and the three parties.

For every question-year and each of the four groups it builds a prompt, reads the next-token probabilities of the
option letters, and averages over the original and the reversed option order. Nothing is trained. The answers are the
starting point of the baseline "base model plus a fitted correction" (structured_readout.py).

Answers are written for the questions of all five parts, because the correction for one part is fitted on the other
four, as a model trains on them. The table printed here scores the development parts 0-2 only.

Usage: python scripts/probe_lm.py data/interim <hf model id>      e.g. HuggingFaceTB/SmolLM3-3B-Base
Writes <interim>/preds/zeroshot/<model name>.parquet.
"""
import pathlib, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import evalkit as ek

interim, model_id = sys.argv[1], sys.argv[2]
items, truth = ek.load(interim, locked=True)
truth = truth[truth.cellset.isin(["population", "party"])].reset_index(drop=True)
LETTERS = "ABCDEFGH"
PARTY = {"Democrat": "a Democrat", "Republican": "a Republican", "Independent": "a political independent"}


def prompt(it, desc, reverse):
    opts = ["Selected", "Not selected"] if it.format == "select_all" else it.opt_labels.split(" | ")
    order = list(range(len(opts)))[::-1] if reverse else list(range(len(opts)))
    q = f"{it.stem} {it.item}".strip() if it.format != "select_all" else f"{it.stem} (Respondents could select any number of options.)\nOption shown: {it.item}"
    body = (f"The following is a question from a large national survey of American adults conducted in {it.year}, with the answer given by one respondent.\n\n"
            f"Respondent: {desc}\nQuestion: {q}\n" + "\n".join(f"{LETTERS[k]}. {opts[j]}" for k, j in enumerate(order)) + "\nAnswer:")
    return body, order


tok = AutoTokenizer.from_pretrained(model_id)
tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32 if dev == "cpu" else torch.float16).to(dev).eval()
# token ids that can express each letter as the next token (after a space, bare, after a line break)
lid = [[t for t in {tok.encode(" " + L, add_special_tokens=False)[-1], tok.encode(L, add_special_tokens=False)[-1], tok.encode("\n" + L, add_special_tokens=False)[-1]}] for L in LETTERS]

itrow = {(r.year, r.var): r for r in items.itertuples()}
jobs = []                                                                   # (truth row, text, option order)
for t in truth.itertuples():
    for rev in (False, True):
        text, order = prompt(itrow[(t.year, t.var)], "an American adult" if t.scheme == "all" else PARTY[t.group], rev)
        jobs.append((t.Index, text, order))
jobs.sort(key=lambda j: len(j[1]))
probs = np.zeros((len(truth), 8)); mass = []
t0 = time.time(); BS = 24
with torch.no_grad():
    for b in range(0, len(jobs), BS):
        chunk = jobs[b:b + BS]
        enc = tok([c[1] for c in chunk], return_tensors="pt", padding=True).to(dev)
        last = enc.attention_mask.sum(1) - 1
        pr = torch.softmax(model(**enc).logits[torch.arange(len(chunk)), last].float(), -1).cpu().numpy()
        for r, c in enumerate(chunk):
            pk = np.array([pr[r, lid[k]].sum() for k in range(len(c[2]))])
            mass.append(pk.sum())
            pk = pk / pk.sum()
            for k, j in enumerate(c[2]):                                    # letter k showed original option j
                probs[c[0], j] += pk[k] / 2
        if b % (BS * 10) == 0:
            print(f"  {b}/{len(jobs)}  {time.time() - t0:.0f}s", flush=True)

name = model_id.split("/")[-1]
pred = truth[ek.KEYS].copy()
for j in range(8):
    pred[f"q{j}"] = np.where(j < truth.n_opt.values, probs[:, j], np.nan)
out = pathlib.Path(interim) / "preds" / "zeroshot"; out.mkdir(parents=True, exist_ok=True)
pred.to_parquet(out / f"{name}.parquet", index=False)
print(f"{name}: {len(jobs)} prompts in {time.time() - t0:.0f}s, mean probability mass on the option letters {np.mean(mass):.2f}")
print("development parts only; error in points:")
print(ek.wide([ek.summarise(truth[truth.fold.isin(ek.DEV_FOLDS)], pred, name + ", raw")]).round(1).to_string())
