"""Two direct questions to an untrained model: instead of asking it to answer AS a group member, ask it ABOUT the question.

  direction : "Who is more likely to support this: Democrats or Republicans?"
  level     : "Do most American adults support this?"
Both are read from next-token probabilities, averaged over the two option orders, for every two-option question of
all five parts. Nothing is trained. structured_readout.py can use the two scores as further inputs of the fitted
correction (its third argument). Printed: how often the direction is right (questions whose true party gap is over 5
points) and how well the scores rank questions by true gap and by true popularity.

Usage: python scripts/probe_direct.py data/interim <hf model id> [chat]
  chat: put the question through the model's chat template (for an instruction-tuned model)
Writes <interim>/direct_<model name>[_chat].csv.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, torch
from scipy.stats import spearmanr
from transformers import AutoModelForCausalLM, AutoTokenizer
import evalkit as ek

interim, model_id = sys.argv[1], sys.argv[2]
chat = "chat" in sys.argv[3:]
items, truth = ek.load(interim, locked=True)         # all parts: the correction for one part is fitted on the four others
it2 = items[items.n_opt == 2].reset_index(drop=True)
t = truth[truth.n_opt == 2]
pop = t[t.cellset == "population"].set_index(["year", "var"]).p0
byp = t[t.scheme == "pid3"].pivot_table(index=["year", "var"], columns="group", values="p0")
it2["pop"] = [pop[k] for k in zip(it2.year, it2["var"])]
it2["gap"] = [byp.loc[k, "Democrat"] - byp.loc[k, "Republican"] for k in zip(it2.year, it2["var"])]
VERB = {"Support": "support this", "Favor": "favor this", "Agree": "agree with this", "selected": "choose this option"}


def ask(it, kind, rev):
    verb = VERB[it.opt_labels.split(" | ")[0]]
    q = f"{it.stem} {it.item}".strip() if it.format != "select_all" else f"{it.stem}\nOne of the options respondents could tick: {it.item}"
    if kind == "direction":
        ask_, opts = f"Who is more likely to {verb}: Democrats or Republicans?", ["Democrats", "Republicans"]
    else:
        ask_, opts = f"Do most American adults {verb}?", ["Yes, a majority", "No, a minority"]
    if rev:
        opts = opts[::-1]
    text = f"Here is a question from a {it.year} national survey of American adults.\n\n{q}\n\n{ask_}\nA. {opts[0]}\nB. {opts[1]}\nAnswer:"
    if chat:
        text = tok.apply_chat_template([{"role": "user", "content": text.rsplit("\nAnswer:", 1)[0] + "\nReply with the letter only."}], tokenize=False, add_generation_prompt=True)
    return text


tok = AutoTokenizer.from_pretrained(model_id); tok.padding_side = "right"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float32 if dev == "cpu" else torch.float16).to(dev).eval()
lid = [list({tok.encode(" " + L, add_special_tokens=False)[-1], tok.encode(L, add_special_tokens=False)[-1], tok.encode("\n" + L, add_special_tokens=False)[-1]}) for L in "AB"]
jobs = [(i, kind, rev, ask(it, kind, rev)) for i, it in enumerate(it2.itertuples()) for kind in ("direction", "level") for rev in (False, True)]
score = {"direction": np.zeros(len(it2)), "level": np.zeros(len(it2))}
with torch.no_grad():
    for b in range(0, len(jobs), 24):
        ch = jobs[b:b + 24]
        enc = tok([c[3] for c in ch], return_tensors="pt", padding=True).to(dev)
        lg = model(**enc).logits[torch.arange(len(ch)), enc.attention_mask.sum(1) - 1].float()
        pr = torch.softmax(lg, -1).cpu().numpy()
        for r, (i, kind, rev, _) in enumerate(ch):
            pa, pb = pr[r, lid[0]].sum(), pr[r, lid[1]].sum()
            first = pa / (pa + pb)                                       # probability of the option shown as A
            score[kind][i] += (1 - first if rev else first) / 2          # = P(Democrats) or P(majority)
it2["dir_score"], it2["lev_score"] = score["direction"], score["level"]
name = model_id.split("/")[-1] + ("_chat" if chat else "")
it2[["year", "var", "format", "cluster", "fold", "n_waves", "pop", "gap", "dir_score", "lev_score"]].to_csv(pathlib.Path(interim) / f"direct_{name}.csv", index=False)
for fmt, d in [("all two-option", it2)] + list(it2.groupby("format")):
    ww = 1 / d.n_waves; clear = d.gap.abs() > .05
    acc = (((d.dir_score > .5) == (d.gap > 0)) * ww)[clear].sum() / ww[clear].sum()
    maj = (((d.lev_score > .5) == (d["pop"] > .5)) * ww).sum() / ww.sum()
    print(f"{name:32s} {fmt:15s} direction right {100 * acc:5.1f}% | rank corr. with true gap {spearmanr(d.dir_score, d.gap)[0]:.2f} | "
          f"majority/minority right {100 * maj:5.1f}% (always-majority: {100 * ((d['pop'] > .5) * ww).sum() / ww.sum():.0f}%) | rank corr. with true popularity {spearmanr(d.lev_score, d['pop'])[0]:.2f}")
