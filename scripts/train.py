"""Fine-tune a low-rank adapter so that the model answers a survey question as a described respondent or group would.

  base model    HuggingFaceTB/SmolLM3-3B-Base, its weights frozen. Trained: an adapter of rank 16 (alpha 32, dropout
                0.05) on the seven projection matrices of every layer.
  one example   one question and a real respondent's record with some of the ten attributes hidden. The question is
                drawn with equal chance among the distinct trained questions, then one of the years it was asked with
                equal chance, then a training respondent who answered it, in proportion to survey weight. Shown of the
                record: nothing (15% of the examples), one attribute (20%), party and ideology (10%), all ten (25%), a
                random subset of two to nine (30%).
  target        the weighted share giving each answer among the training respondents of that year who answered and
                match what is shown. With few attributes shown that is a group's share. With the full record shown it
                is the share among the few respondents with exactly that record: one person's own answer in a little
                over half of such examples.
  answer forms  a third of the examples show the question in another true form of the same answer (options reversed,
                "Favor" for "Support", a scale merged into fewer steps, a scale without "Not sure": formats.py), so
                that the model reads the options and does not answer by letter position.
  prompt        etlib.make_prompt. It names no survey year.
  loss          cross-entropy against the target shares, over the option letters of that question only.
  optimiser     AdamW with the library's defaults (weight decay 0.01, betas 0.9 / 0.999; never tuned), peak learning
                rate 1e-4 after a linear warm-up over 3% of the steps, then cosine decay to zero; gradient clipped at
                norm 1; 16 examples per step, computed in pieces of 2 to fit a 16 GB card.
  length        --n-examples freshly sampled examples in one pass (default 30,000), no epochs.
  respondents   a fixed 20% of each year's respondents is never trained on, except by --final.

What is held out is the one thing to choose:
  python scripts/train.py data/interim --out runs/core_f3 --heldout-fold 3          one of the five parts of the questions
  python scripts/train.py data/interim --out runs/core_y2022 --heldout-year 2022    everything asked in one year
  python scripts/train.py data/interim --out runs/final --final --n-examples 40000 --probe-every 4000
                                             nothing: the published checkpoint. Every question, the ten proposals of
                                             items_dollar.csv included (10 of 149), and every respondent
  python scripts/train.py data/interim --out runs/untrained_f3 --heldout-fold 3 --n-examples 0
                                             nothing is trained: the saved adapter changes nothing, so the run folder
                                             is the base model, and evaluate.py scores it like any other run

Two fixed sets of held-out respondents are scored before training and every --probe-every examples: `new`, questions
of the held-out part or year (development parts only: the locked parts 3 and 4 are never scored here), and `trained`,
questions the run trains on. The checks draw no random numbers and take no gradient, so they do not change the training.
With a locked part held out, and with --final, only `trained` is scored; with --final it is scored on people the model
trained on, since nobody is held out.

Writes to <out>/: the adapter (adapter_model.safetensors, adapter_config.json; export_pt.py writes a .pt copy),
config.json (what was trained, on what, how long, the last check) and log.jsonl (one line per step and per check).
"""
import argparse, collections, datetime, json, math, pathlib, platform, sys, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch
import peft, transformers
from peft import LoraConfig, get_peft_model
from transformers import get_cosine_schedule_with_warmup
import etlib as E
import formats as F

MODEL = "HuggingFaceTB/SmolLM3-3B-Base"
LORA = {"rank": 16, "alpha": 32, "dropout": 0.05,
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]}
LR, BATCH, MICRO_BATCH, WARMUP_SHARE, CLIP_NORM = 1e-4, 16, 2, 0.03, 1.0
SHOWN = {"nothing": 0.15, "one": 0.20, "party and ideology": 0.10, "everything": 0.25, "some": 0.30}   # what an example shows
FORMAT_SHARE = 0.33     # share of the examples shown in another true form of the same answer
DOLLAR_SHARE = 0.067    # --final: share of the examples drawn from the ten proposals of items_dollar.csv (10 of 149 questions)
MAX_TOKENS = 384        # longest prompt allowed
PROBE_SEED = 0          # the checks use the same respondents in every run with the same held-out part
PRINT_EVERY = 50        # steps between progress lines, and steps in the running mean of the loss


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("interim", help="data folder with items.csv and ces2022.parquet, ces2023.parquet, ces2024.parquet")
    ap.add_argument("--out", required=True, help="run folder, e.g. runs/core_f3")
    split = ap.add_mutually_exclusive_group(required=True)
    split.add_argument("--heldout-fold", type=int, choices=range(5), help="part of the questions never trained on")
    split.add_argument("--heldout-year", type=int, choices=E.YEARS, help="nothing asked in this year is trained on; a "
                       "question also asked in another year is trained from those years")
    split.add_argument("--final", action="store_true", help="the published checkpoint: every question, with the proposals "
                       "of <interim>/items_dollar.csv, and every respondent")
    ap.add_argument("--n-examples", type=int, default=30000, help="examples in the single pass (default 30000; 0 trains nothing)")
    ap.add_argument("--model", default=MODEL, help=f"base model (default {MODEL})")
    ap.add_argument("--seed", type=int, default=0, help="seed for example sampling and adapter initialisation")
    ap.add_argument("--probe-every", type=int, help="examples between checks (default: a tenth of --n-examples)")
    ap.add_argument("--probe-size", type=int, default=1000, help="respondent-question pairs in each check (default 1000)")
    return ap.parse_args()


def year_rows(items, usable):
    """{distinct question: positions in `items` of the years it was asked}, among the rows marked in `usable`."""
    pos = np.flatnonzero(usable)
    return {k: v.to_numpy() for k, v in pd.Series(pos).groupby(items.item_key.to_numpy()[pos])}


def sample_examples(items, people_by_year, answers, questions, allowed, n, rng, usable):
    """n training examples. Each: a question drawn with equal chance from `questions`, one of its years, a respondent
    among `allowed` ({year: bool per respondent}) who answered it, in proportion to survey weight; then what of the
    record is shown (SHOWN). The target is the weighted share of each option among the allowed respondents of that
    year who answered and match what is shown. Returns the examples (item, year, person, visible: a tuple of
    attribute names) and the targets, an array (n, 8)."""
    rows_of = year_rows(items, usable)
    codes = {y: {a: g[a].to_numpy() for a in E.ATTRS} for y, g in people_by_year.items()}
    keys, kinds, shares = sorted(questions), list(SHOWN), list(SHOWN.values())
    rows, targets = [], []
    for _ in range(n):
        pos = int(rng.choice(rows_of[keys[rng.integers(len(keys))]]))
        it = items.iloc[pos]
        ans = answers[(it.year, it["var"])]
        weight = E.answer_weights(people_by_year[it.year], it) * allowed[it.year] * (ans >= 0)
        person = int(rng.choice(len(weight), p=weight / weight.sum()))
        kind = kinds[rng.choice(len(kinds), p=shares)]
        if kind == "nothing":
            visible = ()
        elif kind == "one":
            visible = (E.ATTRS[rng.integers(len(E.ATTRS))],)
        elif kind == "party and ideology":
            visible = ("pid3", "ideo5")
        elif kind == "everything":
            visible = tuple(E.ATTRS)
        else:
            size = int(rng.integers(2, len(E.ATTRS)))
            visible = tuple(E.ATTRS[k] for k in sorted(rng.choice(len(E.ATTRS), size, replace=False)))
        match = weight.copy()                                          # the respondents who match what is shown
        for a in visible:
            match = match * (codes[it.year][a] == codes[it.year][a][person])
        share = np.bincount(ans[match > 0], weights=match[match > 0], minlength=len(E.LETTERS))[:len(E.LETTERS)]
        rows.append({"item": pos, "year": it.year, "person": person, "visible": visible})
        targets.append(share / share.sum())
    return pd.DataFrame(rows, columns=["item", "year", "person", "visible"]), np.array(targets).reshape(n, len(E.LETTERS))


def sample_pairs(items, people_by_year, answers, questions, allowed, n, rng, usable):
    """n (question-year, respondent, answer) triples for a check: a question drawn with equal chance from
    `questions`, one of its years, then a respondent among `allowed` who answered it, in proportion to survey weight.
    `target` is the index of the answer the respondent gave."""
    rows_of = year_rows(items, usable)
    keys = rng.choice(np.array(sorted(questions)), n)
    item = np.array([rng.choice(rows_of[k]) for k in keys], dtype=int)
    person = np.empty(n, int)
    for pos in np.unique(item):
        it = items.iloc[pos]
        here = np.flatnonzero(item == pos)
        weight = E.answer_weights(people_by_year[it.year], it) * allowed[it.year] * (answers[(it.year, it["var"])] >= 0)
        person[here] = rng.choice(len(weight), size=len(here), p=weight / weight.sum())
    year = items.year.to_numpy()[item]
    target = [answers[(y, items["var"].iat[i])][p] for y, i, p in zip(year, item, person)]
    return pd.DataFrame({"item": item, "year": year, "person": person, "target": target})


def pair_inputs(pairs, profiles, item_rows):
    """What make_prompt needs for each pair: the person (only the attributes of `visible`, or the full record when the
    pairs have no such column) and the question."""
    index = {a: k for k, a in enumerate(E.ATTRS)}
    visible = pairs["visible"] if "visible" in pairs else [E.ATTRS] * len(pairs)
    persons = [{a: profiles[y][p][index[a]] for a in v} for y, p, v in zip(pairs.year, pairs.person, visible)]
    return persons, [item_rows[i] for i in pairs.item]


def probe_metrics(probs, pairs, items):
    """Mean log-loss, accuracy, and mean predicted probability against the actual share of the first option; overall
    and by question type. `probs` is (pairs, 8) in the original option order."""
    y = pairs.target.to_numpy()
    p_true = np.maximum(probs[np.arange(len(y)), y], 1e-12)
    right = np.nanargmax(probs, axis=1) == y
    fmt = items.format.to_numpy()[pairs.item]

    def block(m):
        return {"n": int(m.sum()), "log_loss": float(-np.log(p_true[m]).mean()), "accuracy": float(right[m].mean()),
                "p_first_pred": float(probs[m, 0].mean()), "p_first_true": float((y[m] == 0).mean())}
    return {**block(np.ones(len(y), bool)), "by_format": {f: block(fmt == f) for f in sorted(set(fmt))}}


def memory_gb(device):
    """Memory held by the model process on the accelerator, in GB (None on cpu)."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return None


def main():
    args = parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    n = args.n_examples

    # --- data: questions, respondents, the sampled examples, the two checks ----------------------------------------
    items = E.load_items(args.interim)
    items["dollar"] = False
    dollar_file = None
    if args.final:                           # the ten proposals with a dollar amount: trained by the final model only
        dollar_file = f"{args.interim}/items_dollar.csv"
        dollar = pd.read_csv(dollar_file).fillna("").assign(dollar=True)
        items = pd.concat([items, dollar[items.columns]], ignore_index=True)
    people = E.load_people(args.interim)
    answers = E.load_answers(args.interim, items)
    people_by_year = {y: g.reset_index(drop=True) for y, g in people.groupby("year")}
    profiles = {y: g[E.ATTRS].to_numpy() for y, g in people_by_year.items()}
    item_rows = items.to_dict("records")
    if args.heldout_year is not None:
        held = (items.year == args.heldout_year).to_numpy()
    else:
        held = (items.fold == args.heldout_fold).to_numpy()          # --final: nothing is held out
    usable = ~held                                                   # question-years that may be trained on
    in_dev = items.fold.isin(E.DEV_FOLDS).to_numpy()
    is_dollar = items.dollar.to_numpy(bool)
    dollar_keys = set(items.item_key[usable & is_dollar])
    trained = set(items.item_key[usable & ~is_dollar])
    scored = held & in_dev                                           # the locked parts are never scored during training
    val = set(items.item_key[scored])
    recall = set(items.item_key[usable & in_dev])
    assert args.heldout_year is not None or not trained & val
    train_people = {y: (np.ones(len(g), bool) if args.final else ~g.heldout.to_numpy()) for y, g in people_by_year.items()}
    heldout_people = {y: g.heldout.to_numpy() for y, g in people_by_year.items()}

    example_rng = np.random.default_rng([args.seed, 1])
    n_dollar = round(DOLLAR_SHARE * n) if dollar_keys else 0
    train_pairs, soft = sample_examples(items, people_by_year, answers, trained, train_people, n - n_dollar, example_rng, usable)
    if n_dollar:
        more_pairs, more_soft = sample_examples(items, people_by_year, answers, dollar_keys, train_people, n_dollar,
                                                np.random.default_rng([args.seed, 3]), usable)
        train_pairs, soft = pd.concat([train_pairs, more_pairs], ignore_index=True), np.concatenate([soft, more_soft])
    order = example_rng.permutation(n)                               # the two kinds of question spread through the run
    train_pairs, soft = train_pairs.iloc[order].reset_index(drop=True), soft[order]
    variant = np.full(n, "", dtype=object)                           # other form in which an example is shown ("" = as in CES)
    format_rng = np.random.default_rng([args.seed, 2])
    for i in np.flatnonzero(format_rng.random(n) < FORMAT_SHARE):
        it = item_rows[train_pairs.item.iat[i]]
        names = sorted(F.variants(it))
        name = names[format_rng.integers(len(names))]
        if F.map_shares(soft[i], F.apply(it, name)[1]).sum() > 0:    # nobody left once an option is dropped: keep the CES form
            variant[i] = name
    shown = train_pairs.visible.map(len).value_counts().sort_index().to_dict()
    print(f"attributes shown: {shown} | examples in another form: {pd.Series(variant[variant != '']).value_counts().to_dict()}")

    probe_rng = np.random.default_rng(PROBE_SEED)
    probes = {name: sample_pairs(items, people_by_year, answers, qs, heldout_people, args.probe_size, probe_rng, rows)
              for name, qs, rows in (("new", val, scored), ("trained", recall, usable & in_dev)) if qs}
    probe_inputs = {name: pair_inputs(pairs, profiles, item_rows) for name, pairs in probes.items()}
    # A second check for both sets: the question asked with nothing shown (the answer for all adults), against the
    # weighted share of all respondents. It says whether the model learns how popular an answer is.
    level_checks = {}
    for name, pairs in probes.items():
        positions = sorted(set(pairs.item))[:60]
        truth = np.zeros((len(positions), len(E.LETTERS)))
        for r, pos in enumerate(positions):
            it = items.iloc[pos]
            ans = answers[(it.year, it["var"])]
            w = E.answer_weights(people_by_year[it.year], it) * (ans >= 0)
            truth[r] = np.bincount(ans[w > 0], weights=w[w > 0], minlength=len(E.LETTERS))[:len(E.LETTERS)] / w.sum()
        level_checks[name] = ([item_rows[pos] for pos in positions], truth)
    print(f"questions: {len(trained)} trained" + (f" and {len(dollar_keys)} dollar proposals" if dollar_keys else "")
          + f", {len(val)} new | {n} training examples | checks: {', '.join(f'{k} {len(v)}' for k, v in probes.items())}")

    # --- model -------------------------------------------------------------------------------------------------------
    model, tok = E.load_model(args.model)
    device = next(model.parameters()).device
    letter_ids = E.option_letter_ids(tok)
    longest = {a: max(E.LEVELS[a], key=lambda v: len(tok.encode(E.LABELS[a][v]))) for a in E.ATTRS}
    prompt_tokens = {f"{it['year']} {it['var']}": len(tok(E.make_prompt(longest, it)[0])["input_ids"]) for it in item_rows}
    too_long = {k: v for k, v in prompt_tokens.items() if v > MAX_TOKENS}
    if too_long:
        sys.exit(f"prompts longer than {MAX_TOKENS} tokens (longest profile): {too_long}")
    checkpointing = device.type != "cuda"                            # trades speed for memory; a 16 GB laptop needs it
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=LORA["rank"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
                                             target_modules=LORA["targets"], task_type="CAUSAL_LM"))
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_steps = math.ceil(n / BATCH)
    warmup = max(1, round(WARMUP_SHARE * n_steps))
    optimizer = torch.optim.AdamW(trainable, lr=LR)
    schedule = get_cosine_schedule_with_warmup(optimizer, warmup, n_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    print(f"{args.model} on {device}: {sum(p.numel() for p in trainable) / 1e6:.1f}M trainable parameters, "
          f"{n_steps} steps of {BATCH} (in pieces of {MICRO_BATCH}), warm-up {warmup}")

    # --- training loop -------------------------------------------------------------------------------------------------
    log = open(out / "log.jsonl", "w")
    probe_every = args.probe_every or max(1, n // 10)
    started, train_seconds, peak_memory = time.time(), 0.0, 0.0
    recent = collections.deque(maxlen=PRINT_EVERY)

    def probe(step, seen):
        model.eval()
        result = {}
        for name, (persons, its) in probe_inputs.items():
            result[name] = probe_metrics(E.predict(model, tok, persons, its), probes[name], items)
            asked, truth = level_checks[name]
            shares = np.nan_to_num(E.predict(model, tok, [{}] * len(asked), asked))
            result[name]["level_error"] = float(50 * np.abs(shares - truth).sum(1).mean())      # points, nothing shown
        model.train()
        log.write(json.dumps({"type": "probe", "step": step, "examples": seen, "elapsed": time.time() - started, **result}) + "\n")
        log.flush()
        print(f"  check @ {seen} examples | " + " | ".join(
            f"{name}: log-loss {r['log_loss']:.3f} acc {r['accuracy']:.3f} first option {r['p_first_pred']:.2f} "
            f"vs {r['p_first_true']:.2f} level error {r['level_error']:.1f}" for name, r in result.items()), flush=True)
        return result

    result = probe(0, 0)
    next_probe = probe_every
    model.train()
    for step in range(1, n_steps + 1):
        tick = time.time()
        chunk = train_pairs.iloc[(step - 1) * BATCH:step * BATCH]
        step_loss = 0.0
        for start in range(0, len(chunk), MICRO_BATCH):              # forward and backward in pieces
            piece = chunk.iloc[start:start + MICRO_BATCH]
            persons, its = pair_inputs(piece, profiles, item_rows)
            texts, orders, shares = [], [], np.zeros((len(piece), len(E.LETTERS)))
            for r, (person, it, i) in enumerate(zip(persons, its, piece.index)):
                share, reverse = soft[i], False
                if variant[i]:                                       # the same answer in another form
                    it, mapping, reverse = F.apply(it, variant[i])
                    share = F.map_shares(share, mapping)
                text, order = E.make_prompt(person, it, reverse)
                shares[r, :len(order)] = np.asarray(share)[order]    # letter k shows option order[k]
                texts.append(text); orders.append(order)
            enc = tok(list(texts), return_tensors="pt", padding=True).to(device)
            n_opt = torch.tensor([len(o) for o in orders], device=device)
            target = torch.tensor(shares, dtype=torch.float32, device=device)
            with E.autocast(device):
                logits = E.letter_logits(model, enc, letter_ids)
            logits = logits.float().masked_fill(torch.arange(len(letter_ids), device=device) >= n_opt[:, None], float("-inf"))
            # cross-entropy against the target shares over each example's own option letters; weighted so that the
            # pieces add up to the mean over the batch
            logp = torch.log_softmax(logits, -1)
            loss = -torch.where(target > 0, target * logp, torch.zeros_like(logp)).sum(1).mean() * len(piece) / len(chunk)
            scaler.scale(loss).backward()
            step_loss += loss.item()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, CLIP_NORM).item()
        lr = schedule.get_last_lr()[0]
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        schedule.step()
        recent.append(step_loss)
        train_seconds += time.time() - tick
        peak_memory = max(peak_memory, memory_gb(device) or 0.0)
        seen = min(step * BATCH, n)
        row = {"type": "step", "step": step, "examples": seen, "loss": recent[-1], "loss_mean": float(np.mean(recent)),
               "lr": lr, "grad_norm": grad_norm, "examples_per_s": seen / train_seconds, "elapsed": time.time() - started}
        log.write(json.dumps(row) + "\n")
        if step % PRINT_EVERY == 0 or step == n_steps:
            print(f"step {step}/{n_steps} | {seen} examples | loss {row['loss_mean']:.3f} | lr {lr:.1e} | "
                  f"grad {grad_norm:.2f} | {row['examples_per_s']:.1f} ex/s | {row['elapsed'] / 60:.1f} min", flush=True)
        if seen >= next_probe or step == n_steps:
            result = probe(step, seen)
            while next_probe <= seen:
                next_probe += probe_every
    log.close()

    # --- save ----------------------------------------------------------------------------------------------------------
    model.save_pretrained(out)
    config = {
        "model": args.model, "heldout_fold": args.heldout_fold, "heldout_year": args.heldout_year, "final": args.final,
        "extra_questions": dollar_file,          # the table of the dollar proposals, when they were trained (predict.py reads this)
        "n_examples": n, "seed": args.seed, "all_people": args.final, "format_share": FORMAT_SHARE, "shown": SHOWN,
        "lora": LORA, "batch": BATCH, "micro_batch": MICRO_BATCH, "steps": n_steps, "warmup_steps": warmup,
        "optimizer": {"name": type(optimizer).__name__, "peak_lr": LR, "weight_decay": optimizer.defaults["weight_decay"],
                      "betas": list(optimizer.defaults["betas"]), "eps": optimizer.defaults["eps"],
                      "schedule": "linear warm-up over 3% of the steps, then cosine decay to zero", "grad_clip_norm": CLIP_NORM},
        "probe_every": probe_every, "probe_size": args.probe_size, "longest_prompt_tokens": max(prompt_tokens.values()),
        "questions": {"trained": len(trained), "dollar": len(dollar_keys), "new": len(val)},
        "train_seconds": train_seconds, "examples_per_s": n / train_seconds if train_seconds else None,
        "peak_memory_gb": peak_memory or None,
        "provenance": {"finished": datetime.datetime.now().isoformat(timespec="seconds"), "device": str(device),
                       "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                       "platform": platform.platform(), "python": platform.python_version(),
                       "torch": torch.__version__, "transformers": transformers.__version__,
                       "peft": peft.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "final_probe": result,
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))
    print(f"saved adapter and config to {out} ({(time.time() - started) / 60:.1f} min)")


if __name__ == "__main__":
    main()
