"""Shared by training (train.py), scoring (evaluate.py) and use (predict.py). Not run directly.

  people         load_people(interim): every CES 2022-24 respondent with weights, the ten attributes and a fixed flag
                 for the 20% of respondents who are never trained on (cached as <interim>/people.parquet)
  answers        load_answers(interim, items): each respondent's answer as an option index
  prompt         make_prompt(person, item): the one prompt template of the fine-tuned model
  read-out       option_letter_ids, letter_logits, predict: the probability of each option, from the next-token logits
                 of the option letters
  population     load_population(interim).draw(definition, n): weighted complete profiles for a population (the table is
                 cached as <interim>/population.npz)
  range          level_and_range, shift_to_level: the answer for all adults treated as a small survey (a range around it;
                 real answers to the question, when there are any, added to it)
"""
import contextlib, itertools, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd, torch
from scipy import special, stats
from transformers import AutoModelForCausalLM, AutoTokenizer
from attitudes import recode_respondents

YEARS = (2022, 2023, 2024)
DEV_FOLDS, LOCKED_FOLDS = (0, 1, 2), (3, 4)       # parts 3 and 4 of the questions are the locked test
HELDOUT_SHARE, HELDOUT_SEED = 0.2, 0              # respondents never trained on (except by the final model)
LETTERS = "ABCDEFGH"

# The ten respondent attributes in prompt order, their names in the prompt, and a label for every level code produced
# by attitudes.recode_respondents.
ATTRS = ["pid3", "ideo5", "age4", "gender", "race5", "educ4", "region", "income4", "bornagain", "urban"]
NAMES = {"pid3": "Party", "ideo5": "Ideology", "age4": "Age", "gender": "Gender", "race5": "Race", "educ4": "Education",
         "region": "Region", "income4": "Family income", "bornagain": "Born-again Christian", "urban": "Area"}
LABELS = {
    "pid3": {"Democrat": "Democrat", "Republican": "Republican", "Independent": "Independent",
             "Other/not sure": "Other or not sure"},                                  # CES 4 other, 5 not sure
    "ideo5": {"1": "Very liberal", "2": "Liberal", "3": "Moderate", "4": "Conservative", "5": "Very conservative",
              "6": "Not sure"},                                                         # 6 also holds a few skipped
    "age4": {"18-29": "18-29", "30-44": "30-44", "45-64": "45-64", "65+": "65 or older"},
    "gender": {"Man": "Man", "Woman": "Woman", "Other": "Non-binary or other"},       # CES 3 non-binary, 4 other
    "race5": {"White": "White", "Black": "Black", "Hispanic": "Hispanic", "Asian": "Asian",
              "Other": "Other or multiracial"},          # Native American, two or more, Middle Eastern, other
    "educ4": {"HS or less": "High school or less", "Some college": "Some college or two-year degree",
              "4-year": "Four-year college degree", "Post-grad": "Postgraduate degree"},
    "region": {"Northeast": "Northeast", "Midwest": "Midwest", "South": "South", "West": "West"},
    "income4": {"<30k": "Under $30,000", "30-60k": "$30,000-$59,999", "60-100k": "$60,000-$99,999",
                "100k+": "$100,000 or more", "Not stated": "Not stated"},          # "Not stated": prefer not to say
    "bornagain": {"Yes": "Yes", "No": "No", "NA": "Not stated"},
    "urban": {"1": "City", "2": "Suburb", "3": "Town", "4": "Rural area", "5": "Other"},
}
LEVELS = {a: list(LABELS[a]) for a in ATTRS}
# Order in which the population builder walks through profiles: party varies slowest, then ideology, ...
SAMPLING_ORDER = ["pid3", "ideo5", "age4", "race5", "educ4", "gender", "region", "income4", "bornagain", "urban"]


# --- data ------------------------------------------------------------------------------------------------------------
def load_items(interim):
    """items.csv, the question table, with empty strings for missing text (`item` is empty for a single question)."""
    return pd.read_csv(f"{interim}/items.csv").fillna("")


def load_people(interim):
    """All respondents of the three years: year, row (position in that year's parquet), w_pre (commonweight),
    w_post (commonpostweight, NaN where the year has none), the ten attribute level codes, and `heldout`
    (a fixed random 20% of each year). Cached as <interim>/people.parquet."""
    path = pathlib.Path(interim) / "people.parquet"
    if path.exists():
        return pd.read_parquet(path)
    frames = []
    for year in YEARS:
        df = pd.read_parquet(f"{interim}/ces{year}.parquet")
        people = pd.DataFrame({"year": year, "row": np.arange(len(df)), "w_pre": df["commonweight"].to_numpy(float),
                               "w_post": df["commonpostweight"].to_numpy(float) if "commonpostweight" in df else np.nan})
        attrs = recode_respondents(df, year)[ATTRS].astype(str)
        for a in ATTRS:
            unknown = set(attrs[a]) - set(LEVELS[a])
            assert not unknown, f"{year} {a}: level codes without a label: {unknown}"
            people[a] = attrs[a].to_numpy()
        rng = np.random.default_rng([HELDOUT_SEED, year])
        heldout = np.zeros(len(df), bool)
        heldout[rng.choice(len(df), round(HELDOUT_SHARE * len(df)), replace=False)] = True
        people["heldout"] = heldout
        frames.append(people)
    people = pd.concat(frames, ignore_index=True)
    people.to_parquet(path, index=False)
    return people


def load_answers(interim, items):
    """{(year, var): answer of every respondent of that year (in row order) as the index of the option in
    opt_codes, -1 when the respondent gave no valid answer}."""
    answers = {}
    for year, its in items.groupby("year"):
        df = pd.read_parquet(f"{interim}/ces{year}.parquet", columns=list(its["var"]))
        for it in its.itertuples():
            raw = df[it.var].to_numpy(float)
            index = np.full(len(df), -1, np.int8)
            for j, code in enumerate(it.opt_codes.split()):
                index[raw == int(code)] = j
            answers[(year, it.var)] = index
    return answers


def answer_weights(people_of_year, item):
    """Survey weight that goes with a question: commonpostweight for post-election questions when the year has it,
    otherwise commonweight (as in build_cells.py). Missing weights become 0."""
    use_post = item["wave_part"] == "post" and people_of_year["w_post"].notna().any()
    return people_of_year["w_post" if use_post else "w_pre"].fillna(0).to_numpy()


# --- prompt --------------------------------------------------------------------------------------------------------
def make_prompt(person, item, reverse=False):
    """The one prompt template. `person` maps attributes to level codes; an attribute that is absent is not known, and
    its line is left out (none at all: all adults). `item` is a row of items.csv (dict or Series). Returns
    (text, order): order[k] is the original option shown as letter k. The prompt names no survey year, so a question
    asked in several years has one answer."""
    if item["format"] == "select_all":
        question = f"{item['stem']} (Respondents could select any number of options.)\nOption shown: {item['item']}"
        options = ["Selected", "Not selected"]
    else:
        question = f"{item['stem']} {item['item']}".strip()
        options = item["opt_labels"].split(" | ")
    order = list(range(len(options)))[::-1] if reverse else list(range(len(options)))
    lines = ["Survey of American adults.", "", "Respondent"]
    lines += [f"{NAMES[a]}: {LABELS[a][person[a]]}" for a in ATTRS if a in person] or ["(no details given)"]
    lines += ["", f"Question: {question}"]
    lines += [f"{LETTERS[k]}. {options[j]}" for k, j in enumerate(order)]
    lines += ["Answer:"]
    return "\n".join(lines), order


# --- model and option read-out ----------------------------------------------------------------------------------------
def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def autocast(device):
    """float16 autocast on cuda; plain float32 on mps and cpu."""
    return torch.autocast("cuda", dtype=torch.float16) if device.type == "cuda" else contextlib.nullcontext()


def load_model(model_id, adapter=None):
    """Tokenizer (right padding) and model on the best available device, optionally with a saved adapter.
    On cuda the frozen base weights are held in float16 (the arithmetic is float16 there anyway, under autocast;
    float32 weights would be converted at every layer and a 16 GB card runs out of memory in training). Adapter
    weights stay float32: peft keeps them so by default. On mps and cpu everything is float32."""
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "right"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = pick_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    if adapter is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), tok


def option_letter_ids(tok):
    """Token id of " A" .. " H": the token that follows "Answer:" when the answer is that letter."""
    prefix = tok.encode("Answer:", add_special_tokens=False)
    ids = []
    for letter in LETTERS:
        token = tok.encode(" " + letter, add_special_tokens=False)
        assert len(token) == 1, f"' {letter}' is not a single token: {token}"
        assert tok.encode("Answer: " + letter, add_special_tokens=False) == prefix + token, \
            f"'Answer: {letter}' does not split into 'Answer:' + ' {letter}'"
        ids.append(token[0])
    return ids


def letter_logits(model, enc, letter_ids):
    """Logits of the letters A..H as the next token after each prompt's last real token (right padding).
    Runs the decoder and applies the output layer at that one position only, so the full vocabulary is never
    computed for every position."""
    causal = model.get_base_model() if hasattr(model, "get_base_model") else model     # unwrap a peft model
    hidden = causal.get_decoder()(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                  use_cache=False).last_hidden_state
    last = enc["attention_mask"].sum(1) - 1
    h = hidden[torch.arange(len(last), device=hidden.device), last]
    return causal.get_output_embeddings()(h)[:, letter_ids]


@torch.no_grad()
def option_probs(model, tok, texts, n_options, batch_size=32):
    """For each prompt, probabilities over its K option letters: softmax over exactly those K letter logits."""
    device = next(model.parameters()).device
    letter_ids = option_letter_ids(tok)
    probs = [None] * len(texts)
    by_length = np.argsort([len(t) for t in texts])                  # similar lengths together: less padding
    for start in range(0, len(texts), batch_size):
        batch = by_length[start:start + batch_size]
        enc = tok([texts[i] for i in batch], return_tensors="pt", padding=True).to(device)
        with autocast(device):
            logits = letter_logits(model, enc, letter_ids).float()
        for r, i in enumerate(batch):
            probs[i] = torch.softmax(logits[r, :n_options[i]], -1).cpu().numpy()
    return probs


def predict(model, tok, persons, items, reverse=False, batch_size=32):
    """Probability of each option for pairs (persons[i], items[i]) (lists of mappings), in the original option order:
    an array (pairs, 8) with NaN past each question's last option. `reverse` shows the options in reverse order."""
    texts, orders = zip(*(make_prompt(p, it, reverse) for p, it in zip(persons, items)))
    probs = option_probs(model, tok, list(texts), [len(o) for o in orders], batch_size)
    out = np.full((len(texts), len(LETTERS)), np.nan)
    for i, (p, order) in enumerate(zip(probs, orders)):
        out[i, order] = p                                            # letter k showed original option order[k]
    return out


# --- the built population ---------------------------------------------------------------------------------------------
def _ipf(h, sets, iters=12):
    """Distribution over all profiles that matches the tables of h over every attribute set in `sets` and assumes
    nothing more (iterative proportional fitting)."""
    axes = tuple(range(h.ndim))
    targets = [(other, h.sum(axis=other, keepdims=True)) for other in (tuple(a for a in axes if a not in s) for s in sets)]
    p = np.full(h.shape, 1 / h.size)
    for _ in range(iters):
        for other, target in targets:
            margin = p.sum(axis=other, keepdims=True)
            p *= np.divide(target, margin, out=np.zeros_like(margin), where=margin > 0)
    return p


def _systematic(mass, n, rng):
    """n cell indices at equal steps along the cumulative distribution from one random start: every cell gets its
    share of n to within one person."""
    cum = np.cumsum(mass) / mass.sum()
    return np.searchsorted(cum, (rng.random() + np.arange(n)) / n, side="right").clip(max=len(mass) - 1)


def _allocate(mass, n, minimum):
    """People per stratum: n in total, proportional to mass, but at least `minimum` in every non-empty stratum."""
    live = mass > 0
    fixed = np.zeros(len(mass), bool)                              # strata held at the minimum
    while True:
        free = live & ~fixed
        share = np.zeros(len(mass))
        if free.any():
            share[free] = (n - minimum * fixed.sum()) * mass[free] / mass[free].sum()
        small = free & (share < minimum)
        if not small.any():
            break
        fixed |= small
    target = np.where(fixed, minimum, share)
    alloc = np.floor(target).astype(int)
    alloc[np.argsort(alloc - target)[:n - alloc.sum()]] += 1      # largest remainders get the last people
    return alloc


def _rake(weight, margins, iters=30):
    """Rescale weights until the weighted share of every cell of every margin equals its target.
    `margins` is a list of (cell of each person, target share of each cell). Cells nobody fell in are left out."""
    weight = weight.copy()
    for _ in range(iters):
        for cell, target in margins:
            current = np.bincount(cell, weight, minlength=len(target))
            weight *= np.divide(target, current, out=np.ones_like(target), where=current > 0)[cell]
    return weight / weight.sum()


class Population:
    """A distribution over all complete ten-attribute profiles that reproduces every two-attribute table of CES
    2022-24 (each year's commonweight scaled to the same total, so each year counts a third)."""

    def __init__(self, p):
        self.p = p                                                   # array indexed by level position, in ATTRS order

    def draw(self, definition=None, n=500, strata=None, min_per_stratum=0, seed=0):
        """n complete profiles of the population `definition` ({attribute: level code or list of codes}; empty means
        all adults) and a `weight` column summing to 1.

        Sampling is systematic along the distribution with party varying slowest, then ideology, age, race,
        education, gender, ..., so every part of the population gets its proportional share of people.
        With `strata` (e.g. ("pid3", "ideo5")) every non-empty stratum gets at least `min_per_stratum` people and
        weight = stratum mass / people in the stratum, so weighted totals stay unbiased. If n cannot give every
        stratum the minimum, the minimum is lowered to n // (non-empty strata).

        Systematic sampling balances only the attributes it walks through first, so the weights are finally raked:
        the weighted share of every level of every attribute (and of every stratum) equals the fitted table's."""
        rng = np.random.default_rng(seed)
        definition, strata = definition or {}, list(strata or [])
        keep = []                                                    # level positions kept on each axis
        for a in ATTRS:
            wanted = definition.get(a, LEVELS[a])
            wanted = [wanted] if isinstance(wanted, str) else list(wanted)
            unknown = set(wanted) - set(LEVELS[a])
            if unknown:
                raise ValueError(f"{a}: unknown level(s) {sorted(unknown)}; levels are {LEVELS[a]}")
            keep.append(np.array([LEVELS[a].index(v) for v in wanted]))
        unknown = set(definition) - set(ATTRS)
        if unknown:
            raise ValueError(f"unknown attribute(s) {sorted(unknown)}; attributes are {ATTRS}")
        sub = self.p[np.ix_(*keep)]
        if sub.sum() <= 0:
            raise ValueError(f"nobody in CES matches {definition}")

        axis_order = [ATTRS.index(a) for a in strata] + [ATTRS.index(a) for a in SAMPLING_ORDER if a not in strata]
        walk = sub.transpose(axis_order)
        mass = walk.reshape(int(np.prod(walk.shape[:len(strata)])), -1)   # (strata, profiles within a stratum)
        stratum_mass = mass.sum(axis=1)
        n_live = int((stratum_mass > 0).sum())
        if min_per_stratum * n_live > n:
            print(f"  population: {n} agents cannot give {n_live} strata {min_per_stratum} each; "
                  f"using {n // n_live} per stratum")
            min_per_stratum = n // n_live
        alloc = _allocate(stratum_mass, n, min_per_stratum)
        cells, weights = [], []
        for s in np.flatnonzero(alloc):
            cells.append(s * mass.shape[1] + _systematic(mass[s], alloc[s], rng))
            weights.append(np.full(alloc[s], stratum_mass[s] / stratum_mass.sum() / alloc[s]))
        cells = np.concatenate(cells)
        position = np.unravel_index(cells, walk.shape)
        agents = pd.DataFrame({ATTRS[ax]: np.array(LEVELS[ATTRS[ax]])[keep[ax][position[k]]]
                               for k, ax in enumerate(axis_order)})[ATTRS]
        margins = [(position[k], walk.sum(axis=tuple(j for j in range(walk.ndim) if j != k)) / walk.sum())
                   for k in range(walk.ndim)]                        # one margin per attribute
        if strata:
            margins.append((cells // mass.shape[1], stratum_mass / stratum_mass.sum()))
        agents["weight"] = _rake(np.concatenate(weights), margins)
        return agents


def load_population(interim):
    """The fitted table: loaded from <interim>/population.npz, or fitted on all respondents of the three years by
    iterative proportional fitting over every pair of attributes, and saved there."""
    path = pathlib.Path(interim) / "population.npz"
    levels = np.array(["|".join(LEVELS[a]) for a in ATTRS])
    if path.exists():
        with np.load(path) as f:
            if np.array_equal(f["levels"], levels):
                return Population(f["p"])
    people = load_people(interim)
    codes = np.column_stack([pd.Categorical(people[a], categories=LEVELS[a]).codes for a in ATTRS])
    w = (people["w_pre"] / people.groupby("year")["w_pre"].transform("sum")).to_numpy()
    h = np.zeros([len(LEVELS[a]) for a in ATTRS])
    np.add.at(h, tuple(codes.T), w)
    p = _ipf(h / h.sum(), list(itertools.combinations(range(len(ATTRS)), 2)))
    np.savez_compressed(path, p=p, levels=levels)
    return Population(p)


# --- the range, and real answers ---------------------------------------------------------------------------------------
# The model's answer for all adults on a new question is treated as the result of a small survey of m respondents.
# m was fitted on held-out questions as the value that makes their true answers most likely (level_prior.json holds
# it: about 15). The same m gives the range around the answer, and says how much weight real answers to the question
# get when there are some.
def level_and_range(q, m, counts=None, cover=0.8):
    """Answer for all adults and its range. q: the model's shares (one per option); m: what they are worth, in
    respondents; counts: real answers per option, if any (they are added like further interviews).
    Returns (shares, low, high): low and high are the ends of the middle `cover` of a Beta distribution."""
    q = np.asarray(q, float)
    counts = np.zeros(len(q)) if counts is None else np.asarray(counts, float)
    total = m + counts.sum()
    level = (m * q + counts) / total
    a, b = np.clip(total * level, 1e-6, None), np.clip(total * (1 - level), 1e-6, None)
    return level, stats.beta.ppf((1 - cover) / 2, a, b), stats.beta.ppf((1 + cover) / 2, a, b)


def shift_to_level(probs, weight, level, iters=500):
    """Move every person's probabilities by one shift per option (on the log scale) so that the weighted total equals
    `level`. How people differ from each other is kept; only the popularity of each option changes."""
    logp, target = np.log(np.clip(probs, 1e-9, None)), np.clip(level, 1e-6, None)
    weight, shift = weight / weight.sum(), np.zeros(probs.shape[1])
    for _ in range(iters):
        moved = special.softmax(logp + shift, axis=1)
        total = weight @ moved
        if np.abs(total - target).max() < 1e-7:
            break
        shift += np.log(target / total)
    return moved
