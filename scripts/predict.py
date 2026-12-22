"""The single entry point: how would a population answer a survey question?

The model gives one thing only: the probability of each option for each built person. Everything else below is
arithmetic on those numbers or a look-up, done by code. Someone who wants a plain result reads the first lines of the
output (one sentence, the shares) and ignores the rest.

  1. request   question wording, options, type, population definition
  2. people    complete profiles for that population, from the fitted population model (etlib.Population). A population
               defined by a CES field the model is never shown (union members, gun owners, the 2020 vote: the fields of
               <interim>/makeup.json) is built through its make-up: built people for all adults are re-weighted until
               each of the ten attributes, and party x ideology, has the group's shares
  3. answers   the fine-tuned model gives every built person a probability for each option; every question is asked
               twice, with the options in the order given and in reverse order, and the two answers are averaged, so
               that no answer depends on which option happens to be listed first
  4. add up    weighted shares for everyone in the population and for the groups inside it
  4b. real answers to this question, if there are any. Given for everyone: they are added to the model's answer like
      further interviews, and every person's probabilities move by one shift so that the total matches. Given by party
      (two-option questions): each party is corrected by its own respondents, with one correction shared by the parties
      and one of the party's own (fit_parties), and the built people of each party move by one shift per party
  5. range     for the answer for all adults only (it was measured for that), from the model's error on held-out questions
  6. beside the answer, none of it from the model: the kind of question (asked before in CES, a new row of a known grid,
      or new; by exact match of the wording against <interim>/lookup.parquet, with the real CES figure of a repeated
      wording shown beside the model's answer, never in place of it), the groups in words, plain warnings, one sentence

As a library:
    from predict import Predictor
    P = Predictor("checkpoint", "checkpoint")      # the adapter folder; the folder with the four small files
    r = P.predict("On the issue of gun regulation, do you support or oppose a proposal that would do the following?",
                  ["Support", "Oppose"], item="Ban assault rifles", population={"Party": "Republican"})
    r["sentence"]  # the answer in one plain sentence
    r["shares"]    # one row per group (everyone, party, party x ideology, race, age, ...), one column per option
    r["range"]     # the answer for all adults with its low and high end, one row per option (empty for other populations)
    r["kind"], r["earlier"]         # the kind of question; what CES found when it asked the same question
    r["words"], r["warnings"], r["notes"]        # lists of plain lines
    P.answer([{"pid3": "Democrat", ...}], item)       # step 3 alone: described persons, one question (a row like items.csv)

From the command line:
    python scripts/predict.py checkpoint checkpoint --question "..." --item "Ban assault rifles" \\
        --options Support Oppose [--population "Party=Republican" "Age=18-29,30-44"] [--real-answers 7 3]
        [--real-answers-by-party "Democrat=20,5" "Republican=6,14"]
    python scripts/predict.py checkpoint checkpoint --file requests.json --out answers
  requests.json is a list of requests: {"id", "question", "item", "options", "type", "population", "real_answers"}; only
  "question" and "options" are required. --out writes <out>_shares.csv, <out>_range.csv and <out>_about.json (the
  sentence, the kind of question, the earlier CES figures, words, warnings and notes of every request).

Request rules. The wording is used as given, never rewritten. type is binary (two options),
ordinal (a scale of 3 to 8 options) or select_all (a list where people tick any number of options: every option is
asked as its own Selected / Not selected question, as CES stores it); it is inferred from the number of options when
absent. A population is {field: value or list of values}, fields and values by name ("Party": "Republican") or by code
("pid3": "Republican"); empty means all US adults. Fields: the ten attributes the model is shown, and the CES fields of
makeup.json (one of them per request). A field the tool does not know is left out and named in a warning.
real_answers is one count per option (for a list: one [selected, not selected] pair per option), or such counts by
party: {"Democrat": [20, 5], "Republican": [6, 14]}. A request may carry a "year"; it is not used, because the prompt
names no year. At use the tool needs population.npz, level_prior.json, lookup.parquet and makeup.json from <interim>
(the last three are optional: without them it answers with fewer extras); no CES file.
"""
import argparse, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy import special
import etlib as E, formats as F
from attitudes import norm_text

SCHEMES = {"all": [], "pid3": ["pid3"], "pid3xideo5": ["pid3", "ideo5"], "race5": ["race5"], "age4": ["age4"],
           "educ4": ["educ4"], "gender": ["gender"], "region": ["region"]}       # the groups evalkit scores
DEFAULT_WORTH = {"two_option": 10.0, "scale": 10.0}     # used when <interim>/level_prior.json is absent
DEFAULT_PARTY_RULE = {"level": 0.6, "party": 0.26}      # used when it has no "party_rule"
LEVEL_GAP = 5.0             # groups closer than this many points are called "about level", not put in order
FEW_PEOPLE = 100            # a population built through its make-up with fewer built people left than this gets a warning
ORDERED = {"pid3": ["Democrat", "Independent", "Republican"], "age4": E.LEVELS["age4"], "race5": E.LEVELS["race5"],
           "educ4": E.LEVELS["educ4"], "gender": ["Man", "Woman"], "region": E.LEVELS["region"]}     # the groups put in words
PARTY = {"Democrat": "Democrats", "Independent": "Independents", "Republican": "Republicans", "Other/not sure": "Other or not sure"}
PLURAL = {**PARTY, "Man": "Men", "Woman": "Women"}                   # group names as they read in a sentence
ASKED, NEW_ROW, NEW = "asked before in CES", "a new row of a known grid", "new"
OTHER_OPTIONS, OTHER_STEM = "asked in CES with other answer options", "a row the model trained on, under another lead-in"
SAME, OTHER_LEADIN, TWIN = "the same words", "the same proposal under another lead-in", "the same proposal in other words (marked by hand)"


def as_list(values):
    """A single value or a list of values -> list."""
    return [values] if isinstance(values, (str, int, float)) else list(values)


def parse_population(definition, makeup=None):
    """{field: value(s)} with names or codes -> (known, group, ignored).
    known   {attribute code: [level codes]} for the ten attributes the model is shown
    group   (field, [value codes]) for one field of makeup.json, which the model is not shown, or None
    ignored [(name as given, reason)] for fields left out: unknown to the tool, or a second field of makeup.json."""
    plain = lambda s: " ".join(str(s).replace(",", " ").lower().split())     # "Party, in seven steps" = "party in seven steps"
    by_name = {plain(E.NAMES[a]): a for a in E.ATTRS}
    fields = (makeup or {}).get("fields", {})
    other = {plain(name): var for var, f in fields.items() for name in [var, f["name"], *f["other_names"]]}
    known, group, ignored = {}, None, []
    for key, values in (definition or {}).items():
        attr = key if key in E.ATTRS else by_name.get(plain(key))
        var = other.get(plain(key))
        if attr is not None:
            by_label, name, levels = {label.lower(): code for code, label in E.LABELS[attr].items()}, E.NAMES[attr], E.LEVELS[attr]
        elif var is None:
            ignored.append((str(key), "unknown"))
            continue
        elif group is not None:
            ignored.append((str(key), "second"))
            continue
        else:
            by_label = {v[k].lower(): code for code, v in fields[var]["values"].items() for k in ("ces_label", "label")}
            name, levels = fields[var]["name"], fields[var]["values"]
        codes = []
        for v in as_list(values):
            code = str(v).strip() if str(v).strip() in levels else by_label.get(str(v).strip().lower())
            if code is None:
                raise ValueError(f"{name}: unknown value {v!r}; values are {[x['label'] for x in levels.values()] if attr is None else list(E.LABELS[attr].values())}")
            codes.append(code)
        if attr is not None:
            known[attr] = codes
        else:
            group = (var, codes)
    return known, group, ignored


def fit_parties(q, k, n, sd_level, sd_party, iters=50):
    """The per-party rule for real answers to a two-option question.
    q: the model's share of the first option in each party; k: real answers for the first option per party; n: real
    answers per party. On the logit scale a party's true share is the model's plus a correction shared by the parties
    (the level of the question, typical size sd_level) plus one of the party's own (typical size sd_party); returned
    are the most probable shares given the real answers. A party with few answers of its own leans on the shared
    correction; one with many is set by its own respondents."""
    q, k, n = (np.asarray(x, float) for x in (q, k, n))
    offset = special.logit(np.clip(q, .005, .995))
    th = np.zeros(len(q) + 1)                                        # position 0: the shared correction; then one per party
    prec = np.r_[1 / sd_level ** 2, np.full(len(q), 1 / sd_party ** 2)]
    for _ in range(iters):
        p = special.expit(offset + th[0] + th[1:])
        r, w = k - n * p, n * p * (1 - p)
        H = np.diag(np.r_[w.sum(), w] + prec)
        H[0, 1:] = H[1:, 0] = w
        step = np.clip(np.linalg.solve(H, np.r_[r.sum(), r] - th * prec), -2, 2)
        th += step
        if np.abs(step).max() < 1e-10:
            break
    return special.expit(offset + th[0] + th[1:])


def listing(names):
    """["a", "b", "c"] -> "a, b and c"."""
    names = list(names)
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def ranked(pairs):
    """[(group, percent)] -> the groups from most to least in words. A new step ("then") starts only where a group is
    more than LEVEL_GAP points below the one before it, so no two groups within LEVEL_GAP points of each other are
    ever put in order; the groups of one step are called about level (or, when the step is a chain longer than
    LEVEL_GAP points from end to end, each within that many points of the next)."""
    steps = []
    for name, v in sorted(pairs, key=lambda x: -x[1]):
        if steps and steps[-1][-1][1] - v <= LEVEL_GAP:
            steps[-1].append((name, v))
        else:
            steps.append([(name, v)])
    together = lambda s: "" if len(s) == 1 else " about level" if s[0][1] - s[-1][1] <= LEVEL_GAP else f" each within {LEVEL_GAP:.0f} points of the next"
    if len(steps) == 1 and len(pairs) > 2 and steps[0][0][1] - steps[0][-1][1] <= LEVEL_GAP:
        low, high = f"{steps[0][-1][1]:.0f}%", f"{steps[0][0][1]:.0f}%"
        return f"all about level ({low})" if low == high else f"all about level ({low} to {high})"
    return ", then ".join(listing(n for n, _ in s) + together(s) + " (" + ", ".join(f"{v:.0f}%" for _, v in s) + ")" for s in steps)


class Predictor:
    def __init__(self, run, interim, agents=1000, batch_size=32, both_orders=True):
        run, interim = pathlib.Path(run), pathlib.Path(interim)
        self.config = json.loads((run / "config.json").read_text())
        self.both_orders = both_orders
        self.model, self.tok = E.load_model(self.config["model"], adapter=run)
        self.population = E.load_population(interim)
        prior = json.loads((interim / "level_prior.json").read_text()) if (interim / "level_prior.json").exists() else {}
        self.worth, self.party_rule = prior.get("worth", DEFAULT_WORTH), prior.get("party_rule", DEFAULT_PARTY_RULE)
        self.measured_worth = "worth" in prior                     # False: the range below uses a default, and the answer says so
        self.makeup = json.loads((interim / "makeup.json").read_text()) if (interim / "makeup.json").exists() else None
        assert self.makeup is None or self.makeup["levels"] == {a: E.LEVELS[a] for a in E.ATTRS}, "makeup.json: other attribute levels"
        self.lookup = self.trained_questions(interim / "lookup.parquet")
        self.agents, self.batch_size = agents, batch_size

    def trained_questions(self, path):
        """The look-up table of real CES figures (build_lookup.py), cut down to the questions this run trained on: every
        question for the final model; without the held-out part or year for a run with a part or a year held out. Also
        sets the grids and the scale forms the run has seen. None when the table is absent."""
        if not path.exists():
            self.grids = self.scale_forms = None
            return None
        look, c = pd.read_parquet(path), self.config
        if c.get("heldout_fold") is not None:
            look = look[look.fold != c["heldout_fold"]]
        if c.get("heldout_year"):
            look = look[look.year != c["heldout_year"]]
        if not c.get("extra_questions"):                # the ten proposals with a dollar amount: trained by the final model only
            look = look[look.source != "dollar"]
        self.grids = set(zip(look.stem[look.grid], look.options[look.grid]))
        form = lambda labels: frozenset(norm_text(o) for o in labels.split(" | "))
        self.scale_forms = set()                    # sets of option names of the scales trained, with the other forms of formats.py
        for labels in look.opt_labels[look.format == "ordinal"].unique():
            others = F.variants({"format": "ordinal", "opt_labels": labels}).values()
            self.scale_forms |= {form(labels)} | {form(new) for new, _ in others}
        return look.reset_index(drop=True)

    def people(self, known=None, group=None):
        """Step 2: built people for the population, with weights (at least 30 per party x ideology cell).
        known: {attribute: [levels]}. group: (field, [values]) of makeup.json: built people for all adults are
        re-weighted until each of the ten attributes and party x ideology has the make-up of that group, and then
        only those who match `known` are kept."""
        if group is None:
            return self.population.draw(known, n=self.agents, strata=("pid3", "ideo5"), min_per_stratum=30)
        people = self.population.draw({}, n=self.agents, strata=("pid3", "ideo5"), min_per_stratum=30)
        values = [self.makeup["fields"][group[0]]["values"][v] for v in group[1]]
        mix = np.array([v["share_of_adults"] for v in values]) / sum(v["share_of_adults"] for v in values)
        cell = {a: pd.Categorical(people[a], categories=E.LEVELS[a]).codes for a in E.ATTRS}
        margins = [(cell[a], mix @ np.array([v["makeup"][a] for v in values])) for a in E.ATTRS]
        margins.append((cell["pid3"] * len(E.LEVELS["ideo5"]) + cell["ideo5"], mix @ np.array([v["party_x_ideology"] for v in values])))
        people["weight"] = E._rake(people.weight.to_numpy(), margins, iters=50)
        keep = (people.weight > 0) & np.all([people[a].isin(levels) for a, levels in (known or {}).items()] or [np.ones(len(people), bool)], axis=0)
        if not keep.any():
            raise ValueError(f"none of the {self.agents} built people matches {known} inside this group; ask with more built people (--agents)")
        people = people[keep].reset_index(drop=True)
        return people.assign(weight=people.weight / people.weight.sum())

    def answer(self, persons, item):
        """Step 3 alone: probability of each option for each described person (list of {attribute code: level code}).
        With both_orders (the default) the mean of the answers with the options as given and in reverse order."""
        ask = lambda reverse: E.predict(self.model, self.tok, persons, [item] * len(persons), reverse, self.batch_size)[:, :item["n_opt"]]
        return (ask(False) + ask(True)) / 2 if self.both_orders else ask(False)

    def match(self, item):
        """The kind of question, by exact match of the full wording (stem and item, letters and digits only) and of the
        options against the questions the model trained on; and, for a wording CES asked, what CES found: one row per
        year and group, with how the CES question relates to the request (the same words, the same item under another
        lead-in, or a twin marked by hand). Never a near match by similarity: those were 18 to 26 points off."""
        if self.lookup is None:
            return None, None
        L, wording = self.lookup, norm_text(f"{item['stem']} {item['item']}")
        options = " | ".join(norm_text(o) for o in item["opt_labels"].split(" | "))
        same = L[(L.wording == wording) & (L.options == options)]
        if same.empty:
            if (L.wording == wording).any():                        # the same words, other option names or another option order
                return OTHER_OPTIONS, None
            if item["item"] and (L.family.str.split(" || ", regex=False).str[1] == norm_text(item["item"]))[L.grid].any():
                return OTHER_STEM, None                             # no figure shown: under another lead-in it may be another question
            stem = norm_text(item["stem"])
            return (NEW_ROW if any(o == options and (stem == s if item["item"] else wording.startswith(s + " ")) for s, o in self.grids) else NEW), None
        found = L[(L.options == options) & (L.family.isin(same.family) | L.twin.isin(set(same.twin) - {""}))]
        relation = np.select([found.wording == wording, found.family.isin(same.family)], [SAME, OTHER_LEADIN], TWIN)
        found = found.assign(relation=relation).sort_values(["year", "relation"], ascending=[False, True])
        return ASKED, found[["relation", "year", "var", "scheme", "group", "n"] + [f"p{k}" for k in range(item["n_opt"])]]

    def by_party(self, probs, weight, party, real, m):
        """Step 4b with real answers by party, for a two-option question: fit_parties on the parties of the population,
        then the built people of each party move by one shift so that the party's total is the corrected share (so
        every group inside the population adds up to the party totals). Returns the moved probabilities."""
        parties = [g for g in E.LEVELS["pid3"] if (party == g).any()]
        members = [np.flatnonzero(party == g) for g in parties]
        q = [weight[i] @ probs[i, 0] / weight[i].sum() for i in members]
        counts = np.array([real.get(g, [0, 0]) for g in parties], float)
        target = fit_parties(q, counts[:, 0], counts.sum(1), self.party_rule["level"], self.party_rule["party"])
        probs = probs.copy()
        for i, t in zip(members, target):
            probs[i] = E.shift_to_level(probs[i], weight[i], np.array([t, 1 - t]))
        share = np.array([weight[i].sum() for i in members]) / weight.sum()
        return probs, 1 / np.sum(share ** 2 / (m * share + counts.sum(1)))     # what the answer for everyone is worth: m + n when the
                                                                                # answers come in proportion to the parties, less otherwise

    def predict(self, question, options, item="", type=None, year=None, population=None, real_answers=None, cover=0.8, id=None):
        """Steps 1-6 for one request. Returns {"request", "shares", "range", "notes", "kind", "earlier", "warnings",
        "flags", "words", "sentence"}; for a select-all list the tables hold one row per option of the list (share who
        select it) and "kind" is {option: kind}. `year` is accepted and not used: the prompt names no year."""
        options, notes, warnings, item = list(options), [], [], item or ""
        type = type or ("binary" if len(options) == 2 else "ordinal")
        assert type in ("binary", "ordinal", "select_all"), f"unknown type {type!r}"
        known, group, ignored = parse_population(population, self.makeup)
        everyone = not known and group is None
        if year is not None:
            notes.append(f"The year ({year}) was not used: this model was trained without a year in the prompt.")
        if type == "select_all":       # one Selected / Not selected question per option of the list
            asked = [{"format": type, "stem": question, "item": o, "opt_labels": "Selected | Not selected", "n_opt": 2} for o in options]
            counts = real_answers or [None] * len(options)          # per option: [selected, not selected], or such pairs by party
        else:
            if not 2 <= len(options) <= len(E.LETTERS):
                raise ValueError(f"{len(options)} options: the model reads 2 to {len(E.LETTERS)}")
            asked = [{"format": type, "stem": question, "item": item, "opt_labels": " | ".join(options), "n_opt": len(options)}]
            counts = [real_answers]
        if type == "select_all" and (isinstance(counts, dict) or len(counts) != len(options)):
            raise ValueError(f"real_answers for a list: one [selected, not selected] pair per option ({len(options)} pairs), or one {{party: pair}} per option")
        for it, real in zip(asked, counts):
            for c in (real.values() if isinstance(real, dict) else [] if real is None else [real]):
                if np.shape(c) != (it["n_opt"],):
                    raise ValueError(f"real answers: one count per option is needed ({it['n_opt']} counts: {it['opt_labels']}); got {c!r}")
        people = self.people(known, group)
        if group is not None and len(people) < min(FEW_PEOPLE, self.agents):      # only when the rest of the definition left few of them
            warnings.append(f"Only {len(people)} of the {self.agents} built people match the rest of the definition inside this group. The answer rests on "
                            "these few profiles and the groups inside it on fewer still: read it as a rough guess, or ask with more built people (--agents).")
        weight, persons = people.weight.to_numpy(), people[E.ATTRS].to_dict("records")
        keys = {s: (people[a].agg(" | ".join, axis=1) if a else pd.Series("all", index=people.index)) for s, a in SCHEMES.items()}
        m = self.worth["scale" if type == "ordinal" else "two_option"]
        shares, ranges, kinds, earlier, flags = [], [], {}, [], {"scale_not_trained": False, "real_answers": 0}
        for it, real in zip(asked, counts):
            probs = self.answer(persons, it)
            if isinstance(real, dict):                              # real answers by party: {party: one count per option}
                levels = {name.lower(): code for code, label in E.LABELS["pid3"].items() for name in (code, label, PARTY[code])}
                unknown = [g for g in real if str(g).strip().lower() not in levels]
                if unknown:
                    raise ValueError(f"real answers by party: unknown party {unknown}; parties are {list(E.LABELS['pid3'].values())}")
                real = {levels[str(g).strip().lower()]: np.asarray(c, float) for g, c in real.items()}
                flags["by_party"] = type != "ordinal"
                outside = [PARTY[g] for g in real if not (people.pid3 == g).any()]
                real = {g: c for g, c in real.items() if (people.pid3 == g).any()}
                if outside:
                    notes.append(f"Real answers of {listing(outside)} were not used: they are not part of the population asked for.")
                if type == "ordinal":                               # a scale: the parties' answers together, one shift for all
                    real = np.sum(list(real.values()), axis=0) if real else None
            if isinstance(real, dict):
                probs, total = self.by_party(probs, weight, people.pid3.to_numpy(), real, m)
                n_real = float(sum(c.sum() for c in real.values()))
                level, low, high = E.level_and_range(weight @ probs, total, None, cover)
            else:
                level, low, high = E.level_and_range(weight @ probs, m, real, cover)
                if real is not None:                                # step 4b: one shift per option, pattern across people kept
                    probs = E.shift_to_level(probs, weight, level)
                n_real = float(np.sum(real)) if real is not None else 0.0
            flags["real_answers"] += n_real
            labels = ["Selected"] if type == "select_all" else options
            name = {"option": it["item"]} if type == "select_all" else {}
            for scheme, key in keys.items():
                for g, members in key.groupby(key).indices.items():
                    q = weight[members] @ probs[members] / weight[members].sum()
                    shares.append({"id": id, **name, "scheme": scheme, "group": g, "share_of_population": weight[members].sum(),
                                   **{f"q{k}": q[k] for k in range(it["n_opt"])}})
            if everyone:                                            # the range was measured for all adults only
                ranges += [{"id": id, **name, "answer": label, "share": level[k], "low": low[k], "high": high[k]} for k, label in enumerate(labels)]
            kind, found = self.match(it)
            kinds[it["item"]] = kind
            if found is not None:
                earlier.append(found.assign(id=id, **name)[["id", *name] + list(found.columns)])
        if type == "ordinal" and self.scale_forms is not None:
            flags["scale_not_trained"] = frozenset(norm_text(o) for o in options) not in self.scale_forms
        fields = (self.makeup or {}).get("fields", {})
        request = {"id": id, "question": question, "item": item, "options": options, "type": type,
                   "population": known, "population_group": group and {"field": group[0], "name": fields[group[0]]["name"],
                                                                       "values": [fields[group[0]]["values"][v]["label"] for v in group[1]]},
                   "ignored": [name for name, _ in ignored], "real_answers": real_answers, "cover": cover, "people": len(people),
                   "worth_in_respondents": m, "option_orders": 2 if self.both_orders else 1}
        result = {"request": request, "shares": pd.DataFrame(shares), "range": pd.DataFrame(ranges, columns=["id", *name, "answer", "share", "low", "high"]),
                  "notes": notes, "kind": kinds if type == "select_all" else kinds[item], "flags": flags, "warnings": warnings,
                  "earlier": pd.concat(earlier, ignore_index=True) if earlier else pd.DataFrame()}
        self.remarks(result, ignored)
        result["words"], result["sentence"] = in_words(result), one_sentence(result)
        return result

    def remarks(self, result, ignored):
        """Fill the warnings and notes of a result: each says in plain words what it rests on."""
        r, flags, notes, warnings = result["request"], result["flags"], result["notes"], result["warnings"]
        fields = (self.makeup or {}).get("fields", {})
        usable = listing([E.NAMES[a] for a in E.ATTRS] + [f["name"] for f in fields.values()])
        for name, why in ignored:
            if why == "unknown":
                warnings.append(f'"{name}" is not a field this tool knows. It was left out: the answer is for {who(r)} and says nothing about "{name}". '
                                f"Fields that can be used: {usable}.")
            else:
                warnings.append(f'"{name}" was left out: only one field outside the ten attributes of a built person can define a population at a '
                                f"time. The answer is for {who(r)}.")
        if flags["scale_not_trained"]:
            warnings.append(f"This set of answer options ({' | '.join(r['options'])}) is not one the model trained on. No test covers exactly "
                            "this case; in the nearest one (seven scales with eight options, a number of options the model had not trained on) the answer for "
                            "everyone was 23 points off, against 31 for an equal split. Read these shares as a rough guess.")
        if r["population_group"]:
            g = r["population_group"]
            notes.append(f'"{g["name"]}: {" or ".join(g["values"])}" is not something the model is told about a person. Built people for all adults were '
                         "re-weighted until party, ideology, age and the seven other attributes have the make-up of this group in CES"
                         + (f", and those who match the rest of the definition were kept ({r['people']} people)" if r["population"] else "")
                         + ". The answer shows what that make-up explains and no more. In the test on 53 new two-option questions that was between nothing and a half "
                           "of what sets a group apart from all adults (about a half for party in seven steps, sexuality and importance of religion; a fifth to a "
                           "third for employment, union membership and home ownership; under a fifth for interest in the news, stocks and children under 18), "
                           "and the answer itself stayed about as far off as for all adults. A group combined with other attributes was not tested.")
        if len(result["range"]) and not self.measured_worth:
            warnings.append("The range uses a default width (the answer counted as 10 interviews): level_prior.json, which holds the measured "
                            "width, was not found in the data folder.")
        if r["population"] or r["population_group"]:
            notes.append("No range is given: it was measured for the answer for all US adults only (there it held 77 times in 100 on development "
                         "questions; applied to single parties 75, to Republicans 68).")
        if flags.get("by_party"):
            rule = self.party_rule
            notes.append("Real answers by party: each party was corrected by its own respondents, with one correction shared by the parties and one of "
                         "the party's own; the built people of each party were then moved by one shift per party, so every group adds up to the party "
                         f"totals. The two sizes the rule needs ({rule['level']:.2f} for the shared correction, {rule['party']:.2f} for a party's own, on the "
                         f"logit scale) come from {rule.get('questions', 'the')} development questions. The model's difference between the parties is held firmly "
                         "(it counts for about as much as 60 answers per party), so a few answers move all parties together more than apart. Real answers are "
                         "counted as a simple random sample of the population asked for; answers from a weighted or self-selected sample are worth fewer."
                         + (" The range counts a party's real answers only for that party's share of the population. In a simulation on the development questions it "
                            "held about 8 times in 10 when the respondents came in proportion to the parties; with answers from some parties only it is wider than needed."
                            if len(result["range"]) else ""))
        elif isinstance(r["real_answers"], dict) or (r["type"] == "select_all" and any(isinstance(x, dict) for x in r["real_answers"] or [])):
            notes.append("A scale with real answers by party: the answers of the parties were added together and every built person moved by the "
                         "same shift (the rule by party was tested for two-option questions only).")
        elif flags["real_answers"] and r["type"] == "ordinal":
            notes.append("A scale with real answers: they were added like further interviews (counted as a simple random sample) and every built person "
                         "moved by the same shift.")


def who(r):
    """The population of a request in words."""
    parts = [f"{E.NAMES[a]}: {' or '.join(E.LABELS[a][v] for v in vs)}" for a, vs in r["population"].items()]
    if r["population_group"]:
        parts.insert(0, f"{r['population_group']['name']}: {' or '.join(r['population_group']['values'])}")
    return "; ".join(parts) or "all US adults"


def ces_figure(result, option=None, scheme=None, group=None):
    """What CES found for the population of the request (or for the group named) the last time it asked this question
    in the same words or under another lead-in: (year, relation, row), or None when the look-up table has no such figure
    (a new question, or a population that is not one of the table's groups)."""
    r, e = result["request"], result["earlier"]
    if scheme is None:
        cell = {a: v[0] for a, v in r["population"].items() if len(v) == 1}
        scheme = "all" if not r["population"] else next((s for s, a in SCHEMES.items() if a and set(a) == set(r["population"]) == set(cell)), None)
        group = "all" if scheme == "all" else " | ".join(cell[a] for a in SCHEMES[scheme]) if scheme else None
    if e.empty or scheme is None or r["population_group"]:
        return None
    e = e[(e.scheme == scheme) & (e.group == group) & (e.relation != TWIN) & ((e.option == option) if option is not None else True)]
    return None if e.empty else (int(e.year.iloc[0]), e.relation.iloc[0], e.iloc[0])


def in_words(result):
    """Plain lines on the groups: which party chooses the first option more, and the groups from most to least. Groups
    within 5 points of each other are called about level. For a scale: the most chosen answer of each party."""
    r, shares, lines = result["request"], result["shares"], []
    if r["population_group"]:       # built through its make-up: ordinary built people re-weighted, not the group's own members
        g = r["population_group"]
        return [f'The groups inside this population are not put in words. Its people are built people for all adults, re-weighted to the make-up of '
                f'"{g["name"]}: {" or ".join(g["values"])}"; the model is not told that they belong to it. So a party\'s figure in the table above is that of '
                "ordinary built members of the party, counted as often as the party occurs in this group, and not that of the group's own members of the party."]
    if r["type"] == "ordinal":
        s = shares[shares.scheme == "pid3"].set_index("group")
        top = [f'{PARTY[g]} "{r["options"][int(np.argmax(q))]}" ({100 * q.max():.0f}%)' for g in ORDERED["pid3"] if g in s.index
               for q in [s.loc[g, [f"q{k}" for k in range(len(r["options"]))]].to_numpy(float)]]
        return ([f"The model's first answer by party (on new scales in development it was the truly most chosen one about 4 times in 10): {'; '.join(top)}."] if top else []) + \
               ["For a scale the groups are not put in order: the order of groups was checked for two-option questions only."]
    for option, s in (shares.groupby("option", sort=False) if r["type"] == "select_all" else [(None, shares)]):
        label = "Selected" if option is not None else r["options"][0]
        head, verb = (f'"{option}": ', "select it") if option is not None else ("", f'choose "{label}"')
        pct = {(sc, g): 100 * v for sc, g, v in zip(s.scheme, s.group, s.q0)}
        if ("pid3", "Democrat") in pct and ("pid3", "Republican") in pct:
            d, rep = pct[("pid3", "Democrat")], pct[("pid3", "Republican")]
            a, b = ("Democrats", "Republicans") if d >= rep else ("Republicans", "Democrats")
            lines.append(head + (f"{a} {verb} more often than {b}: {max(d, rep):.0f}% against {min(d, rep):.0f}%." if abs(d - rep) > LEVEL_GAP else
                                 f"Democrats and Republicans are about level ({d:.0f}% and {rep:.0f}%): a gap under {LEVEL_GAP:.0f} points is not read as a difference."))
        for scheme, levels in ORDERED.items() if option is None else []:
            pairs = [(PLURAL.get(g, E.LABELS[scheme][g]), pct[(scheme, g)]) for g in levels if (scheme, g) in pct]
            if len(pairs) > 1:
                lines.append(f'{E.NAMES[scheme]}, from most to least "{label}": {ranked(pairs)}.')
    if r["type"] == "select_all":
        lines.append("For a list, only the parties are compared: for age and race groups the order was right in only 62 and 72 of 100 "
                     "pairs on the development list.")
    return lines


def one_sentence(result):
    """The answer in one plain sentence, written from the numbers by a fixed template (no model)."""
    r, shares, flags = result["request"], result["shares"], result["flags"]
    everyone = not r["population"] and not r["population_group"]
    whom = "all US adults" if everyone else f"the population asked for ({who(r)})"
    topic = (f"{r['question']} {r['item']}".strip() if r["type"] == "ordinal" else r["item"] or r["question"])
    total = shares[shares.scheme == "all"]
    with_real = f"with the {flags['real_answers']:.0f} real answers counted in, " if flags["real_answers"] and r["type"] != "select_all" else ""
    if r["type"] == "select_all":
        top = total.sort_values("q0", ascending=False).head(3)
        return (f'Asked "{r["question"]}", {whom} would most often select ' + listing(f'"{o}" ({"about " * (i == 0)}{100 * q:.0f}%)' for i, (o, q) in enumerate(zip(top.option, top.q0)))
                + (", with the real answers counted in" if flags["real_answers"] else "") + ".")
    q = 100 * total.iloc[0][[f"q{k}" for k in range(len(r["options"]))]].to_numpy(float)
    ces = ces_figure(result)
    if r["type"] == "ordinal":
        first, second = np.argsort(-q)[:2]
        s = f'{with_real}for "{topic}" the model puts "{r["options"][first]}" first among {whom} (about {q[first]:.0f}%) and "{r["options"][second]}" second ({q[second]:.0f}%)'
        if not flags["real_answers"]:
            s += "; on new scales its first answer was the truly most chosen one about 3 times in 10, and one of its first two about 6 times in 10"
        if flags["scale_not_trained"]:
            s += "; the model did not train on this set of answer options, so this is a rough guess"
        if ces:
            p = 100 * ces[2][[f"p{k}" for k in range(len(r["options"]))]].to_numpy(float)
            s += f'; in CES {ces[0]} the most chosen answer was "{r["options"][int(np.argmax(p))]}" ({p.max():.0f}%)'
        return s[0].upper() + s[1:] + "."
    s = f'{with_real}about {q[0]:.0f}% of {whom} would answer "{r["options"][0]}" to "{topic}"'
    if len(result["range"]):
        low, high = 100 * result["range"].iloc[0][["low", "high"]].to_numpy(float)
        s += f" (the range that should hold the true figure about {round(10 * r['cover'])} times in 10: {low:.0f}% to {high:.0f}%)"
    party = shares[shares.scheme == "pid3"].set_index("group").q0
    if "Democrat" in party and "Republican" in party and not r["population_group"]:     # see in_words for a population built through its make-up
        d, rep = 100 * party["Democrat"], 100 * party["Republican"]
        a, b = ("Democrats", "Republicans") if d >= rep else ("Republicans", "Democrats")
        s += (f"; {a} more than {b} ({max(d, rep):.0f}% against {min(d, rep):.0f}%)" if abs(d - rep) > LEVEL_GAP else
              f"; Democrats and Republicans about level ({d:.0f}% and {rep:.0f}%)")
    if ces:
        s += f"; CES found {100 * ces[2].p0:.0f}% in {ces[0]}"
    return s[0].upper() + s[1:] + "."


def show(result):
    """Print one result: the plain answer first (one sentence, the shares, the parties), then what is known about it
    (the groups in words, the kind of question with the real CES figure beside the model's, warnings, notes)."""
    r, shares, e = result["request"], result["shares"], result["earlier"]
    labels = ["Selected", "Not selected"] if r["type"] == "select_all" else r["options"]
    q = [c for c in shares.columns if c.startswith("q")]
    pct = lambda t, cols: t.assign(**{c: (100 * t[c]).round(1) for c in cols})
    print("\n" + "=" * 110 + f"\n{r['question']} {r['item']}".rstrip() + f"\nPopulation: {who(r)} ({r['people']} built people)"
          + (f" | real answers used: {r['real_answers']}" if r["real_answers"] else ""))
    print(f"\nIn one sentence: {result['sentence']}")
    if len(result["range"]):
        print(f"\nAnswer for all US adults, in %, with the range that should hold the true figure about {round(10 * r['cover'])} times in 10:")
        print(pct(result["range"], ["share", "low", "high"]).drop(columns="id").to_string(index=False))
    else:
        print("\nAnswer for this population, in %:")
        total = pct(shares[shares.scheme == "all"], q).rename(columns={c: labels[int(c[1:])] for c in q})
        print(total[[c for c in total.columns if c in labels or c == "option"]].to_string(index=False))
    party = shares[shares.scheme.isin(["all", "pid3"])].drop(columns=["id", "scheme"])
    print("By party, in %" + (" (ordinary built members of each party, re-weighted to this group's make-up; not the group's own members of the party):" if r["population_group"] else ":"))
    print(pct(party, q + ["share_of_population"]).rename(columns={c: labels[int(c[1:])] for c in q}).to_string(index=False))
    if result["words"]:
        print("\nIn words:\n" + "\n".join(f"  {line}" for line in result["words"]))
    print("\nAbout this answer:")
    kinds = result["kind"] if isinstance(result["kind"], dict) else {None: result["kind"]}
    if set(kinds.values()) == {None}:
        print("  Kind of question: not checked (lookup.parquet is missing).")
    for kind in dict.fromkeys(kinds.values()):
        which = "" if None in kinds else f" ({listing(repr(o) for o, k in kinds.items() if k == kind)})"
        if kind == ASKED:
            print(f"  Kind of question: asked before in CES{which}. The real figure is shown beside the model's answer, never in place of it.")
        elif kind == NEW_ROW:
            print(f"  Kind of question: a new row of a known grid{which}. The model trained on other rows under the same lead-in, not on this one.")
        elif kind == OTHER_OPTIONS:
            print(f"  Kind of question: asked in CES in these words, with other answer options or another option order{which}. The model trained on it "
                  "in that form. No CES figure is shown because the options differ.")
        elif kind == OTHER_STEM:
            print(f"  Kind of question: this row is one the model trained on, under another lead-in{which}. No CES figure is shown: under another "
                  "lead-in it may be another question.")
        elif kind == NEW:
            print(f"  Kind of question: new{which}. No CES question the model trained on has this wording, this row or this lead-in with these options.")
    for option in kinds if not e.empty else []:
        if kinds[option] != ASKED:
            continue
        one = e if option is None else e[e.option == option]
        asked = one[one.relation != TWIN]
        year, relation = int(asked.year.iloc[0]), asked.relation.iloc[0]
        rows, k = [], [None] if r["type"] != "ordinal" else range(len(labels))
        for scheme, group in [("all", "all")] + [("pid3", g) for g in ORDERED["pid3"]] if not r["population"] and not r["population_group"] else [(None, None)]:
            ces = ces_figure(result, option, scheme, group)
            mine = shares[(shares.scheme == (scheme or "all")) & (shares.group == (group or "all")) & ((shares.option == option) if option is not None else True)]
            if ces and len(mine):
                rows += [{"group": "the population asked for" if scheme is None else group, **({"answer": labels[j]} if j is not None else {}),
                          f"CES {year}": round(100 * ces[2][f"p{j or 0}"], 1), "model": round(100 * mine.iloc[0][f"q{j or 0}"], 1), "respondents in CES": int(ces[2].n)} for j in k]
        head = f"  {'' if option is None else repr(option) + ': '}CES asked this in {listing(map(str, sorted(asked.year.unique())))}; latest: {year}, {relation}."
        if rows:
            what = "" if r["type"] == "ordinal" else f' Share answering "{labels[0]}", in %:'
            print(head + what + "\n" + "\n".join("    " + line for line in pd.DataFrame(rows).to_string(index=False).split("\n")))
        else:
            print(head + " CES has no figure for exactly this population; the figures for all adults and the usual groups are in the result's 'earlier' table.")
        twins = one[(one.relation == TWIN) & (one.scheme == "all")]
        if len(twins):
            print(f"    The same proposal in other words (marked by hand as the same) was asked in {listing(map(str, sorted(twins.year.unique())))}: "
                  f"{100 * twins.p0.iloc[0]:.1f}% of all adults in {int(twins.year.iloc[0])}.")
    for line in result["warnings"]:
        print("  WARNING:", line)
    for line in result["notes"]:
        print("  NOTE:", line)


def about(result):
    """The parts of a result that are not tables of shares, ready to be written as JSON."""
    out = {"id": result["request"]["id"], "sentence": result["sentence"], "kind": result["kind"], "words": result["words"],
           "warnings": result["warnings"], "notes": result["notes"], "flags": result["flags"], "request": result["request"]}
    out["earlier"] = json.loads(result["earlier"].to_json(orient="records"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="folder of the fine-tuned model (adapter and config.json, written by train.py)")
    ap.add_argument("interim", help="folder with population.npz (and level_prior.json, lookup.parquet, makeup.json)")
    ap.add_argument("--question"); ap.add_argument("--item", default=""); ap.add_argument("--options", nargs="+")
    ap.add_argument("--type", choices=["binary", "ordinal", "select_all"])
    ap.add_argument("--year", type=int, help="accepted and not used: the prompt names no year")
    ap.add_argument("--population", nargs="*", default=[], help='e.g. "Party=Republican" "Age=18-29,30-44" or "Union member=Current member"')
    ap.add_argument("--real-answers", nargs="+", type=float, help="real answers to this question: one count per option")
    ap.add_argument("--real-answers-by-party", nargs="+", help='real answers by party, one count per option: "Democrat=20,5" "Republican=6,14"')
    ap.add_argument("--file", help="JSON file with a list of requests"); ap.add_argument("--out", help="prefix for the output tables")
    ap.add_argument("--agents", type=int, default=1000, help="built people per request (default 1000)")
    ap.add_argument("--one-order", action="store_true", help="ask each question once, options as given (half the time; the "
                    "default asks in both option orders and averages)")
    args = ap.parse_args()
    if args.file:
        requests = json.loads(pathlib.Path(args.file).read_text())
    else:
        assert args.question and args.options, "give --question and --options, or --file"
        population = {k: v.split(",") for k, v in (p.split("=", 1) for p in args.population)}
        by_party = {k: [float(x) for x in v.split(",")] for k, v in (p.split("=", 1) for p in args.real_answers_by_party or [])}
        requests = [{"question": args.question, "item": args.item, "options": args.options, "type": args.type, "year": args.year,
                     "population": population, "real_answers": by_party or args.real_answers}]
    predictor = Predictor(args.run, args.interim, agents=args.agents, both_orders=not args.one_order)
    keys = {"id", "question", "item", "options", "type", "year", "population", "real_answers", "cover"}
    results = []
    for i, r in enumerate([requests] if isinstance(requests, dict) else requests):      # one bad request does not lose the others
        try:
            if not r.get("question") or not r.get("options"):
                raise ValueError('a request needs "question" and "options" (a list of 2 to 8 answer options)')
            result = predictor.predict(**{"id": i, **{k: v for k, v in r.items() if k in keys}})
        except (ValueError, AssertionError, KeyError, TypeError) as e:
            print(f"\nRequest {r.get('id', i)!r} was not answered: {e}")
            continue
        if set(r) - keys:
            result["warnings"].append(f"Keys of the request that the tool does not know and did not use: {sorted(set(r) - keys)}.")
        results.append(result)
    for result in results:
        show(result)
    if args.out and results:
        pd.concat([r["shares"] for r in results]).to_csv(f"{args.out}_shares.csv", index=False)
        pd.concat([r["range"] for r in results]).to_csv(f"{args.out}_range.csv", index=False)
        pathlib.Path(f"{args.out}_about.json").write_text(json.dumps([about(r) for r in results], indent=1, default=str))
        print(f"\nwrote {args.out}_shares.csv, {args.out}_range.csv and {args.out}_about.json")


if __name__ == "__main__":
    main()
