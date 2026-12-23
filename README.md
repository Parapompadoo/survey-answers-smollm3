# Predicting how groups answer survey questions they were never asked

A small open language model (SmolLM3-3B-Base, 3 billion parameters, with a LoRA adapter), fine-tuned on the Cooperative
Election Study (CES) 2022 to 2024, a large US survey of political attitudes. A description of who is answering and a
survey question go in; the share choosing each option comes out. One model answers for a person, a group or all US
adults: it is shown more or fewer lines about who is answering.

```
Survey of American adults.

Respondent
Party: Republican

Question: On the issue of gun regulation, do you support or oppose a proposal that would do the following? Ban assault rifles
A. Support
B. Oppose
Answer:
```

The model's probabilities of the letters `A` and `B` are its answer. It is trained so that they equal the real shares
(33% of Republicans support this proposal).

## What it is good for

**Telling who is for and who is against a proposal it has never seen.** The test: 24 support/oppose questions from
blocks of the survey that were kept out of training, set aside, and scored once after the method was fixed.

| On the 24 unseen questions | Fine-tuned model | The same model before fine-tuning | Best baseline without fine-tuning | A constant guess |
|---|---|---|---|---|
| Right party ahead (which of Democrats and Republicans is more in favour) | **23 of 24** | 63% | 90% | 38% |
| Who error: how far off the differences between the parties are, in points | **3.6** | 12.6 | 8.1 | 13.6 |
| Error for Democrats, Independents and Republicans, in points | **10.0** | 17.0 | 14.7 | 18.7 |

The best baseline is the same model before fine-tuning with a linear correction fitted on the trained questions. The
constant guess is each group's average answer over the trained questions. The who error is the error left for the
parties once the answer for all adults is set to the truth: it measures the differences between groups alone.

Three of the 24 questions, as the share who support (true → model):

| Unseen question | Democrats | Independents | Republicans |
|---|---|---|---|
| Permanent resident status for children of immigrants brought to the US by their parents | 90 → 88 | 70 → 72 | 49 → 49 |
| Raise the corporate income tax rate from 21 percent to 28 percent | 83 → 76 | 54 → 49 | 33 → 33 |
| Repeal the Affordable Care Act | 19 → 24 | 42 → 47 | 67 → 72 |

These are three it gets right. Over all 24, half are within 8 points for the parties, and the worst is 30 points off
(section 5).

- **Groups come out in the right order.** Of the pairs of groups that truly differ by more than 5 points, the model has
  the right one ahead in 98% for parties, 99% for age groups, 98% for education levels and 90% for race groups
  (measured on the 48 development questions).
- **This is what fine-tuning taught it.** Before fine-tuning, the same model through the same pipeline has no party
  pattern: a who error of 12.6, where giving every party the same answer gives 12.9. After: 3.6. It is closer than the
  model before fine-tuning for 21 of the 22 single groups (each party, race, age band, education level, gender, region).
- **It holds across subjects and across test sets.** It is ahead of the best baseline in all four blocks of questions
  (by 2.1 to 6.6 points), and the 48 questions used during development give the same picture (10.3 points for the
  parties, who error 3.9, right party ahead on 47 of 47).
- **It makes a small real sample go further.** Given real answers by party, about 80 interviews with the model give
  party results as exact as about 165 interviews without it (simulated on held-out questions).
- **It reads the question, not the layout.** With the answer options in reverse order the error is the same (11.4
  against 11.8 points), and option names it never trained on move it by 0.3 points or less.
- **It is small and cheap.** An open 3-billion-parameter model with an adapter of 121 MB; one training takes about 80
  minutes on a free GPU.

## What you can use it for

| Use | How well | |
|---|---|---|
| Which party is more in favour of a new proposal | Right on 23 of 24 unseen questions | Yes |
| Which of two groups (by party, age, education, race) is more in favour | 90 to 99% of the pairs that truly differ by more than 5 points | Yes |
| A first estimate for a population you define (for example Republicans under 45), with the groups inside it | Single groups are 9 to 11 points off on a new proposal; the comparison between groups is the reliable part. Narrower populations were not scored | As a first estimate |
| Spreading a small real sample over the groups | About half the interviews for the same accuracy on the parties | Yes |
| Looking up what CES found for a wording it asked before | The real figure is printed beside the model's answer | Yes |
| Which of two proposals is the more popular | About 7 in 10 pairs | Roughly |
| The overall percentage for a new proposal; whether a majority supports it | Not better than a constant guess | Not without real answers (section 5) |

## How it was evaluated

- **On questions the model never saw, held out strictly.** CES asks proposals in blocks under one lead-in. Whole blocks
  are held out, with every year and every rewording of their proposals, so no near-copy of a test question is in
  training.
- **A locked test set, scored once.** Two of the five parts of the questions were set aside until the method was fixed
  and then scored once, with the expected ranges written down beforehand. They agree with the development questions
  (10.0 against 10.3 points for the parties; who error 3.6 against 3.9).
- **Baselines that had the same information.** The same model before fine-tuning, through the same prompt and
  pipeline; that model with a fitted correction; a constant; a yardstick that knows the overall answer and no
  pattern; a large model as a reference.
- **A yardstick for chance.** Two trainings of the same recipe differ by up to 1.4 points for the parties (0.6 on the
  who error, 1.6 for all adults). A smaller difference is not counted as a finding.
- **The error split in two:** how popular a proposal is overall, and who differs from whom. This is what shows where
  the model is strong and where it is not.
- **Every block and every group on its own,** not only averages: four blocks of questions, 22 single groups, 24
  party-by-ideology cells.
- **Checks that the model uses what it is given:** options reversed, other option names, and each person given
  someone else's description (the model can then no longer tell supporters from opponents).
- **Recomputed independently.** The headline numbers were reproduced by a second scorer, written from the definitions
  alone.

Where to read more:

- `RESULTS.md`: every result in tables, by block of questions and group by group, and why the overall level is not learned.
- `DESIGN.md`: each design decision with the experiment behind it (why 1,000 built people, why shares as the target, what was tried against each failure).
- `WRITEUP.pdf` (two pages): the approach, the results, how far to trust them, what I would do next.
- The rest of this file: how to use the files, how it works, and where it falls short (section 5).

## 1. The files

| File | What it is |
|---|---|
| `WRITEUP.pdf` | The approach, what was found, how far to trust it (two pages). `WRITEUP.md` is the same text as Markdown |
| `RESULTS.md` | Every result in tables: by block of questions, group by group, by kind of question, the range, what did not help |
| `DESIGN.md` | Each design decision, the experiment behind it and what it showed; each failure and what was tried against it |
| The checkpoint (a download, section 2) | The fine-tuned adapter in two forms, and four small files `predict.py` reads |
| `scripts/predict.py` | **Use the model:** a question and a population in; shares, a range and plain words out |
| `scripts/requests_example.json` | Six example requests |
| `scripts/etlib.py` | Shared code: the prompt, reading the option probabilities, the built population, the range |
| `scripts/attitudes.py`, `formats.py` | Which CES questions are used and how respondents are coded; other true forms of a question |
| `scripts/to_parquet.py`, `stata_meta.py`, `extract_docs.py`, `build_codebook.py`, `inventory.py`, `build_items.py`, `build_cells.py`, `build_dollar.py`, `build_lookup.py` | The data tables, in the order they run |
| `scripts/train.py`, `export_pt.py` | Training; the `.pt` copy of an adapter |
| `scripts/evaluate.py`, `evalkit.py`, `two_errors.py`, `breakdown.py` | Scoring a run on the questions it did not train on; the same scores group by group |
| `scripts/baselines.py`, `probe_lm.py`, `probe_direct.py`, `structured_readout.py` | The baselines of the results table |
| `requirements.txt`, `LICENSE` | Packages; the licence of the code (Apache 2.0) |

## 2. Use the model

```
pip install -r requirements.txt        # Python 3.9+
# download the checkpoint folder: https://www.kaggle.com/models/agrtanay/smollm3-survey-answers (PyTorch, variation "default"); unpack it as checkpoint/
python scripts/predict.py checkpoint checkpoint \
    --question "On the issue of gun regulation, do you support or oppose a proposal that would do the following?" \
    --item "Ban assault rifles" --options Support Oppose
python scripts/predict.py checkpoint checkpoint --file scripts/requests_example.json --out answers
```

- The folder is given twice: as the adapter (`adapter_model.safetensors`, `adapter_config.json`, `config.json`;
  `adapter.pt` is the same weights as one file), and as the folder of the small files (`population.npz`,
  `level_prior.json`, `lookup.parquet`, `makeup.json`). No CES file is needed. The base model (6 GB) is downloaded
  from Hugging Face on first use.
- Meant for a GPU: on one T4 a two-option request takes about a minute and a half (1,000 built people, each asked in
  both option orders). `--agents 250` takes a quarter of that; it gave the same error for all adults and the parties,
  and noisier small groups. Without a GPU, use `--agents 250` or fewer.
- A model you trained yourself (section 3) is used the same way: `python scripts/predict.py runs/final data/interim
  ...`. That data folder has no `level_prior.json`, so the range uses a default width, and the tool says so.
- **The checkpoint has trained on every question**: all 149 CES 2022 to 2024 attitude questions of my selection
  (the 139 of the write-up and ten proposals a filter had dropped), and every respondent. If your test questions are
  among them, it has seen them. The scores in the write-up come from models trained with a part of the questions, or
  one year, held out.

**The request** is structured: flags, or one entry of a JSON list (`--file`).

| Key | Meaning |
|---|---|
| `question` (required) | The wording as fielded. For a grid of proposals: the lead-in |
| `item` | The row of the grid ("Ban assault rifles"); leave out for a single question |
| `options` (required) | The answer options in order, 2 to 8 |
| `type` | `binary`, `ordinal` (a scale) or `select_all` (a tick-list; must be named). Otherwise inferred from the options |
| `population` | Leave out for all US adults. Otherwise `{"Party": "Republican", "Age": ["18-29", "30-44"]}`; as flags: `--population "Party=Republican" "Age=18-29,30-44"` (values are split at commas, so a value that holds a comma, such as an income band, needs a request file) |
| `real_answers` | Optional counts of real answers to this question, one per option (a tick-list: one `[selected, not selected]` pair per option, in a request file) |
| `id` | Optional name of the request, written to the `--out` files |

Give the wording as fielded, with the lead-in in `question` and the row in `item`: the model trained on that form.
The shares do not depend on the order of the options; the earlier CES figure is shown only when the options are in
the CES order.

| Population field | Values |
|---|---|
| Party | Democrat, Republican, Independent, Other or not sure |
| Ideology | Very liberal, Liberal, Moderate, Conservative, Very conservative, Not sure |
| Age | 18-29, 30-44, 45-64, 65 or older |
| Gender | Man, Woman, Non-binary or other |
| Race | White, Black, Hispanic, Asian, Other or multiracial |
| Education | High school or less, Some college or two-year degree, Four-year college degree, Postgraduate degree |
| Region | Northeast, Midwest, South, West |
| Family income | Under $30,000, $30,000-$59,999, $60,000-$99,999, $100,000 or more, Not stated |
| Born-again Christian | Yes, No, Not stated |
| Area | City, Suburb, Town, Rural area, Other |

Fifteen further CES fields can define a population, one per request, for example `{"Union member": "Current member"}`
or `{"Vote for President in 2020": "Donald Trump"}` (all of them, with their values, are in `makeup.json`). The model
is not shown these fields: such a population is built through its make-up on the ten attributes, and the answer says
so. It shows what that make-up explains, which was between nothing and a half of what sets such a group apart. A
field the tool does not know is left out with a warning; an unknown value of a known field stops that request
with the list of valid ones.

**What comes back.** The final model's answer to the second example request, a proposal that is not in CES (run with
`--agents 250`; five more lines of "In words" are left out here):

```
Do you support or oppose each of the following proposals? Require solar panels on all newly built homes
Population: all US adults (250 built people)

In one sentence: About 57% of all US adults would answer "Support" to "Require solar panels on all newly built homes" (the range that should hold the true figure about 8 times in 10: 41% to 73%); Democrats more than Republicans (80% against 32%).

Answer for all US adults, in %, with the range that should hold the true figure about 8 times in 10:
 answer  share  low  high
Support   57.2 40.8  73.2
 Oppose   42.8 26.8  59.2
By party, in %:
         group  share_of_population  Support  Oppose
           all                100.0     57.2    42.8
      Democrat                 32.7     79.8    20.2
   Independent                 27.4     57.1    42.9
Other/not sure                 11.7     56.2    43.8
    Republican                 28.2     31.6    68.4

In words:
  Democrats choose "Support" more often than Republicans: 80% against 32%.
  Party, from most to least "Support": Democrats (80%), then Independents (57%), then Republicans (32%).

About this answer:
  Kind of question: a new row of a known grid. The model trained on other rows under the same lead-in, not on this one.
```

- The range is given for all US adults only. For a wording CES asked, the real CES figure is printed beside the
  model's. Warnings and notes say where the tool is known to be weak.
- `--out NAME` writes `NAME_shares.csv`, `NAME_range.csv` and `NAME_about.json`. The shares file has one row per
  group inside the population, with the columns `id, scheme, group, share_of_population, q0, q1, ...`: `q0`, `q1`,
  ... are the options in the order given, as fractions (for a tick-list there is a column `option`, and `q0` is the
  share who select it). `scheme` and `group` are codes: `all`; `pid3` (party); `pid3xideo5` (party by ideology, 1 very
  liberal to 5 very conservative, 6 not sure); `age4`; `race5`; `educ4`; `gender`; `region`.
- As a library, with `scripts/` on the Python path: `from predict import Predictor`; `P = Predictor(folder, folder,
  agents=1000)`; `P.predict(question, options, item=..., population=..., real_answers=...)` returns the same as a
  dict.

**Real answers.** `--real-answers 31 19` (one count per option) are added like further interviews, and the range
narrows. By party, for a two-option question: `--real-answers-by-party "Democrat=20,5" "Republican=6,14"`.

**In short, how far to trust it** (section 5; write-up, sections 4 and 5): for a support/oppose question, trust which party is
more in favour and the order of groups; for a tick-list, the side of each party only; read the share for all adults
with its range; do not rely on the percentages of a scale.

## 3. Reproduce it

**Data.** For each year download from the Harvard Dataverse (2022: doi:10.7910/DVN/PR4L8P; 2023:
doi:10.7910/DVN/JQJTCC; 2024: doi:10.7910/DVN/X11EP6) the data as CSV (2023: `.tab`) and as Stata `.dta`, and the
questionnaires. Name the files as below; rename where a download differs (the 2023 questionnaire comes with spaces
in its name, and the 2023 `.dta` is the original-format download of the `.tab` file):

- `data/raw/ces2022/`: `CCES22_Common_OUTPUT_vv_topost.csv` and `.dta`, `ces22_common_pre_qx.pdf`, `ces22_common_post_qx.pdf`
- `data/raw/ces2023/`: `CCES23_Common_OUTPUT.tab` and `.dta`, `CES_2023_CC_Questionnaire.pdf`
- `data/raw/ces2024/`: `CCES24_Common_OUTPUT_vv_topost_final.csv` and `.dta`, `CCES24_Common_pre.docx`, `CCES24_Common_post.docx`

```
mkdir -p data/interim                                    # the tables: CPU, about a minute
python scripts/to_parquet.py data/raw data/interim
python scripts/stata_meta.py data/raw/ces2022/CCES22_Common_OUTPUT_vv_topost.dta       data/interim/ces2022_meta.json
python scripts/stata_meta.py data/raw/ces2023/CCES23_Common_OUTPUT.dta                 data/interim/ces2023_meta.json
python scripts/stata_meta.py data/raw/ces2024/CCES24_Common_OUTPUT_vv_topost_final.dta data/interim/ces2024_meta.json
python scripts/extract_docs.py data/interim/docs_txt data/raw/ces2022/ces22_common_pre_qx.pdf \
    data/raw/ces2022/ces22_common_post_qx.pdf data/raw/ces2023/CES_2023_CC_Questionnaire.pdf
python scripts/build_codebook.py data/raw data/interim data/interim/docs_txt
python scripts/inventory.py data/interim
python scripts/build_items.py data/interim     # items.csv: 139 questions (240 question-years), their grids, the five parts
python scripts/build_cells.py data/interim     # cells.parquet: the true weighted shares by group
python scripts/build_dollar.py data/interim    # items_dollar.csv: ten proposals a filter had dropped; only the final model trains on them
python scripts/build_lookup.py data/interim    # lookup.parquet and makeup.json, which predict.py reads
```

**Train** (one T4 with 16 GB; `train.py` has the recipe as its defaults, the flags say what is held out):

```
python scripts/train.py data/interim --out runs/core_f3 --heldout-fold 3          # one of the five parts of the questions (0-2 development, 3-4 locked)
python scripts/train.py data/interim --out runs/core_y2022 --heldout-year 2022    # one year held out
python scripts/train.py data/interim --out runs/final --final --n-examples 40000 --probe-every 4000   # the published checkpoint
python scripts/export_pt.py runs/final --check                                    # a .pt copy of the adapter
```

**Score** a run on the questions it did not train on (meant for a GPU). One call asks in one option order; the
answer that ships is the mean of both, which `two_errors.py` takes when two files are joined by a comma:

```
python scripts/evaluate.py data/interim runs/core_f3 --unlock-test
python scripts/evaluate.py data/interim runs/core_f3 --reverse-options --unlock-test
python scripts/two_errors.py data/interim --unlock-test \
    "fine-tuned=data/interim/preds/finetuned/core_f3_a1000.parquet,data/interim/preds/finetuned/core_f3_reversed_a1000.parquet"
```

Parts 3 and 4 are the locked test and need `--unlock-test`; parts 0 to 2 do not. In `two_errors.py` every argument
is `label=files`; a `+` joins runs of different parts, and several labels are printed side by side. For a quick look
add `--limit-questions 8 --agents 40` to `evaluate.py`; the files then end in `_a40.parquet` (a file is named by its
run and `--agents` only, so a quick look with the same `--agents` overwrites the full one).

**The baselines** of the results table (each writes a prediction file that `two_errors.py` scores like the others):

```
python scripts/baselines.py data/interim                                  # the training average ("knows nothing") -> preds/baselines/knows_nothing.parquet
python scripts/train.py data/interim --out runs/untrained_f3 --heldout-fold 3 --n-examples 0   # the base model as a run
python scripts/evaluate.py data/interim runs/untrained_f3 --unlock-test   # scored like any run (the write-up's row: this one option order)
python scripts/probe_lm.py data/interim HuggingFaceTB/SmolLM3-3B-Base     # the base model's raw answers -> preds/zeroshot/SmolLM3-3B-Base.parquet
python scripts/structured_readout.py data/interim SmolLM3-3B-Base         # the corrected base model -> preds/baselines/SmolLM3-3B-Base_corrected.parquet
```

**The table of the write-up** is on the 24 support/oppose questions of parts 3 and 4. Train and score `core_f4` and
`untrained_f4` as above with `--heldout-fold 4`, then (with `P=data/interim/preds/finetuned`):

```
python scripts/two_errors.py data/interim --unlock-test \
    "fine-tuned=$P/core_f3_a1000.parquet,$P/core_f3_reversed_a1000.parquet+$P/core_f4_a1000.parquet,$P/core_f4_reversed_a1000.parquet" \
    "base model=$P/untrained_f3_a1000.parquet+$P/untrained_f4_a1000.parquet" \
    "corrected base model=data/interim/preds/baselines/SmolLM3-3B-Base_corrected.parquet" \
    "training average=data/interim/preds/baselines/knows_nothing.parquet"
```

**Group by group** (`RESULTS.md`, sections 3 and 4): the same files given to `breakdown.py` print the error of every
single group (each party, race, age band, education level, gender, region, party by ideology) and how far the answer
for all adults follows the truth from question to question:

```
python scripts/breakdown.py data/interim --unlock-test \
    "fine-tuned=$P/core_f3_a1000.parquet,$P/core_f3_reversed_a1000.parquet+$P/core_f4_a1000.parquet,$P/core_f4_reversed_a1000.parquet" \
    "base model=$P/untrained_f3_a1000.parquet+$P/untrained_f4_a1000.parquet" \
    "training average=data/interim/preds/baselines/knows_nothing.parquet"
```

The development figures are the same with parts 0, 1 and 2 and without `--unlock-test`. A second corrected baseline,
on another small model (17.1 points for the parties on the locked questions): `probe_lm.py` and `probe_direct.py ...
chat` with `Qwen/Qwen2.5-1.5B-Instruct`, then `structured_readout.py data/interim Qwen2.5-1.5B-Instruct
Qwen2.5-1.5B-Instruct_chat` (-> `Qwen2.5-1.5B-Instruct_direct_corrected.parquet`).

What this set does not hold:
- The checkpoint itself was trained by a longer `train.py` with further switches, which also ran the side experiments
  the write-up names (on request). Its `config.json` lists those switches. The `train.py` here is that script cut down
  to the recipe. I checked that it draws exactly the same training examples (by hash, for the final-model line too).
- The split of the year test into wordings asked before and new ones. For a run with a year held out read the table
  of `two_errors.py`: the one `evaluate.py` prints weights a question by the number of years CES asked it.
- The large model, which was asked by hand.
- The fit of `level_prior.json` (how wide the range is), made on my development predictions. A run trained by the
  commands above has none, and `predict.py` then uses a default width and says so.

## 4. How it works

**The prompt** (`etlib.make_prompt`, the only place a prompt for the fine-tuned model is written). The model answers with the probabilities of
the option letters. A line that is not known is left out; with none, the block reads `(no details given)`.

```
Survey of American adults.

Respondent
Party: Republican
Age: 45-64

Question: On the issue of gun regulation, do you support or oppose a proposal that would do the following? Ban assault rifles
A. Support
B. Oppose
Answer:
```

**Training** (`train.py`). One example is a real respondent's record with some of the ten lines hidden (none shown
15%, one 20%, party and ideology 10%, all ten 25%, a random subset 30%), and a question. The target is the weighted
share, among the training respondents of that year who match what is shown, choosing each option; the loss is the
cross-entropy over the option letters. A third of the examples show the question in another true form
(`formats.py`). LoRA of rank 16 on SmolLM3-3B-Base, 30,000 examples in one pass, learning rate 1e-4.

**A population's answer** (`predict.py`; `evaluate.py` does the same for scoring). 1,000 people are drawn from a
table over all profiles, fitted so that it matches CES on every pair of the ten attributes (`etlib.Population`); every
party-by-ideology cell gets at least 30 people, with weights that keep the totals right. Each person is asked in both
option orders and the two answers are averaged. The probabilities are added up, with the weights, for the population
and for every group inside it.

**The range**, for all adults only. The answer is treated as a poll of about 15 people, the number that makes the
true answers of held-out questions most likely, and the range is the middle 80% of the matching Beta distribution.
Real answers are added to that poll as further interviews.

**Beside the answer**, by code and never by the model: the kind of question, by exact match of the wording against
the trained questions; the earlier CES figure for a wording asked before; the sides and the order of groups in words.

## 5. Where it falls short

- **How popular a new proposal is overall.** For all adults, with no group named, the model is 9.2 points off on the
  24 unseen questions; a constant guess is 11.1 off and the model before fine-tuning 9.8. Two trainings differ by up to
  1.6, so it is not shown to beat a constant. Its answers stay near the average of what it trained on: they run from 41%
  to 72% where the truth runs from 16% to 91% (development questions).
- **Proposals nearly everyone supports.** Letting the government negotiate drug prices has 86% support, with the
  parties 18 points apart. The model says 66%, with the parties 39 apart.
- **The worst of the 24.** Prohibiting travel to another state for an abortion has 20% support; the model says 49%.
- **Scales** (four to eight ordered options) are the weakest kind of question: 19 points.
- **People whose party and ideology pull apart** (liberal Republicans, very conservative Democrats): worse than before
  fine-tuning.
- **A wording CES asked before.** Copying the earlier result is 1.7 points off, the model 3.1.
- **Why the overall level is not learned.** Who differs from whom is one rule repeated in every question. How popular a
  proposal is, is one number per question, so for that the training set is about a hundred examples. More in
  `RESULTS.md`, section 4; what was tried and did not help, section 9.
- **What the tool does about it.** For all adults it prints a range as wide as a poll of 15 people (it held the truth
  77% of the time on development questions and 82.5% on the locked ones). It can take in real answers. For a wording
  asked before it prints the earlier figure.
- **How much evidence this is.** 72 support/oppose questions in nine blocks of one survey, 24 of them locked; one
  training per locked part. The published checkpoint is trained on every question, so the scores come from models
  trained with the tested questions held out.

## 6. Compute

One training of the recipe takes about 80 minutes on one free Kaggle T4 (16 GB; 75 to 86 across the runs). The
published checkpoint, with 40,000 examples, took 101 minutes. The experiments around it, the locked scoring and the
final model took 22 GPU sessions in all, on free tiers (Kaggle, Colab and free cloud credit), nothing paid.

## 7. Data and licence

No survey data is in this repository: the scripts read the public CES files, which you download yourself (section 3).
Data: Cooperative Election Study Common Content 2022, 2023 and 2024 (Harvard Dataverse, doi:10.7910/DVN/PR4L8P,
doi:10.7910/DVN/JQJTCC, doi:10.7910/DVN/X11EP6). Base model: `HuggingFaceTB/SmolLM3-3B-Base` (Apache 2.0). The code
here is under the Apache 2.0 licence (`LICENSE`).
