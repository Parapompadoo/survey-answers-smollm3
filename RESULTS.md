# Results

Every result behind the two-page write-up, in tables. Each section has one table and a few lines on how to read it.

**Words used here**

- **Error**: the distance between the predicted and the true percentage, in points. 51% predicted where 60% is true is 9 points. For a scale it is half the summed distance over the options ("of 100 people, how many are put in the wrong box"). A question asked in several years counts once.
- **All adults**: the share among everyone, with no group named. **The parties**: the mean of the errors for Democrats, Independents and Republicans.
- **Who error**: the error left for a group once the answer for all adults is set to the truth. It shows whether the model knows who differs from whom, apart from how popular the proposal is. Nobody receives this number; it is a diagnosis.
- **Grid**: a block of proposals CES asks under one lead-in. Whole grids are held out of training together.
- **Locked questions**: 24 support/oppose questions in four grids, set aside and scored once after the method was fixed. **Development questions**: 48 in five other grids, on which every choice was made.
- **Two trainings differ by**: training the same recipe twice gives slightly different models: up to 1.6 points for all adults, 1.4 for the parties, 0.6 on the who error (measured on development questions). A smaller difference between two methods is not counted as a finding.

## 1. The main table

Support/oppose questions the model never trained on. Baselines are on the 24 locked questions.

| | The parties | Who error | Right party ahead | All adults |
|---|---|---|---|---|
| **Fine-tuned model, locked questions (24)** | **10.0** | **3.6** | **23 of 24** | **9.2** |
| Fine-tuned model, development questions (48) | 10.3 | 3.9 | 47 of 47 | 9.2 |
| Base model (before fine-tuning, same prompt and pipeline) | 17.0 | 12.6 | 63% | 9.8 |
| Corrected base model (its answers passed through a linear correction fitted on the trained questions) | 14.7 | 8.1 | 90% | 11.0 |
| The same correction on a second small model (Qwen2.5-1.5B-Instruct) | 17.1 | 10.2 | 72% | 12.5 |
| Training average (each group's average answer over the trained questions; the same for every new question) | 18.7 | 13.6 | 38% | 11.1 |
| True answer for all adults given to every party (a yardstick, not a method) | 12.9 | 12.9 | | 0 |
| Reference only: a large model asked from memory (the CES results were public before it was trained) | 5.2 | 2.5 | 100% | 4.9 |

- **The parties:** 10.0 against 14.7 for the best small-model baseline. The lead of 4.7 points is more than three times what two trainings differ by. Question by question, the fine-tuned model is closer than both corrected baselines on 15 of the 24.
- **All adults:** 9.2 against 11.1 for the training average is a difference of 1.9, where two trainings differ by 1.6. Not shown. Question by question it is closer than the constant on 14 of 24.
- **The locked questions say what the development questions said,** with nothing changed in between.

## 2. By grid

The 24 locked questions, grid by grid.

| Grid (questions) | The parties: fine-tuned | The parties: best corrected baseline | All adults: fine-tuned | All adults: training average |
|---|---|---|---|---|
| Health care and housing (8) | 8.7 | 10.8 | 8.6 | 13.0 |
| Immigration (5) | 6.8 | 12.6 | 5.6 | 10.5 |
| State policies on gender and sexuality (9) | 14.1 | 16.8 | 12.7 | 11.4 |
| Taxes (2) | 4.5 | 11.2 | 4.3 | 3.0 |

- For the parties the model is ahead in all four grids.
- For all adults it is better than the constant in two grids and worse in two.
- On the hardest grid (gender and sexuality) the yardstick "true answer for all adults given to every party" is at 12.8 and beats the model (14.1). There, not knowing how popular a proposal is costs more than the whole party pattern is worth.

## 3. Group by group

The 24 locked questions, every single group. "No pattern" is the error of giving the group the true answer for all adults: it shows how far the group differs from everyone, and so how much there is to learn.

| Group | Fine-tuned | Base model | Who error (fine-tuned) | No pattern |
|---|---|---|---|---|
| All adults | 9.2 | 9.8 | | |
| Democrats | 8.5 | 20.5 | 4.2 | 17.4 |
| Independents | 10.3 | 10.8 | 2.1 | 2.0 |
| Republicans | 11.1 | 19.8 | 4.5 | 19.4 |
| White | 9.3 | 10.3 | 1.6 | 2.1 |
| Black | 11.1 | 12.8 | 5.2 | 7.0 |
| Hispanic | 9.6 | 11.2 | 3.7 | 4.1 |
| Asian | 10.3 | 11.6 | 3.4 | 5.8 |
| Other or multiracial | 9.5 | 10.4 | 2.0 | 2.3 |
| Age 18-29 | 9.3 | 12.8 | 5.1 | 8.0 |
| Age 30-44 | 8.7 | 10.4 | 2.4 | 3.9 |
| Age 45-64 | 10.7 | 10.9 | 2.1 | 3.5 |
| Age 65 or older | 10.6 | 12.1 | 4.2 | 6.3 |
| High school or less | 10.2 | 9.4 | 3.2 | 4.1 |
| Some college | 9.6 | 10.4 | 0.9 | 0.8 |
| Four-year degree | 8.7 | 11.1 | 2.8 | 3.2 |
| Postgraduate | 8.6 | 13.5 | 4.4 | 6.7 |
| Men | 9.0 | 9.7 | 2.0 | 2.7 |
| Women | 9.7 | 10.8 | 1.8 | 2.2 |
| Northeast | 9.2 | 10.3 | 1.4 | 2.8 |
| Midwest | 8.9 | 9.9 | 0.9 | 1.1 |
| South | 9.7 | 9.9 | 1.3 | 2.4 |
| West | 9.2 | 10.6 | 2.0 | 2.8 |

- **The error a user receives is nearly flat across groups** (8.5 to 11.1). Most of every group's error is the shared miss on how popular the proposal is.
- **The party pattern is learned far better than the demographic one.** For the two parties the who error is about a quarter of "no pattern" (4.2 of 17.4; 4.5 of 19.4). For Black respondents and the youngest it is still about two thirds (5.2 of 7.0; 5.1 of 8.0).
- **Groups come out in the right order.** Of the pairs of groups that truly differ by more than 5 points, the model has the right one ahead in 98% for parties, 99% for age groups, 98% for education levels and 90% for race groups (development questions).
- **Against the base model, fine-tuning is ahead in 21 of the 22 groups** (not for "high school or less"), and in all 22 on the development questions.
- **A weak spot: people whose party and ideology pull apart.** Among the 24 party-by-ideology cells the error runs from 7.2 (very liberal Democrats) to 14.0, with one cell at 19.2 (very liberal Republicans, 119 respondents). The model is worse than the base model for liberal Republicans (12.9 against 9.2), very liberal Republicans (19.2 against 12.9) and very conservative Democrats (9.8 against 9.0), and on the development questions too. These cells have 100 to 400 respondents, so their true figures are themselves less exact.

## 4. Why the overall level is not learned

What fine-tuning changes in the answer for all adults (before → after; "before" is the base model through the same prompt and pipeline):

| | Development (48) | Locked (24) |
|---|---|---|
| Error, points | 11.4 → 9.2 | 9.8 → 9.2 |
| Mean predicted support (the truth: 59.3 and 59.6) | 64.8 → 59.2 | 61.3 → 56.5 |
| Pairs of proposals put in the right order of popularity | 68% → 70% | 67% → 73% |
| Points the answer moves per 10 points of truth | 1.6 → 2.8 | 1.9 → 3.6 |
| Answers run from … to … (the truth: 16 to 91, and 20 to 86) | 50 to 84 → 41 to 72 | 48 to 73 → 40 to 70 |

- **The average is learned** (exact in development), **the order hardly improves, and the size is not learned**: the model's answers stay near the average of what it trained on. Letting the government negotiate drug prices has 86% support; the model says 66%. Prohibiting travel to another state for an abortion has 20%; the model says 49%.
- **Why.** Who differs from whom is one regularity that repeats in every question, and every respondent is evidence for it: a dozen training questions already teach most of it. How popular a proposal is, is one number per question. For that, the training set is about a hundred examples, however many respondents answered, and those hundred share no rule that can be read off the wording: among the gun proposals, background checks on all gun sales have 91% support and making concealed-carry permits easier 40%.
- **Staying near the average is the correct answer under that ignorance.** Any honest loss rewards it. Stretching the answers afterwards made them worse (9.2 to 10.4).
- **The design can hold a level.** On questions it trained on, the model comes back to within 2 to 3 points. The level is learned where there is a label; it does not carry to a new question.
- **What moved it and what did not.** Not: a larger adapter, more examples, 170 further CES questions, further facts about people (section 9). Yes: an earlier result for the same wording (section 6) and a few real answers (section 8). Both are information about the question that comes from outside the model.
- **Two choices of this design contribute.** People are described by demographics, which are the same for every question and so say nothing about a question's level. And whole grids are held out, the strictest form. Not tested: a respondent's own answers to other questions in the prompt, attitude questions from other surveys, a larger base model.

## 5. Other kinds of question

Locked questions; all adults / the parties.

| Kind | Fine-tuned | Training average | Other reference |
|---|---|---|---|
| Options of a tick-list (16, in two lists) | 9.4 / 10.1 | 14.8 / 16.3 | Base model: 51.6 / 51.2 (it says "Selected" for about four in five people, whatever the option) |
| Scales (14, with four to eight ordered options) | 18.8 / 20.3 | 24.1 for all adults | An equal split over the options: 26.1 for all adults |

- Tick-list options are answered about as well as support/oppose questions.
- **Scales are the weakest kind.** A scale with a number of options the model never trained on was about 23 points off in development.
- A scale is scored here without regard to the order of its options: mistaking "strongly approve" for "somewhat approve" counts like mistaking it for "strongly disapprove".

## 6. A question that was asked before

A second test holds out a year: train on 2023 and 2024, predict 2022 (one training; development questions; all adults / the parties).

| | Fine-tuned | Reference |
|---|---|---|
| The same wording was asked in a trained year, support/oppose (10) | 3.1 / 4.4 | Copying the result of the earlier years: 1.7 / 2.0 |
| A new proposal in a grid the model trained other proposals of (18) | 7.3 / 8.4 | Training average: 11.8 / 19.2 |

For a wording asked before, a table of past results beats the model. So the tool matches the wording exactly and prints the earlier CES figure beside its own answer. Copying the most similar wording does not work: such copies were 18 to 26 points off.

## 7. The range around the answer for all adults

The tool treats its answer for all adults as a poll of 15 people (the number that makes the true answers of held-out questions most likely) and prints the middle 80% of the matching Beta distribution, about 30 points wide.

| How often the truth was inside the "80%" range | |
|---|---|
| Development: 65 two-option questions (the 48, and 17 tick-list options) | 77% |
| Locked: 40 two-option questions (the 24, and 16 tick-list options) | 82.5% |
| Proposals that truly split the country (20 to 80% support; development) | 84% |
| Proposals nearly everyone supports or opposes | 0 of 5 (development), 0 of 2 (locked) |

A "90%" range held only 83% of the time, so the tool does not offer one. The range is measured for all adults only.

## 8. With real answers to the question

Simulated on the 48 development questions: n interviews are drawn from the true shares and combined with the model's answer. Error in points.

| Real answers per question | 0 | 10 | 25 | 50 | 100 | 200 | 400 |
|---|---|---|---|---|---|---|---|
| All adults: model and sample | 9.2 | 7.6 | 6.1 | 4.8 | 3.5 | 2.6 | 1.8 |
| All adults: the sample alone | | 11.8 | 7.5 | 5.3 | 3.7 | 2.6 | 1.9 |
| The parties: model and sample | 10.2 | 8.4 | 6.9 | 5.7 | 4.6 | 3.7 | 2.8 |
| The parties: the sample alone, each party from its own members | | 22.7 | 13.5 | 9.2 | 6.4 | 4.5 | 3.2 |
| The parties: the sample alone, each party pulled towards the whole sample | | 16.2 | 11.7 | 8.7 | 6.4 | 4.5 | 3.2 |

For all adults the model stops mattering beyond about 100 interviews. For the parties it keeps helping: to reach 5 points takes about 80 interviews with the model and about 165 without. The interviews here are ideal random ones; real, weighted interviews are worth fewer.

## 9. What was tried and did not help

Each on development questions, one training unless said.

| Idea | What happened |
|---|---|
| About 170 further CES questions (media use, life events, votes) as a third of the training | No change on new questions: 9.0 for the parties against 9.6 and 9.2 |
| An adapter four times the size (rank 64) | The same training loss and the same errors |
| Two further facts about a person that can be shown (the 2020 vote, party in seven steps) | About 3 and 1.5 points better for their own groups when shown; with the facts hidden the party pattern got worse (who error 5.3 against 3.6 and 4.2) |
| A learned summary of a person's other answers, as one more line | Single people gained a little; groups gained nothing |
| Training on each person's own answer instead of the share (that recipe also had the survey year in the prompt and one answer form only) | The same on new questions (11.3 for the parties against 11.8 and 10.7); training was less steady |
| Four training questions on the same subject as the held-out grid | 10.6 for the parties against 11.4 without them, where the full training set gives 8.3 to 8.6. Not shown |
| Fielding one real question of a grid and shifting the others by the model's error on it | Worse: 9.2 became 13.5. The model's misses belong to the single question |
| Stretching all answers away from the middle | Worse on held-out grids: 9.2 became 10.4 |
| Warning signs that need no truth (the two option orders disagree, two trainings disagree, and others) | In development none was usable: the model is stably wrong (both trainings say about 70% for a proposal with 91% support). Of two re-read once on the locked questions, one held (a small predicted gap between the parties marks a doubtful answer): a candidate, no more |

## 10. Does the model use what it is given?

Development questions.

| Check | Result |
|---|---|
| The answer options shown in reverse order (the same 1,000 built people) | The same error: 11.4 for the parties against 11.8 |
| Option names never trained on ("In favor", "Against"), another lead-in, a scale merged into fewer steps | The error moves by 0.3 points or less on support/oppose questions and by up to 0.6 on scales (one part, one training) |
| The question reworded | The answer for all adults moves by 1.9 points on average (7.6 at most; one part, rewordings written by the author) |
| Each person given another respondent's description | The model can no longer tell supporters from opponents. The chance that it gives a random supporter a higher probability of support than a random opponent is 0.71 to 0.80 with the person's own description, and 0.49 and 0.50 with someone else's (0.5 is a coin flip) |
| An earlier model, trained with the options always in the survey's order | With the options reversed it failed: its who error rose from 4.8 to 8.3 on one part and from 4.3 to 10.4 on another |

So a third of the training examples show the same answer in another form, and the tool asks every question in both option orders and averages them: the two orders still differ by 2.3 points on average.

## 11. What the evidence rests on

- **A small test.** 72 support/oppose questions in nine grids of one survey; 24 of them locked. Half of the 48 development questions are one grid.
- **One training per locked part.** "Two trainings differ by" comes from two development parts.
- **Not perfectly blind.** The simple baselines had been scored on all questions on the first day, and the true answers of the locked questions had been seen when the question list was made. What was blind is every score of a fine-tuned model.
- **An unseen grid is not an unseen subject.** 39 of the 48 development questions had a question on the same subject in training.
- **The base-model row is one option order;** the fine-tuned row is the mean of both orders. In the same single order the fine-tuned model is at 9.0 / 10.0 / 3.6, so the comparison holds.
- **Could the base model have read the results?** CES results were public before its stated knowledge cut-off, so dates cannot exclude it. Before fine-tuning it puts proposals in a rough order of popularity (section 4) but is no closer to the true shares than a constant guess, and that rough order is as strong on the questions asked only in 2024. Memorised results look like the large model of section 1: about 5 points off.
- **The published checkpoint has no score of its own.** It is trained on all 149 selected questions and every respondent. Every number here comes from models trained with the tested questions held out.

Sections 1, 3 and 4 are printed by `scripts/two_errors.py` and `scripts/breakdown.py` from the prediction files that `scripts/evaluate.py` writes (README, section 3). The year split of section 6, the simulation of section 8 and the side experiments of section 9 were run with further scripts that are not in this repository.
