# Where the model fails, for whom, and why

And how the evaluation and the design were reached. The two-page write-up has room for the choices and the headline only; this page has the diagnosis and the experiments behind them. The full tables are in [RESULTS.md](RESULTS.md).

**Words and numbers used here**

- An **error** is in percentage points: the distance between the predicted and the true share. "9.2 / 10.3" means all adults, then the parties (the mean over Democrats, Independents and Republicans).
- **The level** is how popular a proposal is among all adults. **The who error** is the error left for a group once the level is set to the truth (every group is moved by the same shift on the logit scale, the one that takes the predicted answer for all adults to the true one): the differences between groups alone.
- CES asks proposals in **blocks** under one lead-in (the write-up calls them grids); a block is held out of training whole. **The constant** is each group's average answer over the trained questions. **The corrected baseline** is the model before fine-tuning, with a linear correction fitted on the trained questions.
- Unless marked "locked", numbers are from the 48 development questions, or from 12 or 36 of them where said. Two trainings of the same recipe differ by up to 1.6 / 1.4 points, and 0.6 on the who error; a smaller difference counts as none.

**In short**

- **One failure carries most of the error: the level of a new proposal.** With the true level and the model's own pattern between the parties, the error for the parties would fall from 11.8 to 4.2. With a perfect pattern and the model's own level, only to 9.6 (36 questions).
- **Why.** Which side a proposal is on is the same kind of fact for every proposal, and a dozen questions teach it. How popular it is, is one number per question: about 105 of them in training, however much data is drawn. I tested seven places that number could come from; none supplied it.
- **For whom.** Parties, ideology and religion are mostly learned; age, race, education, gender and region under half; for income groups no gain is shown. For single people the model finds four in five supporters and half of the opponents.
- **It does not know when it is wrong.** Eleven warning signs were tried; one survived as a candidate.
- **Where I was wrong.** Two expectations I had written down failed on the locked questions, and I withdrew several readings along the way (Part 2).
- **The design was reached by experiments,** each with its deciding rule written before the run (Part 3).

## Part 1. Where the model fails, for whom, and why

### The main failure: the level of a new proposal

**What it looks like.** The answers stay near the average of what the model trained on. They run from 41% to 72% where the truth runs from 16% to 91%; for every 10 points a proposal truly moves, the answer moves about 3. All 10 proposals truly under 50% come out too high, and 13 of the 14 over 65% too low. "Decrease the number of police" has 31% support; the model says 51%.

**It is a squeeze, not a lean.** Over all questions the mean predicted support equals the true mean (59.2% and 59.3%). So a calibration step after training cannot fix it: one temperature, or binning, corrects a model that is off in the same way everywhere, and here each question is off in its own direction. A stretch fitted on other blocks made things worse (9.2 became 10.4).

**Why. Each place the level could come from, tested:**

| Where it could come from | Test | Result |
|---|---|---|
| The training objective | Four recipes with 0, 7, 15 and 20% of pure "level" examples, where nothing is shown about the person (12 questions; the recipes differ in other ways too) | Questions it trained on: 3.3, 2.7, 2.6, 0.8. New questions: 7.3 to 8.7, no trend |
| More training | The error for all adults along two trainings, from 3,000 to 30,000 examples | Trained questions: from about 10 to 3. New questions: 13.7 to 13.6, and 12.7 to 10.2; flat from 9,000 examples on |
| A larger adapter; other questions | Four times the size; about 170 CES questions of other kinds as a third of the training | No change |
| More training questions | 14, 26, 52 and 104 questions (12 new questions) | 9.5, 11.6, 11.1, 8.5 for all adults (two draws of the small sets): no trend that 12 questions can show |
| What the base model knows | Eight small models asked in five ways, before any training | A correlation of at most 0.60 with the truth; 0.62 after fine-tuning. Fine-tuning adds little to it |
| The question's wording | A regression from a text embedding; copying the most similar trained question | 11.5, against 11.0 for the constant; 20.5 |
| One real result from the same block | Shift the other proposals by the model's miss on one fielded question (53 two-option questions) | Worse: 10.0 became 14.3. Even the best possible single shift per block gains only 0.2 |

**The diagnosis.** Picture people in a row from left to right. A proposal sets a bar on that row. Which way the bar faces, and how sharply it separates people, is the pattern between groups. Where the bar stands is the level. For background checks on gun sales nearly everyone clears it (91%). For a ban on assault rifles it stands in the middle (58%). For making abortion illegal in all circumstances only one end clears it (16%). The side of a proposal does not say where its bar stands. In the language of test theory: other items tell you where a person stands, and nothing about how easy a new item is. So for the level there is one number per question, about 105 in training, however many examples are drawn and however they are weighted, and the table above shows that it does not follow from the wording, the block or the other questions. The adapter is not short of capacity (it fits trained levels to 3 points). What carries over to a new proposal is what the base model knows about the world. Unsure, the model stays near the average, which is the correct answer for a loss that rewards honest probabilities.

**What in my design contributes, and what I did not test.** I describe a person by ten attributes that are the same for every question, so the input carries nothing about a question's level. And I hold out whole blocks, the strictest form. Not tested, so I cannot say they would not move it: a respondent's own answers to related questions in the prompt, attitude questions from other surveys, a larger base model.

**What does move it.** Information about the question from outside the model: an earlier result for the same wording, and real answers. The tool is built around both.

### For which questions it fails

| Kind of question | All adults | What to know |
|---|---|---|
| A wording CES asked before | 3.1 | Copying the earlier result is better: 1.7 |
| A new proposal in a block the model trained other proposals of | 7.3 | Not shown to be easier than a new block (two trainings differ by 1.6) |
| A new support/oppose proposal | 9.2 | 5.0 to 11.5 by block. On the 9 questions with no trained question on their subject: 12.1 |
| A proposal nearly everyone supports or opposes | 18 to 25 | All five in development. The range around the answer held none of them |
| A scale | 17.0 (locked 18.8) | The 13 scales of a form the model trained on. With a number of options never trained on: 22.6, where an equal split gives 30.9 |
| A question whose answer follows events | 33 | "Have prices of everyday goods gone up over the past year" (locked): no earlier survey can know it |

**Proposals nearly everyone supports are read as partisan.** Background checks on all gun sales: 91% support, the parties 7 points apart. The model says about 70%, with the parties 34 apart, in both trainings. Locked: letting the government negotiate drug prices, 86% and 18 in truth, 66% and 39 predicted. I tried to predict from the wording how far apart the parties truly are: a rank correlation of 0.27, where a meaningless signal reaches 0.24 one time in ten. It calls for training data with many such proposals; CES has few.

### For which groups and people it fails

Whichever group is asked for, the plain error is about 10 points: 8.5 to 11.6 over 22 single groups, Republicans highest. Every group inherits the miss on the level. What differs is how much of the group's own pattern the model has learned:

| Groups | Who error | Error with no pattern at all | Learned? |
|---|---|---|---|
| Parties | 3.9 | 13.9 | Most of it |
| Ideology, six levels | 4.6 | 17.5 | Most of it |
| Born-again Christian or not | 2.5 | 8.7 | Most of it |
| City, suburb, town, rural | 1.9 | 4.4 | About half |
| Race, age, education, gender, region | 2.5 | 4.2 | Under half |
| Income bands | 2.2 | 1.9 | No gain shown: these groups hardly differ once party is known |

- **Cells of party by ideology** (conservative Democrats, liberal Republicans) have the highest who error of any kind of group: 6.1. The truth for such a cell is itself noisy by about 1.9 points; for a party it is 0.4.
- **Groups the model is never shown** (union members, gun owners, the 2020 vote) are built through their make-up on the ten attributes. Tested on 53 new questions, that explains between nothing and a half of what sets such a group apart.
- **Single people.** At a cut of 50% the model finds about four in five supporters and about half of the opponents. On one of three development parts its probabilities are about 8 points too high.
- **Two answers of the same person.** Built people answer each question from their ten attributes alone, so the link between two answers has the right direction (98% of pairs) and 40% of the real strength.

### What a user can and cannot decide with it

| The decision | How well |
|---|---|
| Which party is more in favour | Right on 47 of 47 development questions and 23 of 24 locked ones |
| Which of two groups is more in favour | Of the pairs more than 5 points apart: parties 98%, age groups 99%, education 98%, race 90% |
| Which of two proposals of one block is the more popular | 73% of 349 pairs (87% when more than 20 points apart, 55% when under 5) |
| Whether a majority of all adults supports it | 79% right, which is exactly what always saying yes gives |
| Whether a majority of a party supports it | 84%, against 66% for always saying yes |

### It does not know when it is wrong

Eleven warning signs that need no truth were tried (the two option orders disagree, two trainings disagree, and others). In development none removed more error than two trainings differ by: the model is stably wrong. Two were read once on the locked questions with their direction fixed, and one held: a small predicted gap between the parties marks a doubtful answer (setting the ten most doubtful aside leaves 6.7 against 9.2). A candidate, not a feature. So trust is stated by kind of question, not per answer.

### What I built around the failures

- **A range for the answer for all adults.** The answer is treated as a poll of m people, with m fitted as the number that makes the true answers of held-out questions most likely (it comes out at 15); the range is the middle 80% of the matching Beta distribution, so an answer of 51% gets 35% to 67%. It held the truth 77% of the time in development and 82.5% locked, where 80% is promised. Its tails are too thin: a "90%" range held only 83%, so the tool does not offer one.
- **Real answers, when there are some,** are added to that poll as further interviews; given by party, each party is corrected by its own respondents. With 50 interviews the error for the parties is 5.7, against 8.7 for the best use of the sample alone. To reach 5 points takes about 80 interviews with the model and about 165 without (simulated, with ideal random interviews).
- **The earlier result for a wording asked before,** printed beside the model's answer.

## Part 2. How the evaluation was kept honest

**The error measure, and why it never stands alone.** The error is half the summed distance over the options: of 100 people, how many the prediction puts in the wrong box. An average over the options would get easier as options are added: a five-option scale that is 18.8 points off here would read as 7.5. A question asked in several years counts once; counting each year would flatter the result (9.5 in place of 10.0 for the parties, locked). And any average error rewards hedging towards the mean, so the constant is always in the table (11.1 against my 9.2), beside things a constant cannot fake: which party is ahead, the order of groups, how far the answers spread. The truth's own sampling noise is 0.3 points for all adults, so the error is the model's.

**Whole blocks held out, and the same proposal counted once.** A block is held out with every year and every rewording of its proposals. On one list where people tick any number of options, counting reworded options once shrinks the lead over the best baseline from 1.6 to 0.2, so I claim none there. And an unseen block is not an unseen subject: 39 of the 48 development questions had a same-subject question in training.

**A locked set, with the rules written first.** Two of five parts were scored once, after the method was fixed.

| Written before | Found | Verdict |
|---|---|---|
| Ahead of both corrected baselines by more than 1.5 for the parties, in at least three of four blocks | Ahead by 4.7; in four of four | Holds |
| Who error at least 2 points under the corrected baseline; right party ahead on at least 90% | 3.6 against 8.1; 96% | Holds |
| All adults: expected 8 to 12; no claim | 9.2 against 11.1 for the constant; better in 2 of 4 blocks | Not shown, as in development |
| The "80%" range fails under 70% | 82.5% | Not failed |
| A wording asked before comes back within 3 to 5 points | 5.8 | **Failed.** I had written it with support/oppose in mind; most of those questions are scales |
| "Answers of 65% or more are much less exact" (15.5 against 7.9 in development) | 8.3 against 9.4 | **Did not hold.** Its warning came out of the tool |

**A second yardstick for chance, and a second scorer.** Besides two trainings, the blocks of questions were redrawn at random. The lead for the parties over the stronger corrected baseline (3.9) stays between 2.6 and 6.8. The lead for all adults over the constant (1.8) runs from 3.4 better to 0.2 worse: it may be nothing, and I say so. The locked headline was reproduced to two decimals by a second scorer written from the definitions alone.

**Could the base model have read the results?** CES results were public before its stated knowledge cut-off, so dates cannot exclude it. I tested behaviour instead: before fine-tuning, with its fitted correction, it is no closer than the constant on the questions asked in the earlier years, which it is most likely to have read (11.4 against 11.2, and 12.4 against 11.9). A large model asked from memory follows the true shares at a rank correlation of 0.93; that is what memory looks like.

**What I believed and then withdrew.**

| What I had written | What holds | What caught it |
|---|---|---|
| "The pattern between groups is a little better with my recipe in every block" | Chance | A second training |
| "Adding people up beats asking for the group", and later the reverse | Better for demographic groups, a tie for the parties | A fair test from one model's weights |
| "More questions do not help the level", then "the number of questions matters", then "a same-subject question is what helps" | None is shown | A second draw; then a direct test with its rule written first (10.6 against 11.4, where 9.4 was needed) |
| "Ahead of every answer that needs no fine-tuning" | Ahead of every baseline built on a small model; a large model asked from memory is far ahead | An independent critique |
| "For a full profile the target is that person's own answer" | In a little over half of such examples | An audit of every design decision |

## Part 3. How the design was reached

For every run that could change the method, the rule that would decide was written down before the run.

**The base model was chosen after testing what small models know**
- *Tested.* A first, smaller model, fine-tuned, was only 1.3 points ahead of a baseline that needs no fine-tuning. Before picking another, I asked eight small models, untrained, in five different ways, how popular each proposal is. The rule written first: usable if the answers follow the true level at a correlation of 0.7.
- *Result.* None did (0.60 at best). They did differ in knowing which party favours a proposal: asked directly, SmolLM3 was right on 96% of 47 questions, once its constant lean was removed.
- *Decision.* SmolLM3, chosen for who differs from whom. The conclusion written that day: the level of a new proposal will not come from the base model.

**The target is a group's share, not one person's answer**
- *Reasoning.* Take the prompt that shows only "Party: Republican". Trained on single answers, the model sees it again and again with Support, Oppose, Oppose; the best it can do is say the share, 33%, and each answer pushes it there with a large random kick. The share as target has the same lowest point of the loss, without the kicks.
- *Tested.* Against full records with each person's own answer as the target (36 questions).
- *Result.* The same accuracy on new questions (11.8 and 10.7 for the parties in two trainings, against 11.3). Measurably less noise: 14 to 19% of the training steps hit the gradient cap, against 81%.
- *Decision.* Kept: no worse, steadier, and one model for a person, a group and everyone. I do not claim it is more accurate.

**How much of a person to show: three forms, tried in turn**
- *A third of the examples as groups, the rest single people* (first model). No harm and no gain; the line I had written for "confirmed" was missed.
- *Groups only* (12 questions, one training). The model never sees one person's answer. It tied on new questions, as predicted, and told single people apart as well as a model trained on single people (0.797 against 0.794, where 0.5 is a coin flip). But when its full profiles were added up it was 1.9 points worse on the who error than when asked for the group directly. Each model was better in the form it had trained on.
- *Chosen: any number of the ten attributes hidden,* so that one model answers for a person, a group and everyone. The mix of what is hidden is a judgement and was never varied.

**More about a person than ten attributes: tried twice, left out twice**
- *A learned summary of a person's other answers* (where they stand from left to right), as one more line that can be hidden. Single people gained; groups did not. With the line hidden, the who error for the parties rose from 3.6 to 4.8 on one of two parts; the limit written beforehand was 1 point.
- *Two further facts* (the 2020 vote, party in seven steps; 12 questions). Shown, they helped their own groups by about 3 and 1.5 points. Hidden, the who error for the parties was 5.3 against 3.6 and 4.2, over the line written beforehand.
- *What both point to.* A line that carries party information and can be hidden takes part of the party pattern with it. Neither went into the recipe.

**The answer is read from option letters, in several forms and both orders**
- *What went wrong first.* A model trained with the options always in the survey's order had learned the letter position. With the options reversed, its who error rose from 4.8 to 8.3 on one part and from 4.3 to 10.4 on another.
- *Fix, and its test.* A third of the examples show the same answer in another form (reversed, renamed, a scale merged). After that the error is the same either way (11.4 against 11.8; 36 questions).
- *Still there.* The two orders differ by 2.3 points on average, so every question is asked in both and averaged.

**The population is built from data; the model is not asked for a group in one prompt**
- *Tested.* Both ways from the same weights, in every block of questions.
- *Result.* A tie for the parties. For age, race, education, gender and region groups, built people are better in every block (who error 2.5 against 3.3). The model is weaker at imagining who is in a group than at answering for a described person.
- *Why 1,000 built people.* Fixed at 1,000 for the main comparisons. Tested afterwards: 250 give the same error for all adults and the parties (9.6 / 10.5 against 9.5 / 10.5); small groups get noisier.

**Training settings: one changed on evidence, one tested**
- *Learning rate.* 2 of 11 trainings at 2e-4 did not learn at all; every one at 1e-4 has.
- *Adapter size.* Four times the size ended at the same training loss (0.779 on one split; 0.796 against 0.798 on the other), with the same errors. A second version that also raised the scaling factor was a little worse; had only that one been run, I would have concluded "bigger is worse" from a test that changed two things.

What I would do next is in the write-up, section 6.
