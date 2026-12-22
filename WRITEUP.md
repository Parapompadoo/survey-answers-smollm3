# Predicting how groups answer survey questions they were never asked

I fine-tuned a small language model (SmolLM3-3B-Base, with a LoRA adapter) on the Cooperative Election Study (CES). Given a description of who is answering and a survey question it has never seen, it returns the percentage choosing each answer.

On 24 held-out proposals the model is 10 percentage points off for Democrats, Independents and Republicans, against 15 for the best small-model baseline, and it puts the right party ahead on 23 of the 24. For all adults together, with no group specified, it is 9 points off, which I cannot tell apart from a constant guess (11 points). So it learns who differs from whom, not how popular a new proposal is. How to run it: `README.md`. Every result: `RESULTS.md`.

## 1. Framing

The model does one thing: it reads who is answering and a question, and gives the share choosing each option. A training example, exactly as the model sees it:

```
Survey of American adults.

Respondent
Party: Republican

Question: On the issue of gun regulation, do you support or oppose a proposal
that would do the following? Ban assault rifles
A. Support
B. Oppose
Answer:                                      target: A 0.33, B 0.67
```

**Who is answering** is described by up to ten attributes: party, ideology, age, gender, race, education, region, income, born-again Christian, type of area. With none shown the answer is for all US adults, with one for a group (here Republicans), with all ten for one person. One model therefore answers for a person, a group and the population.

**One training example** is a real respondent and a question they answered, with a random subset of the attributes hidden. **The target** is the share choosing each option among all respondents who match what is still shown, counted with the survey weights: above, 33% of Republicans support. The model's probabilities for the option letters, $f_k$, are trained towards these shares, $p_k$, with the cross-entropy loss

$$\text{loss}=-\sum_k p_k\,\log f_k$$

**Why a share and not the person's own answer.** The share is what we want to predict, and one person's answer is a noisy sample of it. I tested the alternative: it was no more accurate on unseen questions, and training on shares was steadier.

**A population** is built by code: 1,000 complete profiles are drawn from a table fitted to CES, the model answers for each with the options in both orders, and the answers are averaged with weights.

## 2. Data and split

I use 139 CES questions from 2022 to 2024: 72 support/oppose proposals, 34 scales and 33 tick-list options. CES asks them in grids: one lead-in ("do you support or oppose a proposal that would do the following?") followed by several proposals. Proposals of one grid are close relatives and come back in other years, sometimes reworded, so a random split of questions would leak. I therefore hold out whole grids, with every year and rewording of their proposals.

The grids are divided into five parts. I made every choice on three of them (48 support/oppose questions). The other two were locked and scored once, after the method was fixed: their 24 support/oppose questions are the headline. They were not perfectly blind: I had scored the simple baselines on all questions on the first day, and had seen the true answers while listing the questions. And an unseen grid is not an unseen subject: 39 of the 48 development questions had a question on the same subject in training.

## 3. Fine-tuning

LoRA of rank 16 on all attention and feed-forward layers, 30,000 examples in one pass, learning rate 1e-4: about 80 minutes on one free Kaggle T4. Two things made it work:

- **Answer forms.** CES always lists the favourable option first, and a first model learned the letter position instead of the meaning: with the options reversed it failed. Now a third of the examples show the same answer in another form (reversed, renamed, a scale merged into fewer steps), and at prediction time both orders are asked and averaged.
- **Learning rate.** At 2e-4, 2 of 11 runs did not learn; at 1e-4 all did.

## 4. Evaluation

The error is the distance between the predicted and the true percentage: 51% predicted where 60% is true is 9 points off. I report it for all adults and for the parties (the average over Democrats, Independents and Republicans). The **who error** is the party error that remains once the model's answer for all adults is corrected to the truth: it shows whether the model knows who differs from whom, apart from how popular the proposal is.

Three baselines, none fine-tuned: the **training average** (each group's average answer over the training questions, the same for every new question); the **base model** (SmolLM3 before fine-tuning, same prompt); and the **corrected base model** (the base model's answers with a linear correction fitted on the training questions), the strongest small-model baseline I could build.

| 24 locked support/oppose questions | All adults | Parties | Who error | Right party ahead |
|---|---|---|---|---|
| **Fine-tuned model** | **9.2** | **10.0** | **3.6** | **23 of 24** |
| Corrected base model | 11.0 | 14.7 | 8.1 | 90% |
| Base model | 9.8 | 17.0 | 12.6 | 63% |
| Training average | 11.1 | 18.7 | 13.6 | 38% |

Errors are in percentage points. Two training runs differ by up to 1.6, 1.4 and 0.6 points in the three error columns. A large model asked from memory is at about 5 points, but it is a far larger model and the CES results were public before it was trained.

**The model learns who differs from whom.** The who error falls from 12.6 to 3.6, and the lead for the parties holds in all four locked grids and on the development questions.

**It does not learn how popular a new proposal is.** For all adults, 9.2 against 11.1 for the training average is about what two runs differ by, and the model is better in two grids and worse in two. Its answers stay near the average of what it trained on: on the development questions they run from 41% to 72% where the truth runs from 16% to 91%. The clearest case is a proposal nearly everyone supports. Letting the government negotiate drug prices has 86% support, with the parties 18 points apart; the model says 66%, with the parties 39 apart.

Scales are the weakest question type (19 points). A larger adapter, 170 further CES questions and further respondent attributes did not improve these results.

## 5. How to use it, and how far to trust it

- **Use it to compare groups** on a proposal, and for a first estimate for a population defined by the ten attributes. Do not use it for the overall support of a new proposal as a single number, or for proposals likely to be near-unanimous.
- **The tool is built around this limit.** For all adults it gives a range as wide as a poll of 15 people (it held the truth 77% of the time in development and 82.5% on the locked questions). It can combine its answer with real answers, and for a wording CES asked before it shows the earlier result.
- **The published checkpoint** is trained on all 149 selected questions (the 139, and ten that a filter of mine had dropped) and all respondents. It has no held-out question: if you test it on one of these, it has seen it. The scores above come from models trained with the test questions held out.
- **The evidence** is 72 support/oppose questions in nine grids of one survey. CES results were public before the base model's knowledge cut-off; before fine-tuning its answers are about as far from them as a constant guess.

## 6. What I would do next

The model learns the differences between groups. The overall level is the open problem, and nothing inside the model moved it; what moved it was information from outside, real answers and earlier results.

1. **Train the level on published polls.** In this framing a published result is a training example with no attribute shown, and a breakdown by party one with a single line shown. A model trained on individual answers cannot use such data; this one can.
2. **Use the model inside a system:** look up questions asked before, field a small real sample for the overall level, and let the model fill in the groups.
3. **Describe people and proposals better:** a respondent's own answers to other questions in the prompt; proposals described by who gains and who pays.
