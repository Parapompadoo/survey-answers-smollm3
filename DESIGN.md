# Design decisions and the experiments behind them

Each choice in this project, what I tested for it, and what the test showed. The two-page write-up has room for the choices only; this page holds the experiments.

**How to read it**

- Numbers are errors in percentage points unless said: the distance between the predicted and the true share.
- "The parties" is the mean error over Democrats, Independents and Republicans. The "who error" is what is left of it once the answer for all adults is set to the truth.
- Unless marked "locked", a number is from the 48 development questions (support/oppose questions in five held-out blocks). "Locked" is the 24 questions scored once at the end.
- Two trainings of the same recipe differ by up to 1.4 points for the parties, 1.6 for all adults and 0.6 on the who error. I call a smaller difference "no difference".

## A. What the model is asked, and what it is trained on

**A share as the target, with some attributes hidden**
- *Choice:* one example is a respondent with some of the ten attributes hidden; the target is the share among everyone who matches what is shown.
- *Tested:* against the simpler recipe, full records with each person's own answer as the target.
- *Result:* the same on new questions (11.8 and 10.7 in two trainings, against 11.3), 1.2 points better on scales, and steadier training (about a sixth of the steps hit the gradient cap, against four fifths). So: no worse, not better. The two recipes differ in three things at once, and the mix of what is hidden was a judgement I never varied.

**Ten attributes to describe a person**
- *Tested:* finer bands; state; two further facts that can be shown (the 2020 vote, party in seven steps); groups defined by fields the model never sees.
- *Result:* party and ideology carry most; finer bands and state add nothing for one person. The two further facts helped their own groups by about 3 and 1.5 points when shown, but when hidden the who error for the parties rose to 5.3 against 3.6 and 4.2, so they stayed out. A group defined by a field the model never sees (union members, gun owners) is built through its make-up on the ten attributes, which explains between nothing and a half of what sets it apart.

**Option letters as the read-out, shown in several forms**
- *Tested:* a first model trained with the options always in the survey's order, then asked with the options reversed.
- *Result:* it had learned the letter position: the who error rose from 4.6 to 8.3 and 10.4, and it was 36 points off on a tick-list. With a third of the examples in another form (reversed, renamed, a scale merged), the error is the same either way (11.4 against 11.8), and option names never trained on move it by under 0.3.
- *Still there:* the two option orders differ by 2.3 points on average, so every question is asked in both and averaged. That is no worse than one order (0.3 better, inside what two trainings differ by) and no longer depends on the order.

**No survey year in the prompt**
- *Choice:* left out, because three years cannot teach a trend and an unseen year is one more thing that can break.
- *Tested:* nothing. This is an argument, not a result.

## B. The population

**A fitted table, not copies of respondents**
- *Choice:* a table over all ten-attribute profiles, fitted so that it matches every two-attribute table of the weighted survey.
- *Tested:* how unique real profiles are; how well the table matches what it was not fitted on.
- *Result:* 42% of the 2024 respondents share their profile with nobody, so copying rows copies persons. The 45 two-attribute tables are matched to 0.002 points; three-attribute tables, which were not fitted, are off by 1.4 points on average and 3.4 at worst. Not compared: real respondents in place of built people.

**Built people added up, not the group asked in one prompt**
- *Tested:* both ways from the same weights, in every block of questions; and forcing the two answers to agree.
- *Result:* level for the parties (10.5 against 11.1; locked 10.0 against 10.6). For age, race, education, gender and region groups, built people are better in every block (who error 2.5 against 3.3): the model is weaker at imagining who is in a group than at answering for a described person. Forcing the two to agree was worse on the part reserved for that test (7.6 against 6.8) and does not ship.

**Why 1,000 built people**
- *Choice:* 1,000 for every experiment, so that runs can be compared. Every party-by-ideology cell gets at least 30, so that a small cell does not rest on two or three profiles; weights correct for that (the 1,000 count like 773 equal people).
- *Tested:* 250 against 1,000, and a rule that stops when the answer is steady.
- *Result:* 250 give the same error for all adults and the parties (9.6 and 10.5, against 9.5 and 10.5) and move a single answer by about 1 point; small groups get noisier. The stopping rule would need a median of 476 people. I kept 1,000, and the tool takes `--agents 250` for a quarter of the time.

## C. Training settings

**Learning rate 1e-4**
- *Tested:* 2e-4 first.
- *Result:* 2 of 11 trainings at 2e-4 did not learn at all; every one at 1e-4 has. Each training is checked before it is scored: on trained questions, for people it never saw, its more likely answer must be the person's own at least 68% of the time.

**Adapter rank 16**
- *Tested:* rank 64, on two splits.
- *Result:* the same training loss to the third decimal (0.779) and the same errors on new and on trained questions. Size is not what limits the model. (A version that also raised alpha was a little worse; it changed two things, so it shows nothing about size.)

**30,000 examples**
- *Tested:* the loss on new questions along training; runs with seven times more examples per question.
- *Result:* flat from about 15,000 examples, and not better with more per question. The published checkpoint uses 40,000 so that each of its 149 questions gets as many examples as in the scored runs.

**How many training questions are needed**
- *Tested:* trainings on 14, 26, 52 and all 104 questions, with two draws of the small sets.
- *Result:* for the parties 12.0, 12.8, 12.7 and 9.4; the who error 6.7, 5.2 and 3.9 with 14, 26 and 104. A dozen questions already give most of the gain over the baselines, and which questions are drawn moves a small set by 1.3 to 2.4 points. The whole gain of the full set sits in one block (abortion), where the full set also trains four questions on the same subject.
- *Follow-up:* I tested that reading directly, adding those four questions to the 14, with the rule written first. 10.6 against 11.4 without them, where the full set gives 8.3 to 8.6. Not shown, and I withdrew the reading.

**More data of another kind**
- *Tested:* 170 further CES questions (media use, life events, votes) as a third of the training.
- *Result:* no change on new attitude questions (9.0 against 9.6 and 9.2).

## D. How the evaluation is built

**Whole blocks held out, and the same proposal counted once**
- *Choice:* CES asks proposals in blocks under one lead-in. A block is held out whole, with every year and rewording of its proposals.
- *Tested:* counting reworded proposals once.
- *Result:* support/oppose results move by 0.0 to 0.4. On one tick-list it matters: the lead over the best baseline shrinks from 1.6 to 0.2 once its 17 options are counted as 11 distinct ones, so I do not claim a lead there. And an unseen block is not an unseen subject: 39 of the 48 questions had a question on the same subject in training.

**A locked set, with the rules written first**
- *Choice:* two of five parts scored once, after the method was fixed, against ranges and rules written beforehand.
- *Result:* the locked numbers repeat the development ones (10.0 against 10.3 for the parties). Two things written beforehand failed and are reported as failed: I expected a wording asked before to come back within 3 to 5 points and it was 5.8 (most of those questions are scales); and a rule of thumb from development, "answers of 65% or more are much less exact" (15.5 against 7.9), did not hold (8.3 against 9.4), so I took its warning out of the tool.

**Two yardsticks for chance**
- *Tested:* two trainings of the recipe; and redrawing the blocks of questions at random.
- *Result:* the lead for the parties over the best baseline (4.7) stays between 3.1 and 8.0 in 90% of the redraws. The lead for all adults over a constant (1.8) runs from 3.4 better to 0.2 worse: it may be nothing, and I say so.

**Could the base model have read the results?**
- *Tested:* CES results were public before the model's stated knowledge cut-off, so dates cannot exclude it. I tested behaviour: does the model before fine-tuning do better than it should?
- *Result:* with the fitted correction it is no better than a constant on any slice by year (11.4 against 11.2; 12.4 against 11.9; 8.7 against 9.3). A large model asked from memory looks very different: it follows the true shares at a rank correlation of 0.93.

**Recomputed independently**
- The locked headline was reproduced to two decimals by a second scorer written from the definitions alone.

## E. Where the model fails, and what I tried against each failure

**How popular a new proposal is**
- *What fails:* the model's answers stay near the average of what it trained on. They run from 41% to 72% where the truth runs from 16% to 91%; for every 10 points a proposal truly moves, the answer moves about 3. On average there is no lean (59.2% predicted, 59.3% true): the fault is the squeeze.
- *How much it costs:* about six of the ten points of error for the parties. On the largest block, knowing the true overall answer and nothing about the parties (11.4) beats the model (12.9).
- *Tried:* stretching the answers (worse: 9.2 became 10.4); a larger adapter, more examples, more questions (no change); fielding one question of a block and shifting the others by the model's miss on it (worse: 9.2 became 13.5, because the misses belong to the single question).
- *What does move it:* information about the question from outside the model. An earlier result for the same wording (1.7 points off, where the model is 3.1) and real answers (4.8 with fifty).

**Proposals nearly everyone supports**
- *What fails:* they are read as partisan. Background checks on all gun sales: 91% support and the parties 7 points apart; the model says about 70%, with the parties 34 apart, in both trainings. The range around the answer held none of them (0 of 5, and 0 of 2 locked).
- *Tried:* predicting from the wording which proposals both parties back. At the level of chance: a rank correlation of 0.27, where a meaningless signal reaches 0.24 one time in ten.

**A majority or not**
- *What fails:* the model is right about a majority among all adults for 79% of proposals, which is exactly what always saying "a majority supports" gives. It names 2 of the 10 proposals without a majority.

**It does not know when it is wrong**
- *Tried:* eleven warning signs that need no truth (the two option orders disagree, two trainings disagree, and others).
- *Result:* none was usable in development. Two were read once on the locked questions with their direction fixed: "a small predicted gap between the parties marks a doubtful answer" held (setting the ten most doubtful aside leaves 6.7 against 9.2); the other did not. A candidate, not a feature. So trust is stated by kind of question, not per answer.

**Scales**
- *What fails:* the weakest kind of question: 17 points for all adults (18.8 locked). A scale with a number of options never trained on is close to an equal split (25.1 against 30.9), so the tool warns about answer options it has not trained on.

**A wording asked before**
- *What fails:* the model is the wrong tool: 3.1 points off, where copying the earlier result is 1.7.
- *Built for it:* the tool matches the wording exactly and prints the earlier figure beside its own. Copying the most similar wording does not work (18 to 26 points off): the nearest question is usually another proposal of the same block.

**Two answers of the same people**
- *What fails:* crossing two questions. The direction of the link between two answers is right in 98% of pairs, its strength only 40% of the real one.

**Real answers by party**
- *What fails:* correcting everyone by one shift stalls near 4 points for the parties.
- *Built for it:* each party is corrected by its own respondents. To reach 5 points for the parties then takes about 80 interviews with the model and about 165 without it (simulated on held-out questions).
