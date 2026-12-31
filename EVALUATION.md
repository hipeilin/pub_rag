# Evaluation details

This document explains how the system was evaluated, what went wrong along the way, and how each problem was fixed and measured. The [README](README.md) has the summary.

## How answers were scored

Each question has an expected answer written from the papers. Every answer was scored against it:

| Score | Meaning |
|---|---|
| 2 | Correct and complete |
| 1 | Partly correct, or missing an important part |
| 0 | Wrong, or the answer wasn't found |

**Who scored the answers.** The scores were produced by Claude models acting as graders, not by hand. Answers from the baseline and the improved setup, from the current run (17 December 2026) and from the previous run (11 December 2026), were shuffled under random labels A–D for each question, so the graders didn't know which setup or run wrote which answer. Each grader saw the question, the expected answer and the passages each answer was given. The per-answer scores, the label key and the scripts are in `results/blind_scores_20261217.json` and `results/blind_scoring_20261217/`. Earlier versions of this document reported totals without saved per-answer scores; graded the same way, the 11 December answers come out close to those totals (development set 58 vs 57, held-out sets 56 vs 56).

Separately, each answer was checked for **claims the passages don't support**, and given a 0–2 **readability** score for a reader outside the field (2 = plain language with abbreviations and technical terms explained). The graders also flagged paper titles and system-prompt descriptions as unsupported, because they didn't see the passage labels or the system prompt the answering model saw; every flag on the improved system's answers was therefore re-checked by a Claude model against what the answering model actually received. Three problems remained in its 72 answers: one wording error ("fell" for an increase, with the right numbers), one misattribution (a need for scaffolding credited to reVISID's approach rather than the exhibit), and one correct detail from outside the passages ("PM4Py, a Python toolkit"). Early versions also produced one misattribution (a reVISID passage described as VISID's), which tagging chunks with their system name fixed, and occasional over-general claims that a paper lacks something, which a prompt rule now prevents.

The **baseline** is the first version of the system: embedding search only, 5 passages, and none of the retrieval components. The **improved** system is the final version described in the README. Both use the same index, prompt and answering model (Claude Haiku), so the comparison isolates the retrieval components.

## Results by question set

All runs use the final system. Scores are out of 2 points per question.

| Question set | Questions | Baseline | Improved | Fully correct (baseline / improved) |
|---|---|---|---|---|
| Development set | 30 | 46 / 60 | 59 / 60 | 19 / 29 |
| Held-out set 1 | 12 | 21 / 24 | 23 / 24 | 10 / 11 |
| Held-out set 2 | 6 | 10 / 12 | 10 / 12 | 4 / 4 |
| Held-out set 3 | 12 | 16 / 24 | 22 / 24 | 5 / 10 |
| All held-out sets | 30 | 47 / 60 | 55 / 60 | 19 / 25 |
| Everyday questions | 12 | 14 / 24 | 21 / 24 | 4 / 9 |

The development set was used for tuning, so its improved score is optimistic. The held-out sets were written after the fixes they test and give the more honest estimate. Each setup was run once, so a difference of one point can come from the model's normal variation between runs.

**Effect of the prompt changes** (plain language, the list of papers, the rule for questions about the authors, and the higher token limit). Comparing the improved system's answers before and after, graded together:

| Question set | Before | After | Readability before / after |
|---|---|---|---|
| Development set | 58 / 60 | 59 / 60 | 1.23 / 1.73 |
| All held-out sets | 56 / 60 | 55 / 60 | 1.20 / 1.67 |
| Everyday questions | 19 / 24 | 21 / 24 | 1.17 / 1.67 |

Accuracy held (114 of 120 points on the development and held-out sets, before and after) while readability rose by about half a point. The one held-out point lost is the "fell" wording error in held-out set 3.

Held-out set 2 is a tie. Both setups answered its four focused questions correctly. Its two broad questions were partial in both: "What future work do the papers propose?" (the improved answer covered BEHAVE fully and VISID and the air traffic control paper partly, but not reVISID), and "How does reVISID's dataset differ from the datasets used in the other papers?", where the per-paper relevance check left out BEHAVE and the air traffic control paper. An earlier version, without the contexts, covered all four papers for that question, so this is a case where the relevance check is too strict.

## Held-out set 3, question by question

These 12 questions were written after the cards and contextual retrieval were added, and were not used for any tuning. (The later changes for everyday questions came from the everyday set.) The scores are from the 17 December 2026 run; the 11 December answers, graded the same way, scored 16 and 23.

| Question | Type | Baseline | Improved | Note |
|---|---|---|---|---|
| Which of the papers studied museum or science center visitors, and how? | cross-paper | 1 | 2 | Baseline lacked VISID's 14-participant study |
| Do any of the papers use eye-tracking data? | cross-paper | 1 | 2 | Baseline saw only the air traffic control paper |
| How do the different systems visualize a single user's sequence of actions? | cross-paper | 1 | 1 | Improved covered three of four papers (no air traffic control timeline) |
| How many associate professors took part in the VISID pilot study? | number | 0 | 2 | Baseline didn't find the pilot's composition |
| What was the median event duration in the air traffic control data before and after the transformations? | number | 2 | 1 | Improved had the right numbers but said the median "fell" |
| How does BEHAVE's clustering differ from VISID's? | comparison | 1 | 2 | Baseline found no BEHAVE passages |
| How does reVISID's similarity measure differ from the one in VISID? | comparison | 1 | 2 | Baseline found no reVISID details |
| What does the Holistic View in VISID show? | method | 1 | 2 | Baseline answer was incomplete |
| What do the triangle glyphs in reVISID's Cluster Pane represent? | method | 2 | 2 | |
| What is the difference between BEHAVE's sequential and durational modes? | method | 2 | 2 | |
| Why did VISID use process mining to describe its clusters? | false premise | 2 | 2 | Both corrected the premise |
| How much did it cost to build the Sweden in Numbers exhibit? | not covered | 2 | 2 | Both said it isn't covered |
| **Total** | | **16 / 24** | **22 / 24** | |

The gains come from comparisons, counts and cross-paper questions. On focused single-paper questions, both setups did well.

## Everyday questions

`everyday_questions.txt` has 12 questions as a recruiter or coworker might ask them, without the system names or the field's terms: "What is this research about, in simple terms?", "What did the air traffic control project find?", "Could these methods be used in a business?", and two questions about the author ("What are Peilin's skills?", "Is Peilin a good fit for a data science job?"). Their expected answers were written from the summary cards and have not yet been checked by the author.

A first, retrieval-only check showed three problems. General wording ("these tools", "this work") didn't trigger the per-paper search, so several answers drew on two or three papers and silently left the others out; one answer spoke of "two of the three papers". Answers used unexplained abbreviations (ST, TC, ATCO, SiN). And the two questions about the author were rejected only by the similarity threshold, one of them by 0.007; adding "based on the papers" let them through to the model.

Fixes: general phrases about the research now count as broad questions; the system prompt lists the four papers with a plain description each; a prompt rule asks for plain language; and another declines questions about the authors themselves. With these, the improved system scored 21 of 24 (19 before), and readability rose from 1.17 to 1.67. Business use (a topic the papers don't cover) was answered cautiously, without invented applications, before and after. Three questions remain partial: who used the tools and what they thought, what was learned from museum visitors (no detail on the Gender attribute finding), and the main limitations (BEHAVE's passages come from its design process, not its limitations).

## Problems found, and how they were fixed

Each component of the final system was added to fix a failure seen in testing.

| Problem | Cause | Fix | Effect |
|---|---|---|---|
| Some answers stopped mid-sentence | Token limit of 600 was too low | Limit raised to 1500; stop reason recorded | No cut-off answers until the prompt grew |
| Two long cross-paper answers stopped mid-sentence again, with under 2,000 characters of text | Haiku's hidden thinking counts toward the token limit, and the longer prompt pushed two answers past 1500 | Limit raised to 4000 | Both finished (1581 and 1928 tokens) |
| Plain-language questions drew on only some papers | "these tools" and "this research" didn't count as broad questions | Broad-question detection extended; papers listed in the prompt | Everyday answers cover all four papers more often |
| Answers were hard to read for non-experts | Unexplained abbreviations and terms | Prompt rule: spell out abbreviations, explain terms briefly | Readability 1.2 to 1.7 of 2, accuracy unchanged |
| Questions about the author could reach the model | Only the similarity threshold stopped them | Prompt rule to decline questions about the authors | Declined politely |
| VISID and reVISID were mixed up | The names look almost identical to an embedding model | Each chunk is tagged with its system name | Fixed even for the baseline |
| "What is the difference between VISID and reVISID?" went unanswered | The answer is phrased as "in our previous work...", unlike the question | Routing by name, and comparisons first take passages where one paper mentions the other | Answered correctly |
| Exact terms such as "complete-linkage" were missed | Embeddings blur exact terms | BM25 keyword search added (hybrid search) | Removing it worsens 9 of 54 questions |
| Cross-paper questions drew on one paper only | One paper's passages filled all slots | Per-paper limit, then a per-paper search for broad questions | Answers cover three or four papers |
| Detail passages lost to abstracts and introductions | Overview sections resemble almost any question | At most two overview passages per question | Removing it worsens 1 of 54 questions |
| Questions about the air traffic control paper got too few of its passages | That paper has no system name, so routing didn't apply | Aliases such as "air traffic control" | Routed like the named papers |
| "What future work do the papers propose?" was rejected as off-topic | Generic wording gave a low similarity | Off-topic check skipped for questions that refer to the papers | Answered |
| Broad and count questions missed specific facts | The facts were spread over long passages about other topics | Summary and key-facts cards per paper | Count question "How many pupils...?" solved |
| Passages couldn't be found by their topic | Their wording didn't match typical questions | Contextual retrieval: a generated sentence per chunk | Recall from 0.837 to 0.884 on the 43 questions available then |
| Copyright notice text appeared in 32 chunks | The preprints repeat a wrapped notice in the header | Notice filter in the text cleanup | No notice text in the index |
| "eye-tracking" became "eyetracking" | Hyphens at line breaks were always removed | Hyphens kept when the hyphenated form is the usual spelling | 33 chunks corrected |
| The same question got opposite answers | The papers contradicted themselves (e.g. a reversed similarity scale) | Corrected in the preprints | Answers now consistent |

## Retrieval ablation

The retrieval test checks whether the retrieved passages contain the key phrases that each answer depends on. It needs no API calls, so every variant can be compared for free. Each row switches off one component of the full system. 54 questions from all four sets have key phrases.

| Setup | Mean key-phrase recall | All key phrases found | Questions worse / better than full |
|---|---|---|---|
| Full system | 0.875 | 42 of 54 | |
| without BM25 | 0.770 | 38 | 9 / 2 |
| without routing by name | 0.764 | 37 | 8 / 0 |
| without per-paper search for broad questions | 0.855 | 40 | 4 / 2 |
| without overview cap | 0.866 | 42 | 1 / 0 |
| without per-paper limit | 0.875 | 42 | 0 / 0 |
| Baseline | 0.637 | 30 | 19 / 0 |

BM25 and routing by name were the two largest contributors in every run: with both embedding models tested, and before and after the cards and contexts were added.

Key-phrase recall understates answer quality. In held-out set 3, the false-premise question scored 0 in this test, yet both setups corrected the premise using other passages that said the same thing. The test is best used to compare setups, not as an absolute measure.

## Embedding model

| Setup | bge-small | bge-base |
|---|---|---|
| Full system | 0.795 | 0.779 |
| without BM25 | 0.618 | 0.721 |
| Baseline | 0.547 | 0.579 |

(Measured before the cards and contexts were added.)

A larger embedding model helps when there is no BM25 (both the system without BM25 and the baseline improved), but not in the hybrid system, where BM25 already finds the exact terms. bge-small was kept: it is about three times smaller and faster.

## Answering model

In an early, informal comparison on seven questions (the script is no longer part of the project), Haiku answered as accurately as Sonnet at a fraction of the cost. Sonnet's answers were somewhat more detailed, but not more correct, so Haiku was chosen.