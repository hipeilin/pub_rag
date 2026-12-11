# Evaluation details

This document explains how the system was evaluated, what went wrong along the way, and how each problem was fixed and measured. The [README](README.md) has the summary.

## How answers were scored

Each question has an expected answer written from the papers. Every answer was scored by hand:

| Score | Meaning |
|---|---|
| 2 | Correct and complete |
| 1 | Partly correct, or missing an important part |
| 0 | Wrong, or the answer wasn't found |

Separately, each answer was checked for **invented facts**: claims not supported by the retrieved passages. None were found. Early versions did produce one misattribution (a reVISID passage described as VISID's), which tagging chunks with their system name fixed, and occasional over-general claims that a paper lacks something, which a prompt rule now prevents. In the final run, a few answers framed passages loosely (for example, describing reVISID's conformance checking as part of its evaluation when comparing evaluations), but none stated something the passages don't support.

The **baseline** is the first version of the system: embedding search only, 5 passages, and none of the retrieval components. The **improved** system is the final version described in the README. Both use the same index, prompt and answering model (Claude Haiku), so the comparison isolates the retrieval components.

## Results by question set

All runs use the final system. Scores are out of 2 points per question.

| Question set | Questions | Baseline | Improved | Fully correct (baseline / improved) |
|---|---|---|---|---|
| Development set | 30 | 43 / 60 | 57 / 60 | 19 / 27 |
| Held-out set 1 | 12 | 20 / 24 | 23 / 24 | 10 / 11 |
| Held-out set 2 | 6 | 10 / 12 | 10 / 12 | 4 / 4 |
| Held-out set 3 | 12 | 15 / 24 | 23 / 24 | 5 / 11 |
| All held-out sets | 30 | 45 / 60 | 56 / 60 | 19 / 26 |

The development set was used for tuning, so its improved score is optimistic. The held-out sets were written after the fixes they test and give the more honest estimate.

Held-out set 2 is a tie. Both setups answered its four focused questions correctly. Its two broad questions were partial in both: "What future work do the papers propose?" (the improved answer covered BEHAVE, VISID and the air traffic control paper, but not reVISID), and "How does reVISID's dataset differ from the datasets used in the other papers?", where the per-paper relevance check left out BEHAVE and the air traffic control paper. An earlier version, without the contexts, covered all four papers for that question, so this is a case where the relevance check is too strict.

## Held-out set 3, question by question

These 12 questions were written after all fixes and were not used for any tuning. The scores are from the final run; an earlier run on the same questions gave the same scores.

| Question | Type | Baseline | Improved | Note |
|---|---|---|---|---|
| Which of the papers studied museum or science center visitors, and how? | cross-paper | 1 | 2 | Baseline gave VISID only vaguely |
| Do any of the papers use eye-tracking data? | cross-paper | 1 | 2 | Baseline saw only the air traffic control paper |
| How do the different systems visualize a single user's sequence of actions? | cross-paper | 1 | 1 | Improved covered three of four papers |
| How many associate professors took part in the VISID pilot study? | number | 0 | 2 | Baseline didn't find the pilot's composition |
| What was the median event duration in the air traffic control data before and after the transformations? | number | 2 | 2 | |
| How does BEHAVE's clustering differ from VISID's? | comparison | 0 | 2 | Baseline found no BEHAVE passages |
| How does reVISID's similarity measure differ from the one in VISID? | comparison | 1 | 2 | Baseline found no reVISID details |
| What does the Holistic View in VISID show? | method | 1 | 2 | Baseline answer was vague |
| What do the triangle glyphs in reVISID's Cluster Pane represent? | method | 2 | 2 | |
| What is the difference between BEHAVE's sequential and durational modes? | method | 2 | 2 | |
| Why did VISID use process mining to describe its clusters? | false premise | 2 | 2 | Both corrected the premise |
| How much did it cost to build the Sweden in Numbers exhibit? | not covered | 2 | 2 | Both said it isn't covered |
| **Total** | | **15 / 24** | **23 / 24** | |

The gains come from comparisons, counts and cross-paper questions. On focused single-paper questions, both setups did well.

## Problems found, and how they were fixed

Each component of the final system was added to fix a failure seen in testing.

| Problem | Cause | Fix | Effect |
|---|---|---|---|
| Some answers stopped mid-sentence | Token limit of 600 was too low | Limit raised to 1500; stop reason recorded | No cut-off answers since |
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

A larger embedding model helps when embeddings work alone, but not in the hybrid system, where BM25 already finds the exact terms. bge-small was kept: it is about three times smaller, which matters for running in a browser.

## Answering model

In an early comparison on seven questions with the same retrieved passages, Claude Haiku answered as accurately as Claude Sonnet, at about a twentieth of the cost. The script for that comparison is no longer part of the project. Sonnet's answers were somewhat more detailed, but not more correct, so Haiku was chosen.