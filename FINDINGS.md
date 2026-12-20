# Findings

Every number here is measured in this repo. Machine-readable copy: [FINDINGS.json](FINDINGS.json). `python check.py` recomputes the headline from the shipped trace.

## The game
A sender sees one object (5 shapes x 5 colours = 25 objects) and sends 2 signals, each one of 10 made-up marks. A receiver sees only the signals and picks 1 of 5 objects. Both get 1 point when the pick is right, 0 when it is not, and nothing else passes between them. Both are small neural networks trained with REINFORCE, so no gradient flows from one to the other.

Each pair trains on 20 of the 25 objects. The other 5 are held out: one object from every shape and every colour, drawn at random per pair, so every shape and every colour is still seen in training, just never in that combination.

## Kill test: PASS
3 x 3 objects, 2 distractors (guessing = 33.3%), 2 signals from a set of 10, all 9 objects trained, limit 20 minutes.
- REINFORCE: 10 of 10 pairs pass 90% on trained objects, all ending at 100.0%. Every pair first passed 90% within 68 steps of 64 rounds. The whole run of 10 pairs took 20 s on 2 CPU threads.
- Gumbel-softmax (gradient flows through the message): 10 of 10 pairs pass, ending at 100.0%.
- Command: `python train/kill.py` -> `traces/kill.json`.
- Leak checks, `python train/controls.py` -> `traces/controls.json` (guessing = 33.3%): untrained pairs average 30.5% (n = 10); signals scrambled between rounds 33.8% (3 pairs x 3,000 rounds); coin-flip rewards 27.9% (n = 10); a separate re-implementation of play on trained pairs 100.0% (3 pairs x 3,000 rounds).

## The headline number
**On shape-colour pairings they never trained on, the pairs pick right 78.1% of the time. That is far above guessing (20%) but only 7.3 points above understanding half the object (70.8%).** On trained objects: 99.4%.

| Same line-up of 5, unseen object | Right picks |
| --- | --- |
| Guessing | 20% |
| Understanding ONE part (only the shape, or only the colour), then guessing among the matches | **70.8%** |
| The pairs, n = 100 | **78.1%** |

- **The half-understanding baseline, 70.8%.** Four of the other 24 objects share the known part. If k of them land in the line-up, the pick is right with chance 1 / (1 + k): the sum over k of C(4,k) x C(20,4-k) / C(24,4) / (1 + k). Command: `python train/baseline.py` -> `traces/baseline.json`. It gives 70.82% by formula, the same over all 10,626 possible line-ups, and 70.81% (shape) and 70.86% (colour) over 200,000 simulated rounds each.
- 21 of 100 pairs are at or below that line (1 of them exactly on it).
- **The harder test:** picking an unseen object from all 25, the pairs get both parts right only **32.2%** of the time (guessing 4%; understanding one part 20%). n = 500 unseen objects.
- n = 100 independent pairs; 5 shapes x 5 colours, 10 signals, 2 per message, 1 target + 4 distractors; 5 of 25 objects held out per pair (66 distinct held-out sets over 100 pairs).
- Spread over pairs on unseen objects: lowest 38.6%, median 79.2%, highest 100.0%, standard error 1.1 points. 3 of 100 pairs are perfect; 0 are at or below guessing.
- Accuracy is exact, not sampled: the usual (most likely) message, the best-scoring pick, over every possible line-up of 4 distractors from the other 24 objects.
- Replicate: the same settings trained again on other CPUs (not bit-identical): 78.7% unseen, 99.3% trained, n = 100. A third run with this repo's `python train/sweep.py --only g5_V10_L2` on a laptop CPU (2.4 minutes, torch 2.10) gave 78.7% unseen and 99.5% trained, with 20 of 100 readable codes and 1 of 100 clean. The first run stays the headline.

## Did they invent words for parts?
Partly. They reliably get one part of a new object across, and both parts about a third of the time:
- **One part, nearly always. Both, sometimes.** Make the receiver pick an unseen object out of all 25. It gets both parts right 32.2% of the time (guessing 4%), exactly one part right 66.2%, and neither 1.6%. At least one part right: 98.4% (guessing 36%). n = 500 unseen objects over 100 pairs.
- **Swap test.** Take the first signal from one object's message and the second from another's: 52.1% of picks from the whole grid land on a mix of the two objects (guessing 8%), 14.2% on one of the originals. n = 400 swaps for each of 100 pairs.
- **A perfectly clean code, no.** Rule set in advance: one position matches shape and the other colour, one signal per value, for at least 90% of objects. **0 of 100 pairs** meet it.
- **A readable code, sometimes.** Rule set in advance: the same, but synonyms are allowed (several signals may mean the same shape). **17 of 100 pairs** (14 of 100 in the replicate). Codes with their messages shuffled between objects: 0 of 2,000.
- Readable pairs do better on unseen objects: 90.4% against 75.6% for the rest (n = 17 and 83). This is a difference between groups, not proof of cause.
- **The code never freezes.** The chance of a sender giving a trained object the same message twice rises from 1.9% to 43.5%; only 42.8% of usual messages at half-way are still the usual message at the end (replicate run, n = 100 pairs). The small bonus for varied messages during training keeps synonyms alive.

## The two pairs in the browser page
Picked by a rule fixed before the sweep ran: the clearest pair has the highest clean score; the messiest has the lowest clean score among pairs that still score at least 99% on trained objects. Neither is typical.
- Clearest (pair 92). Its dictionary is read off the 20 trained objects only, then checked on all 25: the first signal gives the right shape for 24 of 25, the second the right colour for 24 of 25; on the 5 unseen objects alone, 4 and 5 of 5. It scores 93.3% on unseen objects in a line-up of 5. Picking from all 25 it gets 3 of its 5 unseen objects and misses the pink triangle and the green heart.
- Messiest (pair 5): read the same way, 15 and 18 of 25. It scores 70.0% on unseen objects, so a messy code still works. Its first signal sometimes stands for a colour and sometimes for a shape.
- The browser forward pass (`core/nets.js`) against Python, `node tools/parity.mjs` -> `traces/parity_result.json`: 0 of 50 messages differ, 0 of 200 picks differ (2 pairs, all 25 objects, all 100 possible messages).

## Sweep
"Unseen" = line-up of 5, guessing 20%. "Whole grid" = unseen object picked out of all objects. Rules for clean and readable as above. Swap: picks landing on a mix, guessing in brackets.

| Objects | Signals | Length | Pairs | Held out each | Trained | Unseen (lowest to highest) | Unseen, whole grid | Clean | Readable | Swap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5x5 | 10 | 2 | 100 | 5 | 99.4% | 78.1% (38.6 to 100.0) | 32.2% | 0 / 100 | 17 / 100 (0.0%) | 52.1% (8.0%) |
| 5x5 | 5 | 1 | 20 | 5 | 71.1% | 55.6% (36.1 to 69.2) | 4.0% | n/a | n/a | n/a |
| 5x5 | 10 | 1 | 20 | 5 | 86.2% | 63.8% (48.7 to 75.0) | 1.0% | n/a | n/a | n/a |
| 5x5 | 25 | 1 | 20 | 5 | 96.4% | 54.9% (27.1 to 71.5) | 3.0% | n/a | n/a | n/a |
| 5x5 | 5 | 2 | 20 | 5 | 98.3% | 68.9% (45.0 to 90.4) | 21.0% | 1 / 20 | 1 / 20 (0.0%) | 43.7% (8.0%) |
| 5x5 | 25 | 2 | 20 | 5 | 99.6% | 80.9% (62.8 to 96.7) | 34.0% | 0 / 20 | 11 / 20 (0.0%) | 52.8% (8.0%) |
| 5x5 | 5 | 3 | 20 | 5 | 99.2% | 82.1% (58.8 to 100.0) | 40.0% | 0 / 20 | 0 / 20 (0.0%) | n/a |
| 5x5 | 10 | 3 | 20 | 5 | 99.5% | 84.0% (61.0 to 100.0) | 46.0% | 0 / 20 | 3 / 20 (0.0%) | n/a |
| 5x5 | 25 | 3 | 20 | 5 | 99.6% | 88.1% (75.8 to 100.0) | 47.0% | 0 / 20 | 6 / 20 (0.0%) | n/a |
| 8x8 | 5 | 1 | 20 | 13 | 69.6% | 56.7% (49.3 to 68.0) | 1.2% | n/a | n/a | n/a |
| 8x8 | 10 | 1 | 20 | 13 | 84.0% | 73.7% (60.0 to 81.8) | 1.2% | n/a | n/a | n/a |
| 8x8 | 25 | 1 | 20 | 13 | 93.2% | 71.5% (57.2 to 81.9) | 0.4% | n/a | n/a | n/a |
| 8x8 | 5 | 2 | 20 | 13 | 94.9% | 74.7% (55.0 to 88.5) | 8.8% | 0 / 20 | 0 / 20 (0.0%) | 22.2% (3.1%) |
| 8x8 | 10 | 2 | 20 | 13 | 99.6% | 85.9% (76.3 to 98.1) | 29.2% | 1 / 20 | 3 / 20 (0.0%) | 51.6% (3.1%) |
| 8x8 | 25 | 2 | 20 | 13 | 99.8% | 88.5% (82.1 to 98.0) | 34.2% | 0 / 20 | 3 / 20 (0.0%) | 51.2% (3.1%) |
| 8x8 | 5 | 3 | 20 | 13 | 99.6% | 86.6% (69.0 to 96.3) | 33.1% | 0 / 20 | 0 / 20 (0.0%) | n/a |
| 8x8 | 10 | 3 | 20 | 13 | 99.8% | 91.6% (84.5 to 98.0) | 47.3% | 0 / 20 | 0 / 20 (0.0%) | n/a |
| 8x8 | 25 | 3 | 20 | 13 | 99.9% | 93.4% (82.6 to 99.5) | 59.6% | 0 / 20 | 3 / 20 (0.0%) | n/a |

- Best on unseen objects: 8x8 objects, 25 signals, length 3, 93.4%. Worst: 5x5 objects, 25 signals, length 1, 54.9%. The headline uses the setting named in advance (5x5, 10 signals, length 2), not the best one. Understanding one part would score 70.8% on 5x5 and 79.8% on 8x8, so judge the Unseen column against those as well as against guessing.
- Readable: the bracket is the share of 200 shuffled codes that pass the same rule. It is zero in every setting, so a readable code is not a fluke of the rule.
- One-signal settings with fewer signals than objects cannot give every object its own name, so trained accuracy is capped there.
- 10,000 steps of 64 rounds a pair, Adam, learning rate 0.002, entropy bonus 0.05 (sender) and 0.02 (receiver), in `train/hp.json`. These were chosen on trained-object accuracy only, in a small pilot (`traces/pilot_runs.json`); held-out accuracy was never used to pick a setting. The original sweep ran on rented 2-core cloud CPUs; `python train/sweep.py` runs the same code on a laptop.

## How far this is from a language
Very far. It is a fixed two-signal code for 25 objects, invented under direct pressure to succeed at one guessing game. There is no grammar, no new topics, no questions, no turn-taking: the receiver never speaks. Each code works only inside its own pair: a sender and a receiver from different pairs score 19.9% over all 25 objects (guessing 20%, 9,900 pairings), against 95.2% for partners. The networks are also handed shape and colour as separate inputs, so they did not have to discover that objects have parts.

Not supported by these results: "they understood new objects", "78.1% proves they combine shape and colour", "they invented a language", "one word for each shape and one for each colour" (as a general result), "the code settled".

## Rules fixed in advance
- REINFORCE rather than Gumbel-softmax for the main runs, so "both score only when the pick is right" is literally true.
- Hyper-parameters chosen on trained-object accuracy only.
- Accuracy computed exactly over every line-up, not sampled.
- The clean-code rule (and the synonyms-allowed "readable" version), the swap test, the headline setting and the rule for which two pairs are shown were all written down before any 5x5 code was looked at.
- The dictionaries are read from the 20 trained objects only, so the unseen objects never help to write the dictionary that explains them.
