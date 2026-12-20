# signal-ai-language: two AIs invent a code to talk to each other

<img src="media/play.gif" width="320" align="right" alt="The sender sees a yellow square it never trained on, sends two signals, and the receiver picks the yellow square out of five">

Two tiny neural networks play a guessing game. One sees an object and sends two made-up signals; the other sees only the
signals and has to pick that object out of five. Nobody tells them what any signal means: they only ever hear "right" or
"wrong". After training, on shape–colour combinations they never practised, they pick right **78.1% of the time, against
20% for guessing and 70.8% for a player that understands only half the object** (n = 100 pairs). On objects they did
practise: **99.4%**.

So the code works far better than guessing on new combinations, but only about 7 points better than knowing just the
shape or just the colour. The codes are only partly readable: **17 of 100 pairs** made one where the first signal names the
shape and the second the colour.

```
sender sees    yellow square            (one of 5 objects this pair never trained on)
sender says    [stem] [spiral]          clearest pair: first signal = shape, second = colour
receiver sees  yellow circle, yellow triangle, yellow square, yellow star, blue heart
receiver picks yellow square            right
```

## Run it

```bash
pip install -r requirements.txt
python check.py                                                   # headline numbers from the shipped trace + re-run the shipped pairs (~2 s)
python train/sweep.py --only g5_V10_L2 --seeds 10 --steps 2000    # a quick taste: 10 pairs, ~10 s
python train/sweep.py --only g5_V10_L2                            # the headline setting: 100 pairs, ~2.5 min on a laptop CPU
python check.py runs/g5_V10_L2.pkl                                # score your own pairs the same way
```

A fresh laptop run of the headline setting gave 78.7% on never-seen objects and 99.5% on trained ones. Runs are not
bit-identical across machines and torch versions, so expect a point or so of drift.

**Watch the two AIs talk.** The page runs the trained networks live in your browser. It needs a static server (browsers
block ES modules on `file://`); from the repo root:

```bash
python -m http.server 8000
# then open http://localhost:8000/web/
```

Tap any object to make the sender describe it, replay real rounds from training, open the pair's dictionary, or send your
own two signals and see what the receiver makes of them.

## Results

The headline setting: 5 shapes x 5 colours, 10 signals, 2 per message, pick 1 of 5. Each pair trains on 20 objects and is
tested on the other 5. From [FINDINGS.md](FINDINGS.md):

| test, never-seen objects unless noted | result |
|---|---|
| Trained objects, line-up of 5 | **99.4%** |
| Never-seen objects, line-up of 5 | **78.1%** (pairs range from 38.6% to 100.0%) |
| ... guessing | 20% |
| ... understanding only the shape, or only the colour | 70.8% (21 of 100 pairs are at or below this) |
| Never-seen object picked out of all 25 | 32.2% (guessing 4%) |
| ... at least one of shape or colour right | 98.4% (guessing 36%) |
| Swap test: shape signal from one object + colour signal from another | 52.1% of picks land on the mix (guessing 8%) |
| Codes readable as "one signal for shape, one for colour" (synonyms allowed) | **17 of 100** (shuffled codes: 0 of 2,000) |
| Perfectly clean codes | 0 of 100 |
| Sender and receiver from different pairs, line-up of 5, all 25 objects | 19.9% (guessing 20%; real partners 95.2%) |

Across 18 settings (5x5 and 8x8 objects, 5/10/25 signals, messages of 1–3 signals), unseen accuracy ranged from 54.9% to
93.4%; longer messages helped most. The full sweep table, every n and the rules fixed in advance are in
[FINDINGS.md](FINDINGS.md).

## How it works

- **Sender:** one-hot shape + one-hot colour -> 64 tanh units -> a softmax over the 10 signals for each of the 2 positions.
- **Receiver:** embeds the message and each object in the line-up into 32 numbers and picks the best dot product.
- **Learning:** REINFORCE. After each round both networks get the same reward, 1 if the pick was right and 0 if not. No
  gradient passes between them, so any meaning in the signals has to be invented through play. A small entropy bonus keeps
  them exploring. 10,000 steps of 64 rounds; 100 pairs train side by side as one batched model (`train/game.py`).
- **Scoring is exact:** the sender's most likely message and the receiver's best pick, over every possible line-up of 4
  distractors (10,626 of them), not a sample of rounds.
- **The 70.8% baseline** is worked out exactly in `train/baseline.py`: a player that knows only the shape (or only the
  colour) and guesses among the matches.
- The browser runs the same arithmetic in `core/nets.js` and matches Python on every object and every possible message
  (`node tools/parity.mjs`).

## Caveats

- **78.1% is mostly half-understanding.** A player that got only the shape right would score 70.8% in the same game. When
  they must pick a new object out of all 25, they get both shape and colour right only 32.2% of the time.
- **The codes are only partly readable.** 17 of 100 pairs pass the readable rule, 0 of 100 the strict one, and codes keep
  drifting and using synonyms to the end of training.
- **The page shows picked pairs.** The clearest and the messiest of 100, chosen by a rule fixed before training; neither is
  typical. The GIF above is the clearest pair on unseen objects it gets right, with line-ups chosen by hand.
- **It is a code, not a language.** Two signals for 25 objects, no grammar, no new topics, and the receiver never talks
  back. Each code works only inside its own pair. The networks are handed shape and colour as separate inputs, so they never
  had to discover that objects have parts.
- One setting is the headline because it was named in advance, not because it was the best.

## Files

| file | what it does |
|---|---|
| `check.py` | recompute the headline from `traces/seeds/g5_V10_L2.json.gz`, re-run the two shipped pairs from their weights |
| `train/game.py` | the game, both networks, REINFORCE training, exact scoring |
| `train/sweep.py` | train pairs on your CPU (`--only`, `--seeds`, `--steps`) |
| `train/analyse.py` | read a code: dictionary, clean/readable rules, swap test, posdis, topographic similarity |
| `train/baseline.py` | the 70.8% half-understanding baseline, three ways |
| `train/kill.py`, `train/controls.py` | the small kill test and leak checks |
| `train/export.py` | your `runs/` -> FINDINGS.json, traces, and new weights for the page (overwrites the shipped ones) |
| `core/nets.js` | the trained networks' forward pass in JavaScript |
| `web/` | the browser player; `web/assets/` holds the two shipped pairs' weights and training log |
| `traces/` | result files the tables cite; `seeds/g5_V10_L2.json.gz` has every one of the 100 headline pairs |
| `FINDINGS.md`, `FINDINGS.json` | all results, with n and caveats |

## Credits

- The setup is a Lewis signalling game: David Lewis, *Convention* (1969); Brian Skyrms, *Signals* (2010).
- Neural networks playing referential games: Lazaridou, Peysakhovich, Baroni, [Multi-Agent Cooperation and the Emergence of (Natural) Language](https://arxiv.org/abs/1612.07182) (2016).
- Held-out combinations as the test, and the posdis score (our own implementation): Chaabouni et al., [Compositionality and Generalization in Emergent Languages](https://aclanthology.org/2020.acl-main.407) (ACL 2020). Survey: Lazaridou and Baroni, [Emergent Multi-Agent Communication in the Deep Learning Era](https://arxiv.org/abs/2006.02419).
- REINFORCE: R. J. Williams (1992).
- All art (players, shapes, signal marks) is drawn in code in `web/art.js`. The page uses system fonts only; no fonts or image assets are bundled.

MIT license.
