[中文](README.md) | **English**

# RNN Visualization

Recurrent Neural Network · Unrolled Over Time

An interactive visualization that unrolls a recurrent neural network (RNN) step by step and shows its calculations. The page interface is in Chinese.

It helps learners see how an RNN works: input vectors, how the hidden state is passed on, weight matrix math and the final classification.

**What this project shows for an AI product manager:**

- **Technical understanding:** can explain RNN input, hidden state, weight matrices, training data and evaluation, to work well with algorithm teams.
- **Acceptance and quality:** 64 end-to-end checks in Chrome, a Python/JS tokenizer comparison test, and results reported on a fixed test set never used for tuning.
- **User validation loop:** 5 users tested v1 and v2; "I can't follow the formula" became a P0 redesign, then was retested.

## At a glance (STAR)

| | |
| --- | --- |
| **Situation** | Beginners see one RNN formula and struggle to connect it with "sentence in, class out". |
| **Task** | Let people without an algorithm background follow every step and check it by hand. I owned product definition, acceptance criteria and trade-offs. |
| **Action** | Kept 3 dimensions; trained real parameters offline; added symbol and state-passing explanations; revised after two rounds of testing. |
| **Result** | First 5 users: solo completion rose from 60% to 100%; test accuracy 84.21%. Second group rated understanding 3.2/5; tables are now folded, not yet retested. |

## Users and pain point

**For:** AI product managers, students and non-algorithm colleagues who are new to RNNs.

**Pain:** textbooks give one line, `h_t = tanh(Wxh·x_t + Whh·h_{t-1} + bh)`, which is hard to connect with "sentence → hidden state → positive/negative". The goal is understanding, not top accuracy.

## Design trade-offs

| Trade-off | Choice | Why | Cost |
| --- | --- | --- | --- |
| Hidden size | Stay at 3 | 3×3 matrices can be shown and computed by hand | Small capacity |
| Token limit | 20 → 60 | Chinese sentences are often long | Long ones are still cut |
| Parameters | Random → trained offline | Random values make the result meaningless | Only a tiny model |
| Precision | Round to 2 decimals, then re-test | Shown numbers must be the ones used | Accuracy 84.64% → 84.21% |

![RNN unrolled over time](assets/preview.png)

## 🌐 Live demo

https://sjiayi093-debug.github.io/rnn-visualization/

Nothing to install; just open it in a browser.

## ✨ Core features

**1. Unrolled time steps**

* The full sequence from initial to final state.
* Input and hidden state at every step.
* How the hidden state moves between steps.

**2. Model parameters**

* Word vector size 3, hidden state size 3.
* Input weights Wxh, recurrent weights Whh and bias bh.
* Parameters come from offline training on public Chinese and English sentiment data (SST-2 + ChnSentiCorp), rounded to 2 decimals and stored in model.json; refreshing does not change them.
* Shows the word vectors of the current sentence; tokens outside the vocabulary are marked as using the `<UNK>` vector.

**3. Step-by-step calculation**

Input vector → state passing → linear combination → tanh → output

h(t) = tanh(Wxh · x(t) + Whh · h(t-1) + bh)

**4. Interaction**

* Next: advance one step. Autoplay: run the calculation. Reset: back to the start (parameters unchanged).
* A progress indicator for time steps.
* Shortcuts: → next, Space play / pause, R reset.
* Any input (each Chinese character, English word, number, punctuation mark or emoji is one token), up to 60 tokens.
* "Know the symbols first": plain-language explanations of x_t, h_{t-1}, Wxh, Whh, bh, h_t and score.
* Each step explains h_prev → Whh → v → +u+bh → z → tanh → h_t.

**5. Output**

The default sentence is "I love you, China!". You can enter any text; after confirming, the unrolled diagram is rebuilt from its tokens (up to 60).

Watch the state change step by step and see the final positive or negative result. The 3-dimensional RNN reaches 84.21% accuracy on the test set (2,544 / 3,021; majority-class baseline 53.8%).

## 🧠 How an RNN works

An RNN processes sequence data. Unlike a feed-forward network, it passes the previous step's hidden state to the current step, so earlier information is kept:

* take the current input,
* combine it with the previous hidden state,
* apply the weight matrices,
* update the hidden state with tanh,
* pass the new state to the next step.

## 🛠️ Technology

* HTML, CSS, JavaScript
* Vue for the interface
* LaTeX for formulas
* Mermaid for diagrams

## 🚀 Usage

**Online:** https://sjiayi093-debug.github.io/rnn-visualization/

**Local:** the page loads model.json with fetch, so opening index.html directly does not work (browsers block fetch under file://). Start a local server:

```bash
git clone https://github.com/sjiayi093-debug/rnn-visualization.git
cd rnn-visualization
python3 -m http.server 8765
```

Then visit http://127.0.0.1:8765/index.html. If model.json fails to load, the page shows an error with a retry button.

## 📁 Structure

```
rnn-visualization/
├── index.html          # home page
├── RNN.html            # visualization page (kept identical to index.html)
├── model.json          # trained weights, vocabulary and metrics
├── 模型图解.md           # model principle and calculation notes (Chinese)
├── assets/preview.png  # README screenshot
├── interview/          # case study and user testing (Chinese)
└── train/              # offline training and checks (not part of the page)
    ├── tokenizer.py                              # Python tokenizer, same rules as the page
    ├── tokenize_parity.py / tokenize_parity.mjs  # token-by-token Python / JS comparison
    ├── download_data.py                          # downloads SST-2 / ChnSentiCorp / weibo_senti_100k
    ├── data.py                                   # train/val/test split, vocabulary, encoding
    ├── train.py                                  # hand-written NumPy RNN (BPTT, Adam, early stop, dropout, label smoothing)
    ├── export_model.py                           # rounds, re-evaluates and exports model.json
    ├── e2e_test.mjs                              # end-to-end test in real Chrome
    └── training_report.json                      # full training, test and sample record
```

## 📌 Model and training

A small 3-dimensional RNN sentiment classifier that matches the formulas on the page exactly:

```
h(t) = tanh(Wxh · x(t) + Whh · h(t-1) + bh),  h0 = [0,0,0]
score = h0 + h1 + h2,  score ≥ 0 → positive, otherwise negative
```

* Data: SST-2 (English) + ChnSentiCorp (Chinese), trained together. Adding weibo_senti_100k (about 117,000 cleaned rows) and balancing the vocabulary did not improve validation, so it is not in the final model.
* Split: 75,128 train / 2,072 validation / 3,021 test (test never used for training or tuning). The official SST-2 test labels are not public (all -1), so the English test set is 1,821 rows held out from the official SST-2 train split with a fixed seed, stratified; the Chinese test set is the 1,200-row ChnSentiCorp test split.
* Vocabulary: 5,000 most frequent tokens + `<UNK>`.
* Size: Wxh 3×3, Whh 3×3, bh 3; 15,024 trainable parameters.
* Training: hand-written BPTT in NumPy, Adam, gradient clipping 1.0, early stopping on validation accuracy, best of seeds 41–45; embedding dropout 0.1 + label smoothing 0.05.
* Test accuracy with 2-decimal weights: **84.21%** (2,544 / 3,021), previous version 82.72%; baseline 53.8%. English 86.93%, Chinese 80.08%.
* The page accepts up to 60 tokens (longer input is cut with a notice), the same length as training and evaluation (previously 20).

Tuning (validation): 20 tokens 78.76% → 60 tokens 78.96% → + dropout 0.1 79.68% → + label smoothing 0.05 **80.65%** (final, test 84.21%). Runs with weibo_senti_100k scored lower (about 77.8%–78.7%).

The model is tiny and can be wrong on sarcasm, negation or long sentences. Full metrics, seeds and 8 sample predictions are in train/training_report.json (all 8 matched human judgment this run).

## 📈 Retrain

```bash
python3 train/download_data.py
python3 train/data.py --vocab-size 5000 --vocab-mode raw --exclude-weibo
python3 train/train.py --vocab-size 5000 --data-tag noweibo --seeds 41 42 43 44 45 --epochs 40 --lr 0.005 --dropout 0.1 --label-smoothing 0.05 --tag final --export
```

* Needs Python 3 (numpy, pandas, pyarrow, requests, regex).
* After training, train.py rounds the best weights to 2 decimals, re-evaluates on the test set and overwrites model.json and train/training_report.json.
* Re-export only: `python3 train/export_model.py --tag final`
* Tokenizer parity: `python3 train/tokenize_parity.py --all`
* End-to-end test in real Chrome (enable remote debugging at chrome://inspect/#remote-debugging): `node train/e2e_test.mjs`

## 🚀 Deployment

1. Commit and push to `main`.
2. GitHub Pages deploys from the root of `main`.
3. Verify at https://sjiayi093-debug.github.io/rnn-visualization/ with a hard refresh.
4. The page must be served over HTTP(S).

## 🎯 Goal

Turn the abstract calculations of an RNN into something visible, hands-on and easy to understand.

## Results: user testing

2026-12-18, 5 people, the same group before and after the redesign. Recorded by hand, no pre/post test or blind test; not a statistical conclusion.

| Measure | Before | After |
| --- | --- | --- |
| Finished the task alone | 60% | 100% |
| Could explain h at one step | 40% | 80% |
| Could explain how the hidden state is passed on | 60% | 100% |
| Self-rated understanding (of 5) | 3.6 | 4.6 |

> "I can clearly see how the previous hidden state takes part in the current calculation." (U03, translated)

> "I finally understand why the previous hidden state is needed… but explaining the math on my own is still a bit hard." (U04, translated)

### Second round: 5 other people (not only ML learners)

5 real users: a student who shops online often, an office worker who cooks, a person not used to digital products, an operations worker and a person with design and technical background. This tested the version before folding the parameter table; no retest yet.

| Measure | Result |
| --- | --- |
| Ran a new sentence | alone 3, with a hint 2 |
| Explained h at step 3 | yes 1, partly 3, no 1 |
| Explained how h is passed on | yes 2, vague 3 |
| Self-rated understanding (of 5) | average 3.2 |
| Recommend (0–10) | average 7.4 |

Much lower than the first group: it is still hard without background. The main block was too many matrices and formulas at once; the most useful parts were step-by-step play and "why the previous h is needed".

**Changed as a result:** the parameter table and the full matrix calculation are folded by default.

## Failure cases

1. **Version 1 was fun but not understood.** Only 60% finished alone, below the threshold set in advance; people were stuck on the letters in the formula and on why the previous h is needed. After adding symbol and state-passing explanations, the retest passed.
2. **A 20-token limit cut much of the Chinese input.** At 60, more than half of the Chinese review samples are still cut, so this is only partly solved.
3. **More data did not help.** Adding about 117,000 Weibo rows did not beat the original on validation, so it was left out.

## What I did and what AI did

- **Me:** product definition, acceptance criteria and key trade-offs, e.g. keeping 3 dimensions for hand calculation and keeping the test set out of tuning.
- **AI coding agent:** helped write code and run experiments.

**Short PRD and notes (Chinese):** [interview/01-项目案例.md](interview/01-项目案例.md)

## 📚 Case study and user testing

The one-page case study, test results, the **5-user v1→v2 retest** and raw data (in Chinese) are in [interview/README.md](interview/README.md) and [interview/用户测试结果.md](interview/用户测试结果.md). (A small non-random sample of 5 with no pre/post test; not a statistical conclusion.)
