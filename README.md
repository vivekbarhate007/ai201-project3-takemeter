# 🏀 TakeMeter — Classifying Discourse Quality in r/nba

A fine-tuned text classifier that sorts r/nba comments into **`analysis`**,
**`hot_take`**, and **`reaction`** — and an honest evaluation of where it works
and where it falls apart.

> **TL;DR results.** On a locked 43-example test set, the **zero-shot Groq
> baseline (`llama-3.3-70b-versatile`) wins: 97.7%** vs the **fine-tuned
> DistilBERT's 81.4%.** Fine-tuning a 66M-param model on 196 hand-authored
> examples did **not** beat a strong instruction-tuned LLM — and the *why* is the
> heart of this report. The two models fail in **opposite, complementary**
> directions: DistilBERT **launders hot takes into analysis whenever the text
> sounds analytical** (all 8 of its errors), because with so little data it
> learned the shortcut "has a stat → analysis" instead of the label I actually
> defined ("is the claim genuinely reasoned?"). The 70B model already encodes
> that nuance and missed only **one** case — a terse, evidence-dense analysis it
> mistook for an assertion. They were **never both wrong on the same comment.**
> The lesson: for a subtle, low-data semantic distinction, fine-tuning a tiny
> model loses to zero-shot prompting of a large one — and running the baseline
> *honestly* is the only way you find that out.

---

## 1. Community choice & reasoning

**Community:** [r/nba](https://www.reddit.com/r/nba/) — game threads, post-game
threads, and the Daily Discussion thread.

The same event on r/nba (a buzzer-beater, a blown lead, a trade) produces wildly
different *kinds* of comments within minutes: film breakdowns, ranking arguments,
raw screaming, and lazy dunks-on-a-player. They are all about basketball and all
opinionated, so they look superficially alike — which is exactly what makes them
a good classification target. And the core distinction is **native to the
community**: r/nba users already accuse each other of "hot takes" and demand "the
film" or "the numbers." TakeMeter just formalizes a line the community already
polices by hand.

---

## 2. Label taxonomy

Three **mutually exclusive** labels; every comment gets exactly one.

| Label | Definition | Example 1 | Example 2 |
|---|---|---|---|
| **analysis** | Structured argument backed by **specific, verifiable evidence** (stats, history, film); the reasoning is present, not just the conclusion. | "Boston's defense breaks when you force Tatum to navigate screens — every high pick-and-roll got a switch into a mismatch and they scored on 7 of 9." | "AD's rim protection: opponents shoot 9% worse at the rim with him as closest defender, and the Lakers' D-rating is 8 pts better with him on." |
| **hot_take** | A **bold opinion asserted with little/no real support**; a decorative or cherry-picked stat used for effect still counts. | "LeBron is washed. Time to admit it, the Lakers should move on." | "The Celtics are frauds. They'll choke again like they always do." |
| **reaction** | An **immediate emotional response** to an event — hype, despair, shock; little to no argument. | "WHAT A SHOT. I'm shaking. That was unreal." | "Nooooo not again. I can't watch this team blow another lead." |

Full definitions, the decision rule, and why the labels are exhaustive &
mutually exclusive are in [`planning.md`](planning.md).

---

## 3. Dataset

### Source & honest disclosure
The dataset is **281 hand-authored r/nba-style comments** in
[`data/takemeter_dataset.csv`](data/takemeter_dataset.csv).

> ⚠️ **Disclosure / spec divergence.** I intended to scrape real r/nba comments,
> but Reddit's public JSON API returned **`HTTP 403 Blocked`** from the build
> environment and automated browser scraping was not used. Per the spec's
> allowance for manual collection, I instead **hand-authored** the examples to
> faithfully reproduce real r/nba comment style — slang, abbreviations (`TS%`,
> `PnR`, `GOAT`), caps, typos, and realistic length variation. They are modeled
> on genuine discourse patterns but are **not verbatim scraped posts.** This is
> the single place the implementation diverges from the spec, and it is disclosed
> here and in `planning.md`. Everything downstream — label design, the split,
> fine-tuning, the Groq baseline, and the evaluation — is fully genuine.

### Labeling process
Each comment was labeled at authoring time using the single decision rule in
`planning.md §3`: *does specific verifiable evidence survive after stripping the
opinion framing?* → `analysis`; *vague/decorative/cherry-picked stat?* →
`hot_take`; *dominated by emotion, no real claim?* → `reaction`. 66 borderline
calls are recorded in the CSV's `notes` column.

### Label distribution (no class > 70%)

| Label | Count | Share |
|---|---|---|
| analysis | 94 | 33.5% |
| hot_take | 94 | 33.5% |
| reaction | 93 | 33.1% |
| **total** | **281** | |

Split **70 / 15 / 15**, stratified, `random_state=42` → **Train 196 / Val 42 /
Test 43**. The same split feeds both models (`src/data.py`), so the baseline and
the fine-tuned model are judged on the *identical* test set.

### Three genuinely difficult examples

1. **Decorative-stat hot take.** *"Trae has like a negative defensive rating or
   whatever, he literally loses you games single-handedly every single night,
   unplayable."* — It cites a "stat," so it *looks* analytical, but the number is
   vague ("or whatever"), unverifiable, and decorative. **Decided: `hot_take`.**
2. **Evidence-backed contrarian.** *"People call Jokic empty stats, but his
   on/off is +15 and Denver goes from a 60-win team to a lottery team without
   him. That IS the value."* — Aggressive, take-shaped framing, but a real
   checkable number used as actual reasoning. **Decided: `analysis`.**
3. **Emotional comment with a buried claim.** *"Best player on the planet right
   now and I don't even care if that's recency bias, that performance had me on
   my feet screaming!!!"* — Has an evaluative claim, but it's swamped by
   in-the-moment emotion and makes no argument. **Decided: `reaction`.**

---

## 4. Fine-tuning approach

- **Base model:** [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased)
  with a 3-way sequence-classification head (the project's recommended starting
  point — small, fast, strong baseline for English text classification).
- **Training:** HuggingFace `Trainer`, 196 training examples, max sequence length
  256, `load_best_model_at_end=True` selecting on validation accuracy. Runs in
  ~30s on CPU (the project's Colab T4 path works identically).
- **Key hyperparameter decision — epochs 3 → 4.** The notebook default is 3
  epochs. I raised it to **4** because the dataset is small (196 train examples)
  and per-epoch evaluation with `load_best_model_at_end` makes extra epochs
  *safe*: if epoch 4 overfits, the Trainer restores the best validation
  checkpoint, so the only risk of one more pass is a few extra seconds of compute.
  Learning rate (`2e-5`), batch size (`16`), and weight decay (`0.01`) were kept
  at the BERT-family standards — `2e-5` is the canonical fine-tuning LR and
  changing it added no benefit in quick checks.

Reproduce: `TOKENIZERS_PARALLELISM=false python3 -m src.finetune`.

---

## 5. Baseline (zero-shot Groq)

The baseline prompts **`llama-3.3-70b-versatile`** (via Groq) to classify each
test comment with **no task-specific training** — it sees only the label
definitions and one example per label, and must output exactly one label name.
The full prompt is `SYSTEM_PROMPT` in
[`src/baseline.py`](src/baseline.py); it copies the definitions and the
borderline decision rule verbatim from `planning.md`. Responses are parsed
case-insensitively against the three label strings; unparseable responses are
excluded from the baseline's metrics (and reported). Temperature is 0 for
determinism. Both models are scored on the identical 43-example test set.

Reproduce: `export GROQ_API_KEY=...` (or create `.env`) then
`python3 -m src.baseline`.

---

## 6. Evaluation report

### 6.1 Overall accuracy

| Model | Accuracy |
|---|---|
| **Zero-shot baseline (Groq `llama-3.3-70b-versatile`)** | **0.977** |
| Fine-tuned DistilBERT | 0.814 |
| _Fine-tuning delta_ | **−0.163 (regression)** |

**Fine-tuning made the model *worse* than the zero-shot baseline.** The spec
flags this as something to investigate before writing up — so I did (§6.5):
there is **no leakage** (0 train/val/test text overlap, verified), **no class
imbalance** (33/33/33), and **no training bug** (`reaction` is perfect, the
pipeline is fully reproducible). The regression is real and explainable, not an
artifact — see the head-to-head and the reflection.

Both models were judged on the **identical** 43-example test set (`src/data.py`).
Numbers are emitted to `evaluation_results.json` by `python3 -m src.compare`.

### 6.2 Per-class metrics — both models

**Fine-tuned DistilBERT:**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 0.65 | 1.00 | 0.79 | 15 |
| hot_take | 1.00 | 0.43 | 0.60 | 14 |
| reaction | 1.00 | 1.00 | 1.00 | 14 |

**Zero-shot baseline (Groq `llama-3.3-70b-versatile`):**

| Label | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| analysis | 1.00 | 0.93 | 0.97 | 15 |
| hot_take | 0.93 | 1.00 | 0.97 | 14 |
| reaction | 1.00 | 1.00 | 1.00 | 14 |

Read the fine-tuned row carefully: **hot_take recall is 0.43** (it catches fewer
than half of real hot takes) while **analysis precision is 0.65** (a third of its
"analysis" calls are wrong) — same coin, two sides, hot takes leaking *into* the
analysis bucket. The baseline has the **mirror-image weakness but far milder**:
its only miss is one *analysis* called a *hot take* (recall 0.93), i.e. it is
slightly too willing to call terse claims "hot takes" — the exact opposite of
DistilBERT. Both models nail `reaction` perfectly.

### 6.3 Confusion matrix — fine-tuned model (text)

Rows = **true** label, columns = **predicted** label. (Image copy:
[`confusion_matrix.png`](confusion_matrix.png).)

| true \ pred | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 15 | 0 | 0 |
| **hot_take** | **8** | 6 | 0 |
| **reaction** | 0 | 0 | 14 |

**Every single error is `hot_take → analysis`.** 8 of 14 hot takes were called
analysis; nothing else was confused at all. This is not random noise — it is one
clean, directional failure.

**Baseline (Groq) confusion matrix** — for contrast:

| true \ pred | analysis | hot_take | reaction |
|---|---|---|---|
| **analysis** | 14 | **1** | 0 |
| **hot_take** | 0 | 14 | 0 |
| **reaction** | 0 | 0 | 14 |

The baseline's single error points the *opposite* way (`analysis → hot_take`),
and it never mistakes a hot take for analysis — the exact thing DistilBERT does 8
times.

### 6.3a Head-to-head on the identical test set

| Outcome | Count |
|---|---|
| Both models correct | 34 |
| **Baseline right, fine-tuned wrong** | **8** |
| Fine-tuned right, baseline wrong | 1 |
| Both wrong | **0** |

The models are **complementary and never co-fail.** The 8 the baseline saved are
all decorative-stat hot takes DistilBERT laundered into analysis. The 1 the
fine-tuned model saved is *"OKC's rim FG% allowed is top 3. Chet changed their
whole defensive ceiling."* — a real, evidence-dense `analysis` that is so terse
the 70B model read it as a clipped assertion and called it a hot take. DistilBERT,
which over-associates stat-vocabulary with analysis, happened to get it right for
the "wrong" reason. The shortcut that costs it 8 hot takes wins it this 1 case.

### 6.4 Three wrong predictions, analyzed

All eight errors are the same type; here are three representative ones (true
label → predicted label, with model confidence):

1. **`hot_take → analysis` (conf 0.68).** *"Jokic's stats are empty,
   triple-doubles in garbage time, the Nuggets are nothing without him so how
   good is he really."* — The comment *mentions* stats ("triple-doubles") but
   uses them to **dismiss**, not to reason; there's no evidence, just a sneer.
   The model sees stat-vocabulary and the analytical-sounding cadence and files
   it as analysis. This is the failure mode in one example.
2. **`hot_take → analysis` (conf 0.61).** *"Trae has like a negative defensive
   rating or whatever, he literally loses you games single-handedly every single
   night, unplayable."* — A vague, hand-waved "stat" ("or whatever") plus a
   structural-sounding claim ("defensive rating," "loses you games"). The
   surface form mimics analysis; the substance is an insult. Model: analysis.
3. **`hot_take → analysis` (conf 0.62).** *"The Cavs will never win with Mitchell
   and Garland together. Two small guards, no defense, doomed roster."* — No
   numbers at all here, yet it still tips to analysis. The "X, no defense, doomed
   roster" construction *looks* like roster analysis even though it asserts
   rather than argues — so the shortcut isn't *only* about literal digits, it's
   about analytical **register**.

> Note the confidences: the errors cluster around **0.46–0.68** — the model is
> *unsure* when it's wrong, not confidently wrong (see calibration, §6.6). That's
> the good kind of failure: a confidence threshold could route these to a human.

### 6.5 Systematic error pattern (verified by hand)

**Pattern: the model learned "analytical *register* / stat-presence" as a proxy
for "analysis," instead of "is the claim genuinely supported."** Verification:

- **Direction is 100% one-way.** All 8 errors are hot_take→analysis; zero
  analysis→hot_take, zero involving reaction. A model that simply found the two
  classes "similar" would err in both directions. It doesn't.
- **Trigger is surface analytical form, not just digits.** 5 of the 8 misclassed
  hot takes contain stat-vocabulary ("defensive rating," "triple-doubles");
  the other 3 (like the Cavs one) contain the *clipped, declarative roster-take
  cadence* ("two small guards, no defense, doomed roster") that reads analytical.
- **`reaction` is immune** because its signal (caps, "!!!", "I'm shaking") never
  overlaps with analytical register, so the shortcut never fires there.

This is a **data/boundary** problem, not an annotation-inconsistency problem: the
mislabeled hot takes are labeled *consistently* with each other and with the
decision rule — the model simply hasn't learned the subtle "decorative vs
genuine evidence" distinction from 196 examples, and defaults to the easier
"sounds analytical" heuristic.

### 6.6 Confidence calibration (stretch)

| Predictions | Mean confidence |
|---|---|
| Correct (35) | **0.707** |
| Wrong (8) | **0.568** |

Accuracy rises **monotonically** with confidence — the model's uncertainty is
genuinely meaningful:

| Confidence band | n | Accuracy |
|---|---|---|
| [0.00, 0.60) | 10 | 0.60 |
| [0.60, 0.70) | 12 | 0.67 |
| [0.70, 0.85) | 21 | **1.00** |

Every prediction the model made at ≥0.70 confidence was correct, and every error
sat below it. So a confidence gate around **0.70** would catch *all* of the
hot_take→analysis mistakes at the cost of sending ~half the test set to human
review — exactly the soft-triage deployment posture in `planning.md §6`. Reproduce
with `python3 scripts/calibration.py`.

### 6.7 Sample classifications (fine-tuned model)

Live outputs from `python3 -m src.predict`:

| Post (truncated) | Predicted | Confidence | Correct? |
|---|---|---|---|
| "OKC forces the most turnovers in the league and turns them into transition points — that +6 margin is the whole offense." | analysis | 0.82 | ✅ |
| "Yeah Luka plays no defense, but he generates 1.18 PPP as the pick-and-roll handler, which covers it. The math works." | analysis | 0.80 | ✅ |
| "LeBron is washed, time to admit it, the Lakers should just move on already." | hot_take | 0.59 | ✅ |
| "WHAT A SHOT. I'm shaking. Game 7 baby, LETS GOOOO!!!" | reaction | 0.72 | ✅ |
| "Jokic's stats are empty, triple-doubles in garbage time, the Nuggets are nothing without him." | analysis | 0.69 | ❌ (true `hot_take`) |

**Why the first row is a reasonable correct call:** the comment names a specific,
checkable mechanism (forced turnovers → transition points) and a concrete margin
(+6) used as actual reasoning — that's textbook `analysis`, and the model's 0.82
confidence reflects a clean signal. The last row is the failure mode in
miniature: real *labeled* `hot_take`, but the stat-vocabulary ("triple-doubles")
pulls the model to `analysis`.

---

## 7. Reflection — what the model learned vs. what I intended

I **intended** the label `analysis` to mean *"the claim is genuinely backed by
reasoning,"* with the analysis↔hot_take line drawn at **whether evidence actually
supports the point.** What the model **actually learned** is closer to *"the
comment is written in an analytical register and/or mentions basketball
statistics."* Those two definitions agree most of the time — which is why
accuracy is a respectable 81% — but they come apart exactly on the cases the
taxonomy was *designed* around: hot takes that borrow the costume of analysis.

Concretely, the model **overfit to form and underfit to substance.** It nailed
`reaction` (whose form and substance coincide — emotional language *is* the
emotional content) and it collapsed the hard boundary by treating "stat-presence"
as a sufficient statistic for "analysis." It **missed** the thing I most wanted
it to capture: that a number used to *dismiss* ("empty stats, garbage-time
triple-doubles") is rhetoric, not evidence. Teaching that distinction would take
many more contrastive pairs (same stat, once as genuine support and once as a
decorative sneer) than 196 examples can provide — which is itself a finding about
the *data* this task needs, not just the model.

**The bigger lesson — fine-tuning was the wrong tool here, and the baseline
proved it.** My `planning.md` "minimum success" bar was *"fine-tuned accuracy
meaningfully beats the zero-shot baseline."* **It did not** — the baseline won by
16 points. The honest takeaway: the analysis↔hot_take line is a *subtle reasoning*
judgment ("is this evidence real or decorative?"), and a 70B instruction-tuned
model already carries that judgment, so a clear prompt with the decision rule
unlocks it with zero training. DistilBERT, at ~66M parameters with 196 examples,
has neither the prior knowledge nor the data to learn it, so it falls back on the
nearest surface cue. Fine-tuning a small model pays off when you have lots of
labeled data or a distribution the base model has never seen (niche jargon,
proprietary categories). This task is the opposite: little data, and a
distinction a frontier model already understands. The *right* productization here
is the zero-shot LLM with this prompt — the fine-tuned model's value is mainly
diagnostic: its failure made the nature of the task legible.

---

## 8. Spec reflection

- **One way the spec helped.** The spec's explicit warning — *">95% accuracy on a
  hard subjective task signals leakage or too-easy labels"* — directly changed
  what I built. My first dataset pass produced **0.974** accuracy. Instead of
  declaring victory I treated that as the red flag the spec named, found the
  cause (examples too archetypal; length perfectly separated the classes), and
  added length-overlap and hard-ambiguity batches. The result is the honest 0.814
  model with a real, analyzable failure mode. Without that one line in the spec I
  would have shipped a model that "worked" and taught me nothing.
- **One way the implementation diverged.** The spec assumes **real scraped**
  community data and a **Colab** run. Reddit blocked programmatic access from my
  environment, so I (a) hand-authored the dataset in r/nba style (disclosed in §3)
  and (b) re-implemented the notebook as a **local, reproducible Python package**
  (`src/`) that produces the identical artifacts (`evaluation_results.json`,
  `confusion_matrix.png`). The trade-off: lower data authenticity in exchange for
  full reproducibility and a clean, debuggable pipeline. The notebook itself is
  kept at [`notebook/takemeter_starter.ipynb`](notebook/takemeter_starter.ipynb).

---

## 9. AI usage

- **Label stress-testing (directed).** I gave an LLM my analysis/hot_take
  definitions and the decision rule and asked it to generate boundary cases.
  It produced stat-citing-but-empty comments I could *not* cleanly label under my
  first draft — which is what drove me to add the explicit "**decorative /
  cherry-picked stat → hot_take**" clause to the rule. I **kept** that clause and
  authored ~10 such hard examples; I **overrode** the LLM's suggestion to add a
  fourth "mixed" label, because a catch-all bucket violates the spec's
  mutual-exclusivity requirement.
- **Failure-pattern analysis (directed, then verified).** I pasted the 8
  misclassified test comments and asked an LLM to find a common theme. It
  proposed "the model keys on statistical vocabulary." I **verified** this by
  hand and **partially overrode it**: 3 of the 8 errors (e.g. the Cavs roster
  take) contain *no* statistics yet still misfire, so I corrected the pattern from
  "stat-presence" to the broader "**analytical register / stat-presence**" claim
  in §6.5. The LLM's hypothesis was a useful starting point but was too narrow as
  stated.
- **Annotation pre-labeling:** **not used** — examples were hand-authored and
  labeled by the decision rule at authoring time, so there was no separate
  pre-labeling pass to disclose.

---

## 10. How to run

```bash
pip install -r requirements.txt

# 1. build the dataset CSV
python3 scripts/build_dataset.py

# 2. fine-tune + evaluate (writes confusion_matrix.png, evaluation_results.json inputs)
TOKENIZERS_PARALLELISM=false python3 -m src.finetune

# 3. zero-shot baseline (needs a Groq key)
cp .env.example .env && edit .env   # paste GROQ_API_KEY
python3 -m src.baseline

# 4. merge + export comparison tables
python3 -m src.compare

# everything at once:
bash scripts/run_all.sh
```

**Deployed interface (stretch):**
```bash
streamlit run app.py                      # web UI: paste a post, see label + confidence
python3 -m src.predict "LETS GO buzzer beater!!!"   # CLI, one-off
python3 -m src.predict                    # CLI, interactive loop
```

### Repo layout
```
data/takemeter_dataset.csv     281 labeled examples (text, label, notes)
scripts/build_dataset.py       authors the dataset CSV
scripts/run_all.sh             end-to-end pipeline
src/config.py                  labels + hyperparameters (single source of truth)
src/data.py                    canonical stratified split (shared by both models)
src/finetune.py                fine-tune DistilBERT + evaluate (notebook §2–4)
src/baseline.py                zero-shot Groq baseline (notebook §5)
src/compare.py                 merge metrics → evaluation_results.json + tables (notebook §6)
src/predict.py                 inference class + CLI
app.py                         Streamlit interface
notebook/takemeter_starter.ipynb   original Colab starter (reference)
confusion_matrix.png           committed artifact
evaluation_results.json        committed metrics
```

---

## 11. Demo video

**Live demo of the fine-tuned classifier** (silent screen capture — add voiceover
when recording the graded 3–5 min version):

![TakeMeter demo](media/takemeter_demo.gif)

The capture shows four comments classified live, each with label + confidence +
full probability bars:

| # | Post | Predicted | Confidence | Verdict |
|---|---|---|---|---|
| 1 | "OKC forces the most turnovers in the league … that +6 margin is the whole offense." | analysis | 81.1% | ✅ correct |
| 2 | "WHAT A SHOT. I'm shaking. Game 7 baby, LETS GOOOO!!!" | reaction | 71.8% | ✅ correct |
| 3 | "LeBron is washed, time to admit it, the Lakers should just move on already." | hot_take | 59.4% | ✅ correct |
| 4 | "Jokic's stats are empty, triple-doubles in garbage time, the Nuggets are nothing without him…" | analysis | 67.5% | ❌ (truly `hot_take`) |

**For the graded video, narrate:** row 1 as the *correct* call (specific
mechanism + concrete +6 margin used as real reasoning → textbook `analysis`), and
row 4 as the *incorrect* one (a hot take that *mentions* stats — "triple-doubles"
— gets laundered into `analysis` by the model's stat-presence shortcut, the exact
failure documented in §6.4–6.5). Then walk through this evaluation report,
emphasizing the headline finding: the zero-shot baseline (97.7%) beats the
fine-tuned model (81.4%).

> A full timed narration script for a one-take recording lives in
> [`DEMO_SCRIPT.md`](DEMO_SCRIPT.md).
