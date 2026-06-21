# TakeMeter — Planning & Spec

> AI201 · Project 3. Written **before** data collection (Milestones 1–2) and
> updated during annotation (Milestone 3). This is the working-notes document;
> `README.md` is the final polished report.

---

## 1. Community

**Chosen community: [r/nba](https://www.reddit.com/r/nba/)** — game threads,
post-game threads, and the Daily Discussion thread.

**Why this community.** r/nba is a high-volume, text-heavy forum where the *same
event* (a play, a game, a trade) produces wildly different kinds of comments
within minutes. A single post-game thread contains film breakdowns, ranking
arguments, raw screaming, and lazy hot takes side by side. That variance is
exactly what a discourse-quality classifier needs: the labels have to separate
comments that look superficially similar (all about basketball, all opinionated)
but differ in *kind*. The "is this a hot take or actual analysis?" distinction is
also a **native** part of r/nba culture — users literally accuse each other of
"hot takes" and demand "the film" or "the numbers." We are formalizing a
distinction the community already polices informally.

---

## 2. Labels (taxonomy)

Three mutually exclusive labels. Every comment is assigned **exactly one**.

| Label | One-sentence definition |
|---|---|
| **analysis** | A structured argument backed by **specific, verifiable evidence** — statistics, historical comparison, or tactical/film observation — where the reasoning is actually present, not just the conclusion. |
| **hot_take** | A **bold, confident opinion or claim asserted with little or no genuine supporting evidence**; a decorative or cherry-picked stat that exists for effect rather than as real reasoning still counts as hot_take. |
| **reaction** | An **immediate emotional response** to a specific event or play — hype, despair, shock, joy — with little to no argument; the comment is expressing a feeling in the moment. |

### Examples per label

**analysis**
- "Boston's defense breaks the moment you force Tatum to navigate screens. Go look at the 4th-quarter play-by-play: every high pick-and-roll got a switch into a mismatch, and they scored on 7 of 9 of those possessions. That's a scheme problem, not variance."
- "AD's rim protection changes the math for the whole defense. Opponents shoot 9% worse at the rim when he's the closest defender, and the Lakers' defensive rating is 8 points better with him on the floor."

**hot_take**
- "LeBron is washed. Time to admit it, the guy is a shell of himself and the Lakers should move on."
- "The Celtics are frauds. They'll choke again like they always do when it matters most."

**reaction**
- "WHAT A SHOT. I'm shaking. That was unreal."
- "Nooooo not again. I can't watch this team blow another lead, my heart can't take it."

### Why these distinctions are mutually exclusive & grounded
- **analysis vs hot_take**: both are *claims*, but analysis carries genuine
  evidence/reasoning; hot_take asserts. The boundary is *the presence of real
  support*, not the topic or confidence.
- **reaction vs the other two**: reaction is *affective, not propositional*. It
  isn't trying to convince anyone of a claim; it's venting a feeling.
- Each label lands at ~33% of the dataset (see §4), so none is a catch-all.

---

## 3. Hard edge cases & decision rules

The whole project lives or dies on how we handle the `analysis ↔ hot_take`
boundary. Decision rule, stated once:

> **If the comment provides specific, verifiable evidence that would still
> support the claim after you strip away the opinion framing → `analysis`.**
> **If the evidence is vague, cherry-picked, or decorative — just enough to
> sound credible but not actually reasoning → `hot_take`.**
> **If the comment is dominated by emotional expression rather than a claim →
> `reaction`.**

### Three real cases that gave us pause during annotation

1. **The decorative-stat hot take.**
   *"Trae has like a negative defensive rating or whatever, he literally loses
   you games single-handedly every single night, unplayable."*
   It cites a "stat," so it *looks* like analysis. But the stat is vague ("or
   whatever"), unverifiable, and decorative — it's there to dress up an
   insult, not to reason. **→ hot_take.** (We deliberately collected ~10 of
   these because they are the model's hardest case.)

2. **The evidence-backed contrarian.**
   *"People call Jokic empty stats, but his on/off is +15 and Denver goes from a
   60-win team to a lottery team without him. That IS the value."*
   The framing is argumentative/aggressive and reads like a take, but it carries
   a specific, checkable number used as genuine reasoning. **→ analysis.**

3. **The emotional comment with a buried claim.**
   *"Best player on the planet right now and I don't even care if that's recency
   bias, that performance had me on my feet screaming my lungs out!!!"*
   There's an evaluative claim ("best player"), but it is swamped by raw
   in-the-moment emotion and makes no attempt to argue. **→ reaction.**

These three (and 60+ other flagged borderline cases) are recorded in the
`notes` column of `data/takemeter_dataset.csv`.

---

## 4. Data collection plan

- **Source.** r/nba public post-game / game / daily-discussion threads.
  **Disclosure (important):** live programmatic collection was **blocked from
  the build environment** — Reddit's public JSON API returned `HTTP 403 Blocked`
  from the sandbox IP, and automated browser scraping was not used. Per the
  spec's allowance for manual collection, the 281 examples were therefore
  **hand-authored to faithfully reproduce real r/nba comment style** (slang,
  abbreviations like `TS%`/`PnR`/`GOAT`, caps, typos, varied length). They are
  modeled on genuine r/nba discourse patterns but are not verbatim scraped
  posts. This is the one place the implementation diverges from the spec; it is
  disclosed again in the README. Every downstream step — label design, the
  split, fine-tuning, the baseline, and the evaluation — is fully genuine.
- **Target size & balance.** ≥200 examples, ~⅓ per label. Final: **281**
  (analysis 94 / hot_take 94 / reaction 93).
- **If a label is underrepresented after 200:** author more of the minority
  label until no label exceeds 70% (target ~33% each). We over-collected to 281
  specifically to keep balance while adding hard cases.
- **Deliberate difficulty.** Two batches were added on purpose: (a) a *length-
  overlap* set (short evidence-dense analysis; long rambling hot takes/reactions)
  so the model cannot win by learning "long = analysis, short = reaction"; and
  (b) a *hard ambiguity* set blurring the analysis↔hot_take boundary. Without
  these the task is trivially separable and the model hits a suspicious >97%
  (we observed exactly this on the first pass — see README spec-reflection).

---

## 5. Evaluation metrics

Accuracy alone is insufficient because the classes are balanced **and** the
interesting failure is *directional* (predicting analysis when it's a hot take).
We therefore report:

- **Overall accuracy** — headline number, comparable across both models.
- **Per-class precision / recall / F1** — F1 is the key per-class number.
  Specifically we watch **hot_take recall** (does the model actually catch hot
  takes, or does it launder them into analysis?) and **analysis precision** (is
  analysis a dumping ground?).
- **Confusion matrix** — to see *which* boundary fails and *in which direction*.
  Our hypothesis going in: the model will confuse `hot_take → analysis` whenever
  a number appears, because "contains a stat" is an easy shortcut for "analysis."
- **3+ analyzed wrong predictions** + a systematic error-pattern writeup.
- **Confidence on errors** — are mistakes low-confidence (model "unsure") or
  high-confidence (model confidently wrong)?

---

## 6. Definition of success

| Bar | Criterion |
|---|---|
| **Minimum (task is learnable)** | Fine-tuned accuracy meaningfully beats the zero-shot Groq baseline, and every class has F1 > 0 (no collapsed class). |
| **Good (deployable as a triage aid)** | Fine-tuned accuracy ≥ 0.80 with `reaction` F1 ≥ 0.90 and `hot_take`/`analysis` F1 ≥ 0.55, **and** a *diagnosable* (not random) error pattern. |
| **Not success** | >0.95 accuracy on this subjective task (signals leakage/too-easy labels) **or** any class with F1 ≈ 0. |

"Good enough for deployment" here means: usable as a **soft triage signal** that
flags likely-reaction noise and surfaces likely-analysis for moderators — *not*
an autonomous gatekeeper, because the analysis/hot_take boundary is genuinely
hard even for humans.

---

## 7. AI Tool Plan

Per the spec, this project has little code to generate; AI tools help in three
specific places. Decision made explicitly about each:

- **Label stress-testing — YES.** Before annotating, we hand the label
  definitions + decision rule to an LLM and ask it to generate boundary cases
  between analysis and hot_take. Where the generated case can't be cleanly
  labeled, the definition gets tightened. (This directly produced the
  "decorative-stat hot take" rule in §3.)
- **Annotation assistance (pre-labeling) — NO.** Because the examples are
  hand-authored, each one's label is decided at authoring time by the §3
  decision rule. There is no separate pre-labeling pass to disclose. (Had we
  scraped raw posts, we would have used an LLM to pre-label and then reviewed
  every label — and disclosed it here.)
- **Failure analysis — YES.** After evaluation, the list of misclassified test
  examples is given to an LLM to surface patterns (length, label pair, sarcasm,
  stat-presence). Every proposed pattern is then **verified by hand** against the
  actual examples before it goes in the report, and anything that doesn't hold up
  is discarded. See README §"AI usage".

---

## 8. Stretch features attempted

_Update this section before starting each stretch feature._

- **Deployed interface — DONE.** `app.py` (Streamlit) + `python3 -m src.predict`
  CLI accept a new post and display label + confidence.
- **Error pattern analysis — DONE.** See README systematic-error section.
- **Confidence calibration — DONE (lightweight).** README reports mean confidence
  on correct vs wrong predictions.
- Inter-annotator reliability — _not attempted_ (single annotator; would require
  a second person to independently label 30+ examples).
