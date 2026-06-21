# TakeMeter — Demo Video Script (~4 min, one take)

Recording setup: start `streamlit run app.py`, open `http://localhost:8501`,
have this evaluation README open in a second tab. Screen-record with voice.
Read the **[SAY]** lines; do the **(DO)** actions. `media/takemeter_demo.gif`
shows the four classifications if you want to rehearse.

---

### 0:00 — Intro (~20s)
**[SAY]** "This is TakeMeter — a text classifier that sorts r/nba comments into
three discourse types: *analysis*, a claim backed by real evidence; *hot_take*, a
bold opinion with no real support; and *reaction*, raw in-the-moment emotion. I
fine-tuned DistilBERT on 281 hand-labeled comments and compared it to a zero-shot
Groq baseline. Let me show the model running, then the results."

### 0:20 — Correct prediction #1: analysis (~40s)
**(DO)** Paste: *"OKC forces the most turnovers in the league and turns them into
transition points — that +6 points-off-turnovers margin is the whole offense."*
Click **Classify**.
**[SAY]** "Predicted **analysis**, 81% confident — and that's right. It names a
specific mechanism, forced turnovers becoming transition points, and a concrete
+6 margin used as actual reasoning. That's the definition of analysis, and the
model's confident because the signal is clean."

### 1:00 — Correct prediction #2: reaction (~25s)
**(DO)** Replace with: *"WHAT A SHOT. I'm shaking. Game 7 baby, LETS GOOOO!!!"*
Click **Classify**.
**[SAY]** "**Reaction**, 72%. Pure emotion, no argument — the caps and the
exclamation are unmistakable. Reaction is the one class the model gets perfect,
F1 of 1.0, because its form and its meaning are the same thing."

### 1:25 — Correct prediction #3: hot_take (~25s)
**(DO)** Replace with: *"LeBron is washed, time to admit it, the Lakers should
just move on already."* Click **Classify**.
**[SAY]** "**Hot_take**, 59%. A bold claim with zero evidence behind it. Note the
lower confidence — the model is less sure here, which becomes important in a
second."

### 1:50 — The incorrect prediction (the key moment) (~50s)
**(DO)** Replace with: *"Jokic's stats are empty, triple-doubles in garbage time,
the Nuggets are nothing without him so how good is he really."* Click **Classify**.
**[SAY]** "Now watch this. The model says **analysis**, 67% — but this is a
**hot take**. It's an insult that just name-drops stats; 'triple-doubles' is used
to *dismiss* Jokic, not to reason about him. The model never learned that
distinction. With only 196 training examples it latched onto a shortcut: *if the
text mentions a stat, call it analysis*. This single example is my entire failure
mode — and every one of the model's eight test-set errors is exactly this:
hot takes with stat-vocabulary, laundered into analysis."

### 2:40 — Evaluation report walkthrough (~70s)
**(DO)** Switch to the README; scroll to §6.1, then the confusion matrix, then §6.3a.
**[SAY]** "Here are the numbers. The headline is honest and a little surprising:
the **zero-shot Groq baseline beats my fine-tuned model, 97.7% to 81.4%.**
Fine-tuning a small model on a few hundred examples did *not* beat a big
instruction-tuned LLM that already understands the nuance. The confusion matrix
shows the fine-tuned model's errors are 100% one-directional — hot_take into
analysis — while the baseline's single error points the other way. They're never
both wrong on the same comment. I checked for leakage and imbalance; there's
none. The takeaway: for a subtle, low-data, reasoning-based distinction,
zero-shot prompting of a large model is the right tool, and the fine-tuned
model's value is mainly diagnostic — its failures made the task legible."

### 3:50 — Close (~15s)
**[SAY]** "So TakeMeter works as a soft triage signal — it nails reaction and is
well-calibrated, every prediction above 70% confidence was correct — but the
analysis-versus-hot-take line is genuinely hard, and that's the most interesting
thing it taught me. Thanks for watching."
