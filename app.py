"""TakeMeter — deployed interface (Streamlit).

Accepts a new r/nba post, runs it through the fine-tuned DistilBERT classifier,
and displays the predicted label and confidence.

Run:  streamlit run app.py
(Requires the fine-tuned model in outputs/takemeter-model — run
 `python3 -m src.finetune` first.)
"""
import os
import streamlit as st

from src.predict import TakeMeterClassifier
from src import config

LABEL_BLURB = {
    "analysis": "📊 Evidence-backed argument (stats, film, historical comparison).",
    "hot_take": "🔥 Bold opinion asserted without real supporting evidence.",
    "reaction": "😱 In-the-moment emotional response to a play or event.",
}
LABEL_COLOR = {"analysis": "#2563eb", "hot_take": "#dc2626", "reaction": "#16a34a"}

st.set_page_config(page_title="TakeMeter", page_icon="🏀")
st.title("🏀 TakeMeter")
st.caption("Fine-tuned DistilBERT · classifies r/nba discourse into "
           "analysis / hot_take / reaction")


@st.cache_resource
def get_classifier():
    if not os.path.isdir(config.MODEL_DIR):
        return None
    return TakeMeterClassifier()


clf = get_classifier()
if clf is None:
    st.error("Model not found. Run `python3 -m src.finetune` first to create "
             "outputs/takemeter-model.")
    st.stop()

examples = {
    "(type your own)": "",
    "Analysis": "OKC forces the most turnovers in the league and turns them into "
                "transition points — that +6 points-off-turnovers margin is the "
                "whole offense.",
    "Hot take": "LeBron is washed, time to admit it, the Lakers should move on.",
    "Reaction": "WHAT A SHOT. I'm shaking. Game 7 baby, LETS GOOOO!!!",
}
choice = st.selectbox("Try an example, or type your own below:", list(examples))
text = st.text_area("Post", value=examples[choice], height=120,
                    placeholder="Paste an r/nba comment...")

if st.button("Classify", type="primary") and text.strip():
    res = clf.classify(text)
    label = res["label"]
    st.markdown(
        f"<h2 style='color:{LABEL_COLOR[label]}'>{label} "
        f"<span style='font-size:0.6em;color:#666'>"
        f"({res['confidence']:.1%} confident)</span></h2>",
        unsafe_allow_html=True,
    )
    st.write(LABEL_BLURB[label])
    st.divider()
    st.caption("Full probability distribution")
    for lab in config.LABEL_NAMES:
        st.write(f"**{lab}** — {res['scores'][lab]:.1%}")
        st.progress(res["scores"][lab])
