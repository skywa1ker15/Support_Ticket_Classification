import streamlit as st

from model import build_model, classify, load_model
from train import load_data


@st.cache_resource(show_spinner="Training the model for the first time...")
def get_model():
    try:
        return load_model()
    except FileNotFoundError:
        train, _, _ = load_data()
        return build_model().fit(train["text"], train["category"])


def label(name):
    return name.replace("_", " ").strip(" ?").capitalize()


st.title("Support ticket classifier")
st.caption("Trained on 77 types of real banking support question. It only knows those topics.")
text = st.text_area("Ticket text", placeholder="My card still hasn't arrived after two weeks")

if st.button("Classify"):
    if not text.strip():
        st.warning("Enter the ticket text first.")
    else:
        result = classify(get_model(), text)
        st.metric(label(result["intent"]), f"{result['confidence']:.0%} confident")
        if result["needs_review"]:
            st.warning("Low confidence: send this one to a person.")
        st.write("Next most likely: " + ", ".join(
            f"{label(name)} ({score:.0%})" for name, score in result["alternatives"]))
