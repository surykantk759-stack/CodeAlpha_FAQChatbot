"""
CodeAlpha AI Internship - Task 2: Chatbot for FAQs
Run:  python -m streamlit run app.py
"""
import streamlit as st

from chatbot import FAQBot

st.set_page_config(page_title="FAQ Chatbot", page_icon="🤖", layout="centered")


@st.cache_resource
def load_bot():
    return FAQBot()


bot = load_bot()

st.title("🤖 ShopEasy FAQ Chatbot")
st.caption("CodeAlpha AI Internship · Task 2 — ask me anything about orders, delivery, returns & payments")

st.session_state.setdefault("messages", [])


def ask(question: str):
    st.session_state.pending = question


with st.sidebar:
    st.header("Try asking")
    for q in bot.questions[:8]:
        st.button(q, on_click=ask, args=(q,), use_container_width=True)
    if st.button("🗑️ Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.write(m["content"])
        if m.get("meta"):
            st.caption(m["meta"])

query = st.chat_input("Type your question...") or st.session_state.pop("pending", None)

if query:
    with st.chat_message("user"):
        st.write(query)
    answer, matched, score = bot.get_answer(query)
    meta = f"Matched FAQ: “{matched}” · similarity {score:.2f}" if matched else None
    with st.chat_message("assistant"):
        st.write(answer)
        if meta:
            st.caption(meta)
    st.session_state.messages += [
        {"role": "user", "content": query},
        {"role": "assistant", "content": answer, "meta": meta},
    ]