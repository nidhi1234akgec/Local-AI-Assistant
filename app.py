import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/chat"

st.set_page_config(
    page_title="Local AI Assistant",
    page_icon="🧠",
    layout="centered"
)

# 🧠 Header
st.markdown("""
<h1 style='text-align:center; color:#2F6FED;'>
Local AI Assistant
</h1>
<p style='text-align:center; color:gray;'>
Continuous conversation with your local model
</p>
<hr>
""", unsafe_allow_html=True)


# 💬 memory
if "messages" not in st.session_state:
    st.session_state.messages = []


# 📜 chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])


# ⌨️ input
user_input = st.chat_input("Ask something...")

if user_input:

    # user message
    st.session_state.messages.append({"role": "user", "content": f"**You:** {user_input}"})

    with st.chat_message("user"):
        st.markdown(f"**You:** {user_input}")

    # 🤖 backend call
    with st.chat_message("assistant"):
        with st.spinner("🧠 Thinking..."):

            res = requests.post(API_URL, json={"prompt": user_input}).json()

    answer = res["response"]
    m = res["metrics"]

    ai_message = f"""
**Assistant:** {answer}

---

📊 **Metrics**

⏱️ Total Latency: `{m['total_latency']:.2f}s`  
⚡ Time to First Token: `{m['ttft']:.2f}s`  
🚀 Tokens Per Second: `{m['tps']:.2f}`
"""

    st.session_state.messages.append({"role": "assistant", "content": ai_message})

    with st.chat_message("assistant"):
        st.markdown(ai_message)