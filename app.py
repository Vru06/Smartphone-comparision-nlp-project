import os
import json
import tempfile
import textwrap
from typing import Dict, Any, List
from pathlib import Path
import pandas as pd
import numpy as np
import streamlit as st



# Optional OpenAI import
try:
    import openai
    OPENAI_AVAILABLE = True
except Exception:
    OPENAI_AVAILABLE = False

# -------------------------
# Basic config & CSS
# -------------------------
st.set_page_config(page_title="Smartphone NLP Comparison", layout="wide", initial_sidebar_state="expanded")

st.markdown(
    """
    <style>
    .title { font-size: 36px; font-weight: 800; color:#0B6EBD; text-align:center; margin-bottom:6px; }
    .subtitle { font-size:14px; color: #444444; text-align:center; margin-bottom:20px;}
    .card { padding:16px; border-radius:12px; background:#ffffff; box-shadow: 0 6px 18px rgba(11,110,189,0.08); color:#000000 !important; }
    .card h3, .card p, .card span { color:#000000 !important; }
    .chip { display:inline-block; padding:6px 12px; border-radius:20px; background:#0b6ebd; color:white; font-weight:600; }
    .small { font-size:12px; color:#333333; }
    .score-tag { padding:8px 14px; background:#0b6ebd; color:white; border-radius:12px; font-weight:700; display:inline-block; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='title'>📱 Smartphone NLP Comparison Assistant</div>", unsafe_allow_html=True)
st.markdown("<div class='subtitle'>Ask naturally, compare specs, get friendly explanations. </div>", unsafe_allow_html=True)

# -------------------------
# Check API key (load early)
# -------------------------
OPENAI_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_KEY:
    st.sidebar.success("OpenAI API key found.")
else:
    st.sidebar.info("OpenAI API key NOT set. Using rule-based fallback for NLP and no Whisper transcription.")

# -------------------------
# Load data
# -------------------------
@st.cache_data
def load_data():
    raw_path = "smartphone.csv"
    norm_path = "cleaned_smartphone_data.csv"

    if not Path(raw_path).exists() or not Path(norm_path).exists():
        st.error("Data files not found. Make sure 'smartphone.csv' and 'cleaned_smartphone_data.csv' are in the app folder.")
        st.stop()
    df_raw = pd.read_csv(raw_path)
    df_norm = pd.read_csv(norm_path)
    return df_raw, df_norm

df_raw, df_norm = load_data()

# quick dataset dict for LLM context (small summary)
def dataset_summary(df_raw: pd.DataFrame, n_examples=6) -> str:
    example_rows = df_raw.head(n_examples).to_dict(orient="records")
    summary = {
        "num_phones": int(df_raw.shape[0]),
        "columns": list(df_raw.columns),
        "examples": example_rows
    }
    return json.dumps(summary, default=str, indent=2)

DATASET_SUMMARY = dataset_summary(df_raw)

# -------------------------
# Utility & NLP fallbacks
# -------------------------
def compute_score_from_norm(row: pd.Series) -> float:
    score = (
        row.get("RAM", 0) * 0.20 +
        row.get("Storage", 0) * 0.15 +
        row.get("battery_int", 0) * 0.15 +
        row.get("screen_size", 0) * 0.10 +
        row.get("rear_camera_mp", 0) * 0.20 +
        row.get("front_camera_mp", 0) * 0.10 +
        row.get("processor_encoded", 0) * 0.10
    )
    return float(score * 100)

def get_phone_row_raw(name: str) -> pd.Series:
    return df_raw[df_raw["name"] == name].iloc[0]

def get_phone_row_norm(name: str) -> pd.Series:
    return df_norm[df_norm["name"] == name].iloc[0]

def parse_requirements_rulebased(query: str) -> Dict[str, Any]:
    q = query.lower()
    req = {}
    if "battery" in q or "long battery" in q or "battery life" in q:
        req["battery_int"] = "high"
    if "camera" in q or "photography" in q or "photo" in q:
        req["rear_camera_mp"] = "high"
    if "front camera" in q or "selfie" in q:
        req["front_camera_mp"] = "high"
    if "gaming" in q or "game" in q or "fps" in q:
        req["processor_encoded"] = "high"
    if "under" in q and "₹" not in q:
        import re
        m = re.findall(r'under\s+(\d+)', q)
        if m:
            val = int(m[0])
            if val < 5000:
                val = val * 1000
            req["price_limit"] = val
    if "cheap" in q or "budget" in q or "affordable" in q:
        req["price_limit"] = int(df_raw["price"].quantile(0.35))
    return req

def recommend_by_requirements(req: Dict[str, Any], top_k=5) -> pd.DataFrame:
    df = df_raw.copy()
    if "price_limit" in req:
        df = df[df["price"] <= req["price_limit"]]
    if req.get("battery_int") == "high":
        df = df.sort_values("battery_int", ascending=False)
    if req.get("rear_camera_mp") == "high":
        df = df.sort_values("rear_camera_mp", ascending=False)
    if req.get("processor_encoded") == "high":
        if "benchmark_score" in df.columns:
            df = df.sort_values("benchmark_score", ascending=False)
        else:
            # fallback heuristic
            df = df.sort_values("RAM", ascending=False)
    return df.head(top_k)

# -------------------------
# OpenAI helpers
# -------------------------
def openai_chat_completion(system_prompt: str, messages: List[dict], model="gpt-3.5-turbo", max_tokens=600):
    if not OPENAI_AVAILABLE:
        raise RuntimeError("OpenAI python package not installed or import failed.")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY not set in environment.")
    openai.api_key = api_key
    resp = openai.ChatCompletion.create(
        model=model,
        messages=[{"role":"system","content":system_prompt}] + messages,
        max_tokens=max_tokens,
        temperature=0.2,
    )
    return resp["choices"][0]["message"]["content"]

# -------------------------
# Sidebar settings
# -------------------------
st.sidebar.markdown("## ⚙️ Settings")
use_llm = False
if OPENAI_AVAILABLE and OPENAI_KEY:
    st.sidebar.success("LLM available (OpenAI).")
    use_llm = st.sidebar.checkbox("Use OpenAI LLM for answers", value=True)
else:
    st.sidebar.info("OpenAI API key not found — using local rule-based NLP fallback.")
    use_llm = st.sidebar.checkbox("Force LLM (won't work without key)", value=False)

model_choice = None
if use_llm and OPENAI_AVAILABLE:
    model_choice = st.sidebar.selectbox("LLM Model", ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo"], index=2)

# -------------------------
# Main layout
# -------------------------
left_col, right_col = st.columns([2, 1])

with left_col:
    st.markdown("### 🔎 Compare Two Phones")
    c1, c2 = st.columns(2)
    phone_names = df_raw["name"].unique().tolist()
    with c1:
        phone1 = st.selectbox("Select Phone 1", phone_names, index=0)
    with c2:
        default_idx = 1 if len(phone_names) > 1 else 0
        phone2 = st.selectbox("Select Phone 2", phone_names, index=default_idx)

    if phone1 == phone2:
        st.warning("⚠️ Please select two different phones for comparison.")
    else:
        p1_raw = get_phone_row_raw(phone1)
        p2_raw = get_phone_row_raw(phone2)
        p1_norm = get_phone_row_norm(phone1)
        p2_norm = get_phone_row_norm(phone2)

        score1 = compute_score_from_norm(p1_norm)
        score2 = compute_score_from_norm(p2_norm)

        # Replace the previous card UI with simple lines (as requested)
        st.markdown(f"**{phone1} — Score: {score1:.2f}**")
        st.markdown(f"**{phone2} — Score: {score2:.2f}**")

        # Spec table
        features = [
            ("Price (₹)", p1_raw.get("price", ""), p2_raw.get("price", "")),
            ("SIM", p1_raw.get("sim", ""), p2_raw.get("sim", "")),
            ("Processor", p1_raw.get("processor", ""), p2_raw.get("processor", "")),
            ("Version", p1_raw.get("version", ""), p2_raw.get("version", "")),
            ("RAM (GB)", p1_raw.get("RAM", ""), p2_raw.get("RAM", "")),
            ("Storage (GB)", p1_raw.get("Storage", ""), p2_raw.get("Storage", "")),
            ("Battery (mAh)", p1_raw.get("battery_int", ""), p2_raw.get("battery_int", "")),
            ("Screen Size (in)", p1_raw.get("screen_size", ""), p2_raw.get("screen_size", "")),
            ("Rear Camera MP", p1_raw.get("rear_camera_mp", ""), p2_raw.get("rear_camera_mp", "")),
            ("Front Camera MP", p1_raw.get("front_camera_mp", ""), p2_raw.get("front_camera_mp", ""))
        ]
        comparison_df = pd.DataFrame(features, columns=["Feature", phone1, phone2])
        st.markdown("### 📊 Specification Comparison")
        st.dataframe(comparison_df, use_container_width=True)

        # Explanation generator
        st.markdown("### 📝 Explanation Generator")
        if st.button("Generate human-friendly explanation"):
            with st.spinner("Generating explanation..."):
                explanation_text = ""
                if use_llm and OPENAI_AVAILABLE:
                    system_prompt = "You are an expert smartphone analyst. Use the provided specs to write a concise, non-technical, user-friendly comparison that highlights which phone is better for photography, gaming, battery life, everyday use, and value."
                    messages = [
                        {"role":"user",
                         "content": f"Phone A: {json.dumps(p1_raw.to_dict(), default=str)}\n\nPhone B: {json.dumps(p2_raw.to_dict(), default=str)}\n\nWrite a 3-6 sentence comparison and conclude with a clear recommendation for different user types (photographer, gamer, budget buyer)."}
                    ]
                    try:
                        explanation_text = openai_chat_completion(system_prompt, messages, model=model_choice or "gpt-3.5-turbo")
                    except Exception as e:
                        explanation_text = f"(LLM error) {str(e)}\n\nFalling back to rule-based explanation."
                        use_llm = False
                if not use_llm:
                    lines = []
                    if float(p1_raw.get("battery_int", 0)) > float(p2_raw.get("battery_int", 0)):
                        lines.append(f"{phone1} has a larger battery ({p1_raw.get('battery_int')} mAh).")
                    elif float(p1_raw.get("battery_int", 0)) < float(p2_raw.get("battery_int", 0)):
                        lines.append(f"{phone2} has a larger battery ({p2_raw.get('battery_int')} mAh).")
                    if float(p1_raw.get("rear_camera_mp", 0)) > float(p2_raw.get("rear_camera_mp", 0)):
                        lines.append(f"{phone1} offers a higher rear camera resolution ({p1_raw.get('rear_camera_mp')} MP).")
                    elif float(p1_raw.get("rear_camera_mp", 0)) < float(p2_raw.get("rear_camera_mp", 0)):
                        lines.append(f"{phone2} offers a higher rear camera resolution ({p2_raw.get('rear_camera_mp')} MP).")
                    if float(p1_raw.get("RAM", 0)) > float(p2_raw.get("RAM", 0)):
                        lines.append(f"{phone1} has more RAM ({p1_raw.get('RAM')} GB).")
                    elif float(p1_raw.get("RAM", 0)) < float(p2_raw.get("RAM", 0)):
                        lines.append(f"{phone2} has more RAM ({p2_raw.get('RAM')} GB).")
                    if score1 > score2:
                        lines.append(f"Overall, {phone1} scores higher ({score1:.1f} vs {score2:.1f}).")
                    elif score1 < score2:
                        lines.append(f"Overall, {phone2} scores higher ({score2:.1f} vs {score1:.1f}).")
                    else:
                        lines.append("Both phones are similar in computed score.")
                    explanation_text = " ".join(lines)

                st.markdown(f"**Explanation:**\n\n{explanation_text}")


with right_col:
    st.markdown("### 💬 NLP Chatbot ")
    st.markdown("<div class='small'>Ask questions in natural language about any phone in the dataset or general queries like 'best phone under 20k for gaming'.</div>", unsafe_allow_html=True)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Chat input and send
    user_input = st.text_input("Chat with assistant", key="chat_input")
    if st.button("Send", key="send_btn") and user_input:
        if use_llm and OPENAI_AVAILABLE:
            system_prompt = textwrap.dedent(f"""
            You are a helpful smartphone expert assistant. You have access to a JSON summary of the dataset.
            Only use information from the dataset to answer factual questions about the phones (price, battery, RAM, camera, screen).
            If user asks for recommendations, provide 3 suggestions from the dataset with short reasons.
            Dataset summary:
            {DATASET_SUMMARY}
            """)
            messages = [{"role":"user", "content": user_input}]
            try:
                answer = openai_chat_completion(system_prompt, messages, model=model_choice or "gpt-3.5-turbo")
            except Exception as e:
                answer = f"(LLM error) {str(e)}\nFalling back to rule-based answer."
                req = parse_requirements_rulebased(user_input)
                recs = recommend_by_requirements(req, top_k=3)
                if not recs.empty:
                    rows = recs[["name","price","battery_int","RAM","rear_camera_mp"]].to_dict(orient="records")
                    answer = "Recommendations (rule-based):\n" + "\n".join([f"- {r['name']} | ₹{r['price']} | {r['battery_int']}mAh | {r['RAM']}GB | {r['rear_camera_mp']}MP" for r in rows])
        else:
            req = parse_requirements_rulebased(user_input)
            recs = recommend_by_requirements(req, top_k=3)
            if recs.empty:
                answer = "I couldn't find a direct match using the simple offline parser. Try asking differently (e.g., 'Best phone under 20000 for battery and camera')."
            else:
                rows = recs[["name","price","battery_int","RAM","rear_camera_mp"]].to_dict(orient="records")
                answer = "Recommendations:\n" + "\n".join([f"- {r['name']} | ₹{r['price']} | {r['battery_int']}mAh | {r['RAM']}GB | {r['rear_camera_mp']}MP" for r in rows])

        st.session_state.chat_history.append(("You", user_input))
        st.session_state.chat_history.append(("Assistant", answer))
        st.rerun()

    # Show chat history (most recent at top)
    if st.session_state.chat_history:
        for speaker, text in st.session_state.chat_history[::-1]:
            if speaker == "You":
                st.markdown(f"**You:** {text}")
            else:
                st.markdown(f"**Assistant:** {text}")


