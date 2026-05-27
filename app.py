"""Personal Health Insight Engine — main Streamlit application."""

import anthropic
import pandas as pd
import streamlit as st

import utils

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Personal Health Insight Engine",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🌿 Personal Health Insight Engine")
st.caption(
    "Upload your sleep & lifestyle data to uncover patterns and get AI-powered interpretations."
)

st.divider()

# ── Upload section ────────────────────────────────────────────────────────────
st.markdown("### Upload Your Data")
uploaded_file = st.file_uploader(
    "Sleep Health & Lifestyle CSV",
    type=["csv"],
    help="Expects the Kaggle Sleep Health & Lifestyle Dataset format.",
    label_visibility="collapsed",
)

if uploaded_file is None:
    st.info(
        "Upload a CSV to get started. "
        "This app works with the **Kaggle Sleep Health & Lifestyle Dataset** "
        "or any CSV containing the required columns."
    )
    with st.expander("Required columns"):
        st.code("\n".join(utils.REQUIRED_COLUMNS))
    st.stop()

# Load & validate ─────────────────────────────────────────────────────────────
try:
    raw_df = pd.read_csv(uploaded_file)
    df = utils.load_and_filter(raw_df)
except ValueError as exc:
    st.error(f"**Column validation failed.** {exc}")
    st.stop()
except Exception as exc:
    st.error(f"**Could not read the file.** {exc}")
    st.stop()

# Preview ─────────────────────────────────────────────────────────────────────
st.markdown("### Data Preview")
info_col1, info_col2, _ = st.columns([1, 1, 4])
info_col1.metric("Rows", f"{len(df):,}")
info_col2.metric("Columns", len(df.columns))
st.dataframe(df.head(10), width="100%", hide_index=True)

st.divider()

# ── Compute stats & insights (cached per dataframe) ──────────────────────────
summary_stats = utils.compute_summary_stats(df)
insights = utils.compute_insights(df)

# ── Summary metrics ───────────────────────────────────────────────────────────
st.markdown("### At a Glance")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Avg Sleep Duration", f"{summary_stats['avg_sleep']} hrs")
m2.metric("Avg Stress Level", f"{summary_stats['avg_stress']} / 10")
m3.metric("Avg Daily Steps", f"{summary_stats['avg_steps']:,}")
m4.metric("Have a Sleep Disorder", f"{summary_stats['pct_disorder']}%")

st.divider()

# ── Charts ────────────────────────────────────────────────────────────────────
st.markdown("### Explore the Data")

top_left, top_right = st.columns(2)
with top_left:
    st.plotly_chart(utils.build_scatter_chart(df), width="100%")
with top_right:
    st.plotly_chart(utils.build_bar_chart(df), width="100%")

st.plotly_chart(utils.build_heatmap(df), width="100%")

st.divider()

# ── Insight cards ─────────────────────────────────────────────────────────────
st.markdown("### Key Insights")

card1, card2, card3 = st.columns(3)

with card1:
    with st.container(border=True):
        st.markdown("#### 😴 Stress & Sleep Quality")
        r = insights["pearson_r"]
        direction = "negative" if r < 0 else "positive"
        st.markdown(
            f"Higher stress is strongly associated with **lower** sleep quality. "
            f"The Pearson correlation between Stress Level and Quality of Sleep is "
            f"**r = {r}** ({direction} relationship), making stress reduction the "
            "highest-leverage target for better rest."
        )

with card2:
    with st.container(border=True):
        st.markdown("#### 🏃 Active People Sleep Better")
        top_sleep = insights["top_q_sleep"]
        bot_sleep = insights["bottom_q_sleep"]
        diff = round(top_sleep - bot_sleep, 1)
        sign = "+" if diff > 0 else ""
        st.markdown(
            f"People in the **top activity quartile** average **{top_sleep} hrs** of sleep "
            f"versus **{bot_sleep} hrs** for the least active — "
            f"a **{sign}{diff} hr** difference per night that compounds over weeks."
        )

with card3:
    with st.container(border=True):
        st.markdown("#### ⚠️ High-Risk Intervention Group")
        pct = insights["pct_intervention"]
        st.markdown(
            f"**{pct}%** of respondents sit in the bottom third for daily steps "
            "*and* the top third for stress — a compounding combination. "
            "This group is the clearest candidate for targeted lifestyle interventions."
        )

st.divider()

# ── AI Ask the Data ───────────────────────────────────────────────────────────
st.markdown("### 🤖 Ask the Data")
st.caption("Ask anything about the dataset — patterns, outliers, or what the numbers mean.")

question = st.text_input(
    "Your question",
    placeholder="e.g. What might explain the link between BMI and sleep duration?",
    label_visibility="collapsed",
)

if question:
    try:
        api_key = st.secrets["ANTHROPIC_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

    if not api_key:
        st.warning(
            "**API key not configured.** "
            "Add `ANTHROPIC_API_KEY = \"sk-...\"` to `.streamlit/secrets.toml` "
            "to enable AI insights."
        )
    else:
        dataset_summary = utils.build_dataset_summary(df, summary_stats, insights)

        system_prompt = (
            "You are a friendly, precise health data analyst assistant. "
            "You have been given a JSON summary of a sleep health and lifestyle dataset. "
            "Answer the user's question concisely, referencing specific numbers from the summary where relevant. "
            "Keep responses to 3–5 sentences. "
            "Never give medical diagnoses, prescriptions, or specific treatment recommendations."
        )
        user_message = (
            f"Dataset summary (JSON):\n{dataset_summary}\n\n"
            f"User question: {question}"
        )

        client = anthropic.Anthropic(api_key=api_key)

        try:
            def _stream():
                with client.messages.stream(
                    model="claude-sonnet-4-6",
                    max_tokens=512,
                    system=[
                        {
                            "type": "text",
                            "text": system_prompt,
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                    messages=[{"role": "user", "content": user_message}],
                ) as stream:
                    yield from stream.text_stream

            with st.chat_message("assistant"):
                st.write_stream(_stream())

        except anthropic.AuthenticationError:
            st.info("Invalid API key. Check the value in `.streamlit/secrets.toml`.")
        except Exception as exc:
            st.info(f"AI response unavailable: {exc}")

        st.caption("This is an AI-generated interpretation, not medical advice.")
