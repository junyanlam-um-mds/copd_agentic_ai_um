import streamlit as st
import requests
import json
import os
import glob
import time
import base64
import pandas as pd
import joblib

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="ZephyrX - COPD Intelligence Console",
    page_icon="👨‍🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)



# ============================================================================
# CUSTOM CSS — premium dark clinical theme with inline rendering support
# ============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

    /* Master background and base text colors for maximum readability */
    .stApp {
        background-color: #0b0f19 !important;
        color: #f1f5f9 !important;
        font-family: 'Inter', sans-serif;
    }
    
    /* Global text contrast overrides */
    p, span, label, li, table, td, th {
        color: #cbd5e1 !important;
    }
    
    /* Titles and headings styling */
    h1, h2, h3, h4, h5, h6 {
        font-family: 'Outfit', 'Inter', sans-serif !important;
        color: #ffffff !important;
    }

    .title-container {
        padding: 1rem 0;
        border-bottom: 2px solid #1e293b;
        margin-bottom: 1.5rem;
    }
    h1 {
        font-weight: 800 !important;
        color: #38bdf8 !important;
        background: linear-gradient(90deg, #38bdf8 0%, #a855f7 100%) !important;
        -webkit-background-clip: text !important;
        -webkit-text-fill-color: transparent !important;
    }

    /* Style the sidebar container */
    section[data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid #1e293b !important;
    }
    
    /* Ensure sidebar elements are readable */
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] li {
        color: #cbd5e1 !important;
    }

    .stButton>button {
        width: 100%;
        border-radius: 12px;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%) !important;
        color: #e2e8f0 !important;
        border: 1px solid #334155 !important;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 10px rgba(56, 189, 248, 0.2) !important;
        color: #38bdf8 !important;
    }
    .metric-card {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 16px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
    }
    /* Human intervention callout */
    .intervention-card {
        background: linear-gradient(135deg, #1e293b 0%, #172033 100%) !important;
        border: 2px dashed #f59e0b !important;
        border-radius: 16px;
        padding: 2.5rem;
        text-align: center;
        margin: 1rem 0;
    }
    .intervention-card h3 {
        color: #f59e0b !important;
    }
    /* Dataset selector highlight */
    .dataset-badge {
        background: linear-gradient(135deg, #065f46 0%, #047857 100%) !important;
        border: 1px solid #10b981 !important;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        color: #d1fae5 !important;
        font-weight: 600;
    }
    /* Pipeline stage indicators */
    .stage-indicator {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.4rem 0;
        font-family: 'Inter', sans-serif;
    }
    .stage-done {
        color: #10b981 !important;
        font-weight: 600;
    }
    .stage-active {
        color: #38bdf8 !important;
        font-weight: 600;
    }
    /* Inline analysis section headers */
    .analysis-section-header {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%) !important;
        border-left: 4px solid #38bdf8 !important;
        padding: 0.6rem 1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0 0.5rem 0;
        font-family: 'Outfit', sans-serif;
        font-weight: 600;
        color: #e2e8f0 !important;
    }
    /* Model cards */
    .model-rec-card {
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 12px;
        padding: 1rem;
        margin: 0.5rem 0;
        transition: all 0.2s ease;
    }
    .model-rec-card:hover {
        border-color: #38bdf8 !important;
        box-shadow: 0 0 8px rgba(56, 189, 248, 0.15) !important;
    }
    /* Blockquote / Reasoning styling */
    blockquote {
        background-color: #1e293b !important;
        border-left: 4px solid #38bdf8 !important;
        color: #cbd5e1 !important;
        padding: 0.8rem 1.2rem !important;
        border-radius: 6px !important;
        margin: 0.8rem 0 !important;
    }
    
    /* Code block background and readable text color */
    code {
        color: #38bdf8 !important;
        background-color: #1e293b !important;
        font-family: 'Courier New', Courier, monospace !important;
        padding: 0.15rem 0.4rem !important;
        border-radius: 4px !important;
    }
    
    pre {
        background-color: #0f172a !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        padding: 1rem !important;
    }
    
    pre code {
        color: #38bdf8 !important;
        background-color: transparent !important;
    }

    /* Markdown table styling for dark theme */
    table {
        border-collapse: collapse !important;
        width: 100% !important;
        margin: 0.8rem 0 !important;
        border-radius: 8px !important;
        overflow: hidden !important;
    }
    thead tr {
        background-color: #1e293b !important;
    }
    th {
        color: #38bdf8 !important;
        font-weight: 600 !important;
        padding: 0.6rem 1rem !important;
        border: 1px solid #334155 !important;
        text-align: left !important;
    }
    td {
        padding: 0.5rem 1rem !important;
        border: 1px solid #334155 !important;
    }
    tbody tr:nth-child(odd) {
        background-color: #0f172a !important;
    }
    tbody tr:nth-child(even) {
        background-color: #1e293b !important;
    }
    tbody tr:hover {
        background-color: #334155 !important;
    }

    /* Reasoning step timeline badges */
    .step-badge {
        display: inline-block;
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 0.2rem 0.6rem;
        font-size: 0.75rem;
        color: #94a3b8;
        margin-left: 0.4rem;
        font-family: 'Courier New', monospace;
    }
    .step-badge-time {
        color: #22c55e;
        font-weight: 600;
    }
    .step-badge-total {
        color: #a855f7;
        font-weight: 600;
    }

    /* Chat message container modifications */
    div[data-testid="stChatMessage"] {
        background-color: #1e293b !important;
        border: 1px solid #334155 !important;
        border-radius: 16px !important;
        padding: 1rem !important;
        margin-bottom: 0.8rem !important;
    }
    
    div[data-testid="stChatMessage"] p {
        color: #f1f5f9 !important;
    }

    /* Expander override */
    div[data-testid="stExpander"] {
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
        background-color: #0f172a !important;
    }
    
    div[data-testid="stExpander"] p, 
    div[data-testid="stExpander"] span {
        color: #cbd5e1 !important;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CONSTANTS & DIRECTORY SETUP
# ============================================================================
DATA_RAW_DIR = "data/raw"
os.makedirs("output", exist_ok=True)
os.makedirs(DATA_RAW_DIR, exist_ok=True)

SESSION_ID = "default"
API_BASE = "http://127.0.0.1:8000"

# ============================================================================
# HELPERS
# ============================================================================
def discover_datasets():
    """Scan data/raw/ for all CSV files and return sorted list."""
    csvs = sorted(glob.glob(os.path.join(DATA_RAW_DIR, "*.csv")))
    return csvs

def get_active_file():
    """Return the currently active dataset path, or None."""
    return st.session_state.get("active_dataset_path", None)


def render_rich_message(content: str):
    """Parse assistant messages for [IMAGE:path] markers and render them inline.
    Also renders standard markdown. This gives the 'streaming analysis' feel
    where plots appear embedded within the reasoning text.

    Key fix: the agent often returns literal '\\n' escape sequences instead of
    real newlines, which breaks markdown rendering.  We normalise those first.
    """
    if not content:
        return

    # ---- Fix escaped newlines so markdown renders properly ----
    # Replace literal two-char sequences '\n' with real newlines
    normalised = content.replace("\\n", "\n")
    # Also handle double-escaped variants (\\\\n → \n)
    normalised = normalised.replace("\\\\n", "\n")
    # Collapse excessive blank lines (3+ → 2) to keep output tidy
    import re as _re
    normalised = _re.sub(r"\n{4,}", "\n\n\n", normalised)

    lines = normalised.split("\n")
    buffer = []

    for line in lines:
        stripped = line.strip()
        # Detect [IMAGE:path] markers
        if stripped.startswith("[IMAGE:") and stripped.endswith("]"):
            # Flush any accumulated markdown first
            if buffer:
                st.markdown("\n".join(buffer), unsafe_allow_html=True)
                buffer = []

            # Extract image path and render inline
            img_path = stripped[7:-1]  # Remove [IMAGE: and ]
            if os.path.exists(img_path):
                st.image(img_path, use_container_width=True)
            else:
                st.caption(f"📷 Image not found: `{img_path}`")

        elif stripped.startswith("[DATAFRAME:") and stripped.endswith("]"):
            # Flush markdown buffer
            if buffer:
                st.markdown("\n".join(buffer), unsafe_allow_html=True)
                buffer = []

            # Parse inline dataframe JSON
            try:
                json_str = stripped[11:-1]
                df_inline = pd.read_json(json_str)
                st.dataframe(df_inline, use_container_width=True)
            except Exception:
                st.caption("📋 Could not render inline dataframe.")
        else:
            buffer.append(line)

    # Flush remaining markdown
    if buffer:
        st.markdown("\n".join(buffer), unsafe_allow_html=True)


# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================
if "messages" not in st.session_state:
    st.session_state.messages = []
    try:
        from src.memory_manager import get_chat_history
        st.session_state.messages = get_chat_history(SESSION_ID)
    except Exception:
        pass

if "active_dataset_path" not in st.session_state:
    st.session_state.active_dataset_path = None

# ============================================================================
# TITLE
# ============================================================================
st.markdown("""
<div class='title-container'>
    <h1>👨‍🔬 ZephyrX: COPD Agentic Intelligence Console</h1>
    <p style='color: #94a3b8; font-size: 1.1rem; margin-top: -0.5rem;'>
        Advanced clinical data profiling, automated machine learning models, and persistent ReAct reasoning traces — all in one unified assistant.
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# SIDEBAR — DATA CENTER (dataset selection + upload + human intervention)
# ============================================================================
trigger_action = None

with st.sidebar:
    st.markdown("### 📂 Data Center")

    # --- SECTION 1: Upload new CSV ---
    st.markdown("##### 📤 Upload New Dataset")
    uploaded_file = st.file_uploader(
        "Upload a CSV file — it will be saved to `data/raw/`",
        type=["csv"],
        key="csv_uploader"
    )
    if uploaded_file:
        save_path = os.path.join(DATA_RAW_DIR, uploaded_file.name)
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        st.session_state.active_dataset_path = save_path
        st.success(f"✅ Saved & activated: `{uploaded_file.name}`")

    st.divider()

    # --- SECTION 2: Select from existing datasets in data/raw ---
    st.markdown("##### 📁 Select Existing Dataset")
    available_csvs = discover_datasets()

    if available_csvs:
        # Build display labels (basename only)
        display_labels = [os.path.basename(p) for p in available_csvs]

        # Determine default index
        current_active = st.session_state.active_dataset_path
        default_idx = 0
        if current_active and current_active in available_csvs:
            default_idx = available_csvs.index(current_active)

        selected_label = st.selectbox(
            "Available datasets in `data/raw/`:",
            display_labels,
            index=default_idx,
            key="dataset_selector"
        )
        selected_path = available_csvs[display_labels.index(selected_label)]
        st.session_state.active_dataset_path = selected_path

        # Show active badge
        st.markdown(
            f"<div class='dataset-badge'>📌 Active: {selected_label}</div>",
            unsafe_allow_html=True
        )

        # Quick stats
        try:
            df_peek = pd.read_csv(selected_path, nrows=5)
            total_rows = sum(1 for _ in open(selected_path)) - 1  # minus header
            st.markdown(f"- **Rows:** `{total_rows}`")
            st.markdown(f"- **Columns:** `{len(df_peek.columns)}`")
        except Exception:
            pass

    else:
        # ============================================================
        # HUMAN INTERVENTION — no datasets found in data/raw/
        # ============================================================
        st.markdown("""
        <div class='intervention-card'>
            <h3>⚠️ Human Intervention Required</h3>
            <p style='color:#94a3b8;'>
                No CSV datasets were found in <code>data/raw/</code>.<br>
                The agent cannot operate without local data.
            </p>
            <p style='color:#e2e8f0; font-weight:600; margin-top:1rem;'>
                Please upload a CSV file using the uploader above, or manually place a CSV into:
            </p>
            <code style='color:#38bdf8; font-size:1rem;'>data/raw/your_dataset.csv</code>
        </div>
        """, unsafe_allow_html=True)
        st.session_state.active_dataset_path = None

    st.divider()

    # --- SECTION 3: Quick Commands (only if a dataset is active) ---
    st.markdown("### ⚡ Quick Commands")
    active = get_active_file()

    if active:
        st.caption(f"Commands operate on: `{os.path.basename(active)}`")

        if st.button("🔬 Full Dataset Analysis"):
            trigger_action = f"Use full_dataset_analysis on {active}"

        if st.button("🧹 Clean Active Dataset"):
            trigger_action = f"Use clean_copd_data on {active}"

        if st.button("📊 Run Profile & EDA"):
            trigger_action = f"Use analyze_and_visualize_data on {active}"

        if st.button("🤖 Train Predictive Model"):
            trigger_action = f"Use train_predictive_model on {active} with target_column COPD_Severity_GOLD"
    else:
        st.warning("⬆️ Upload or select a dataset first to unlock commands.")

    st.divider()

    # --- SECTION 4: Memory Management ---
    st.markdown("### 🗑️ Memory Management")
    if st.button("Reset Chat & Memory Database"):
        try:
            requests.post(f"{API_BASE}/clear_memory", params={"session_id": SESSION_ID})
            st.session_state.messages = []
            st.success("Memory Database wiped!")
            st.rerun()
        except Exception as e:
            st.error(f"Failed to clear memory: {e}")


# ============================================================================
# MAIN — UNIFIED AI ASSISTANT (with inline EDA, Viz, Data Explorer, Model Rec)
# ============================================================================
st.markdown("### 💬 Conversational Intelligence")
active = get_active_file()

# Show active dataset banner
if active:
    st.caption(f"🟢 Agent is locked to dataset: `{os.path.basename(active)}` (path: `{active}`)")
else:
    st.markdown("""
    <div class='intervention-card'>
        <h3>⚠️ No Dataset Active</h3>
        <p style='color:#94a3b8;'>
            Please upload or select a CSV dataset in the sidebar before chatting.<br>
            The agent only operates on local files in <code>data/raw/</code>.
        </p>
    </div>
    """, unsafe_allow_html=True)

# Render previous conversation turns with RICH inline rendering
for message in st.session_state.messages:
    role = message["role"]
    with st.chat_message(role):
        if role == "assistant":
            # Use rich renderer for assistant messages (handles [IMAGE:], tables, etc.)
            render_rich_message(message["content"])
        else:
            st.markdown(message["content"])

        # Show reasoning trace for assistant messages — formatted with timing
        if role == "assistant" and message.get("reasoning") and message["reasoning"].strip():
            duration_label = ""
            if message.get("duration_s"):
                duration_label = f" — ⏱ {message['duration_s']}s total"
            with st.expander(f"🧠 Show Agent Reasoning Trace{duration_label}", expanded=False):
                reasoning_text = message["reasoning"]
                # Format each reasoning step nicely
                steps = reasoning_text.split("\n")
                formatted_steps = []
                for s in steps:
                    s_stripped = s.strip()
                    if not s_stripped:
                        continue
                    formatted_steps.append(f"> {s_stripped}")
                if formatted_steps:
                    st.markdown("\n\n---\n\n".join(formatted_steps))
                else:
                    st.code(reasoning_text, language="text")

# --- Submit query helper (SSE streaming with live reasoning display) ---
def submit_agent_query(user_query: str):
    active_file = get_active_file()

    # Guard: if no dataset and query seems data-related, intervene
    if not active_file:
        data_keywords = [
            "clean", "eda", "analy", "model", "train", "predict", "profile",
            "dataset", "data", "csv", "visuali", "plot", "chart", "detail",
            "explore", "full analysis"
        ]
        needs_data = any(kw in user_query.lower() for kw in data_keywords)
        if needs_data:
            st.session_state.messages.append({
                "role": "user", "content": user_query, "reasoning": ""
            })
            intervention_msg = (
                "⚠️ **Human Intervention Required**: You asked about data analysis, "
                "but no dataset is currently loaded.\n\n"
                "**Please do one of the following:**\n"
                "1. 📤 Upload a CSV file using the sidebar uploader\n"
                "2. 📁 Select an existing dataset from `data/raw/` in the sidebar\n"
                "3. 📂 Manually place a CSV file into the `data/raw/` directory\n\n"
                "Once a dataset is active, I can proceed with your request."
            )
            st.session_state.messages.append({
                "role": "assistant", "content": intervention_msg, "reasoning": ""
            })
            st.rerun()
            return

    with st.chat_message("user"):
        st.markdown(user_query)

    # --- SSE Streaming: show live agent reasoning with timing ---
    with st.chat_message("assistant"):
        with st.status("🧠 Agent Brain is reasoning...", expanded=True) as status:
            reasoning_display = st.empty()
            console_display = st.empty()
            steps_md = ""
            stdout_log = ""
            full_answer = ""
            full_reasoning = ""
            total_duration = 0
            current_step = 0
            client_start = time.time()

            try:
                params = {"query": user_query, "session_id": SESSION_ID}
                if active_file:
                    params["active_file"] = active_file

                response = requests.post(
                    f"{API_BASE}/process_stream",
                    params=params,
                    stream=True,
                    timeout=300
                )

                for raw_line in response.iter_lines():
                    if not raw_line:
                        continue
                    line_str = raw_line.decode("utf-8")
                    if not line_str.startswith("data: "):
                        continue

                    try:
                        event = json.loads(line_str[6:])
                    except json.JSONDecodeError:
                        continue

                    etype = event.get("type", "")
                    estep = event.get("step", current_step)
                    elapsed = event.get("elapsed_s", 0)
                    total_el = event.get("total_elapsed_s", round(time.time() - client_start, 2))

                    # Helper: build a timing badge string
                    def _time_badge(el, tot):
                        return f' <span class="step-badge">⏱ <span class="step-badge-time">{el}s</span> · total <span class="step-badge-total">{tot}s</span></span>'

                    if etype == "stdout":
                        log_content = event["content"]
                        stdout_log += log_content
                        
                        console_html = f"""
                        <div class="clinical-console-header" style="
                            background-color: #1e293b;
                            color: #f8fafc;
                            padding: 0.4rem 0.8rem;
                            font-family: 'Outfit', sans-serif;
                            font-size: 0.85rem;
                            font-weight: 600;
                            border-top-left-radius: 8px;
                            border-top-right-radius: 8px;
                            border: 1px solid #334155;
                            border-bottom: none;
                            display: flex;
                            align-items: center;
                            gap: 0.5rem;
                        ">
                            <span style="display: inline-block; width: 8px; height: 8px; background-color: #ef4444; border-radius: 50%;"></span>
                            <span style="display: inline-block; width: 8px; height: 8px; background-color: #eab308; border-radius: 50%;"></span>
                            <span style="display: inline-block; width: 8px; height: 8px; background-color: #22c55e; border-radius: 50%;"></span>
                            <span style="margin-left: 0.5rem; color: #94a3b8; font-family: monospace;">zephyrx@clinical-agent:~$ backend-logs --stream (⏱ {total_el}s)</span>
                        </div>
                        <div class="clinical-console-body" style="
                            background-color: #070a13;
                            color: #38bdf8;
                            font-family: 'Courier New', Courier, monospace;
                            font-size: 0.9rem;
                            padding: 1rem;
                            border-bottom-left-radius: 8px;
                            border-bottom-right-radius: 8px;
                            border: 1px solid #334155;
                            max-height: 250px;
                            overflow-y: auto;
                            white-space: pre-wrap;
                            margin-bottom: 15px;
                            box-shadow: inset 0 0 15px rgba(0,0,0,0.8);
                        ">{stdout_log}</div>
                        """
                        console_display.markdown(console_html, unsafe_allow_html=True)

                    elif etype == "thinking":
                        current_step = estep
                        thought = event["content"]
                        # Truncate very long thoughts for the live display
                        display = thought[:400] + "..." if len(thought) > 400 else thought
                        badge = _time_badge(elapsed, total_el)
                        steps_md += f"\n**Step {estep} — 🤔 Reasoning**{badge}\n\n> {display}\n"
                        reasoning_display.markdown(steps_md, unsafe_allow_html=True)
                        status.update(label=f"🧠 Step {estep}: Thinking... (⏱ {total_el}s)")

                    elif etype == "tool_call":
                        tool_name = event.get("tool", "tool")
                        badge = _time_badge(elapsed, total_el)
                        steps_md += f"\n**🔧 Calling:** `{tool_name}`{badge}\n"
                        reasoning_display.markdown(steps_md, unsafe_allow_html=True)
                        status.update(label=f"🔧 Step {estep}: Running {tool_name}... (⏱ {total_el}s)")

                    elif etype == "observation":
                        obs = event["content"]
                        display_obs = obs[:300] + "..." if len(obs) > 300 else obs
                        badge = _time_badge(elapsed, total_el)
                        steps_md += f"\n**📊 Result received** ✅{badge}\n```\n{display_obs}\n```\n"
                        reasoning_display.markdown(steps_md, unsafe_allow_html=True)
                        status.update(label=f"📊 Step {estep}: Processing results... (⏱ {total_el}s)")

                    elif etype == "final_answer":
                        full_answer = event["content"]
                        full_reasoning = event.get("reasoning", "")
                        total_duration = event.get("duration_s", round(time.time() - client_start, 2))
                        status.update(
                            label=f"✅ Analysis complete! (⏱ {total_duration}s total)",
                            state="complete",
                            expanded=False
                        )

                    elif etype == "error":
                        err_dur = round(time.time() - client_start, 2)
                        status.update(label=f"❌ Error occurred (after {err_dur}s)", state="error")
                        st.error(event["content"])
                        return

            except requests.exceptions.ConnectionError:
                # Fallback to non-streaming endpoint
                status.update(label="🔄 Falling back to standard mode...")
                try:
                    res = requests.post(f"{API_BASE}/process", params=params)
                    if res.status_code == 200:
                        data = res.json()
                        full_answer = data.get("answer", "No answer returned.")
                        full_reasoning = data.get("reasoning", "")
                        total_duration = round(time.time() - client_start, 2)
                        status.update(
                            label=f"✅ Analysis complete! (⏱ {total_duration}s total)",
                            state="complete",
                            expanded=False
                        )
                    else:
                        st.error(f"Error from agent server: Code {res.status_code}")
                        return
                except Exception as e2:
                    status.update(label="❌ Connection failed", state="error")
                    st.error(
                        f"Failed to contact the Agent server: {e2}. "
                        "Please ensure the FastAPI backend is running with "
                        "`uvicorn main:app --reload`."
                    )
                    return
            except Exception as e:
                status.update(label="❌ Error", state="error")
                st.error(f"Unexpected error: {e}")
                return

    # Store in session and rerun to render the full answer with inline images
    if full_answer:
        st.session_state.messages.append({"role": "user", "content": user_query, "reasoning": ""})
        st.session_state.messages.append({
            "role": "assistant",
            "content": full_answer,
            "reasoning": full_reasoning,
            "duration_s": total_duration
        })
        st.rerun()

# Handle Quick Actions from sidebar
if trigger_action:
    submit_agent_query(trigger_action)

# Chat Input Box
user_input = st.chat_input("Ask ZephyrX about your dataset — try: 'What are the details of this dataset?'")
if user_input:
    submit_agent_query(user_input)


# ============================================================================
# COLLAPSIBLE SECONDARY PANELS — Quick Access (below chat)
# ============================================================================
st.markdown("---")
st.markdown("### 📂 Quick Reference Panels")
st.caption("These panels show the latest outputs. All analysis is also rendered inline in the chat above.")

col_left, col_right = st.columns(2)

# --- Quick Panel: Latest Visualizations ---
with col_left:
    with st.expander("📊 Latest EDA Visualizations", expanded=False):
        heatmap_path = "output/correlation_heatmap.png"
        dist_path = "output/severity_distribution.png"
        scatter_path = "output/fev1_fvc_scatter.png"

        has_plots = any(os.path.exists(p) for p in [heatmap_path, dist_path, scatter_path])

        if has_plots:
            if os.path.exists(heatmap_path):
                st.markdown("#### 🌡️ Correlation Heatmap")
                st.image(heatmap_path, width="stretch")
                with open(heatmap_path, "rb") as f:
                    st.download_button("Download Heatmap", f, "correlation_heatmap.png", "image/png", key="dl_heatmap")

            if os.path.exists(dist_path):
                st.markdown("#### 📊 Severity Distribution")
                st.image(dist_path, width="stretch")
                with open(dist_path, "rb") as f:
                    st.download_button("Download Distribution", f, "severity_distribution.png", "image/png", key="dl_dist")

            if os.path.exists(scatter_path):
                st.markdown("#### 🫁 FEV1 vs FVC Scatter")
                st.image(scatter_path, width="stretch")
                with open(scatter_path, "rb") as f:
                    st.download_button("Download Scatter", f, "fev1_fvc_scatter.png", "image/png", key="dl_scatter")
        else:
            st.info("No visualizations generated yet. Ask the assistant to analyze your data.")

# --- Quick Panel: Model Dashboard ---
with col_right:
    with st.expander("🤖 Trained Model Dashboard", expanded=False):
        model_path = "output/trained_model.joblib"
        importance_path = "output/feature_importances.png"

        if os.path.exists(model_path) and os.path.exists(importance_path):
            try:
                model_data = joblib.load(model_path)

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(
                        f"<div class='metric-card'><b>Target:</b><br>"
                        f"<span style='font-size:1.2rem; color:#38bdf8;'>{model_data['target_column']}</span></div>",
                        unsafe_allow_html=True
                    )
                with c2:
                    task_lbl = "Classification" if model_data['is_classification'] else "Regression"
                    st.markdown(
                        f"<div class='metric-card'><b>Type:</b><br>"
                        f"<span style='font-size:1.2rem; color:#a855f7;'>{task_lbl}</span></div>",
                        unsafe_allow_html=True
                    )

                st.markdown("#### Feature Importance")
                st.image(importance_path, width="stretch")

                with open(model_path, "rb") as f:
                    st.download_button("Download Model (.joblib)", f, "trained_model.joblib",
                                       "application/octet-stream", key="dl_model")
            except Exception as e:
                st.error(f"Error loading model: {e}")
        else:
            st.info("No model trained yet. Ask the assistant to train a model.")

# --- Quick Panel: Data Explorer ---
with st.expander("📋 Interactive Data Explorer", expanded=False):
    active = get_active_file()
    if active and os.path.exists(active):
        try:
            df = pd.read_csv(active)

            st.markdown(f"#### 📊 Record Preview — `{os.path.basename(active)}` (First 100 Rows)")
            st.dataframe(df.head(100), width="stretch")

            st.markdown("#### 📋 Feature Columns Metadata & Data Types")
            dtypes_df = pd.DataFrame({
                "Data Type": df.dtypes.astype(str),
                "Non-Null Count": df.notnull().sum(),
                "Null Count": df.isnull().sum(),
                "Unique Values": df.nunique()
            })
            st.dataframe(dtypes_df, width="stretch")

            st.markdown("#### 📈 Statistical Description")
            st.dataframe(df.describe(include='all').transpose(), width="stretch")
        except Exception as e:
            st.error(f"Error loading dataset: {e}")
    else:
        st.info("Upload or select a dataset from the sidebar to explore data here.")