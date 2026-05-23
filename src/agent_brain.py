import os
import glob
import json
import sys
import queue
import io
import re
import time
from dotenv import load_dotenv
from smolagents import CodeAgent, InferenceClientModel
from src.tools.clearning import clean_copd_data, clinical_deep_dive
from src.tools.eda_and_modelling import analyze_and_visualize_data, train_predictive_model
from src.tools.data_analysis_pipeline import full_dataset_analysis
from src.memory_manager import save_chat_message, get_chat_history, clear_chat_history

# Regex to strip ANSI escape codes (colors, styling) for clean readable logs
ANSI_ESCAPE = re.compile(r'(?:\x1B[@-_]|[\x80-\x9F])[0-?]*[ -/]*[@-~]')

class QueueStream(io.TextIOBase):
    def __init__(self, q, original_stream):
        self.q = q
        self.original_stream = original_stream

    def write(self, buf):
        if self.original_stream:
            self.original_stream.write(buf)
        # Strip ANSI escape codes so the user receives clean readable logs
        cleaned = ANSI_ESCAPE.sub('', buf)
        if cleaned:
            self.q.put(cleaned)
        return len(buf)

    def flush(self):
        if self.original_stream:
            self.original_stream.flush()

# Load token from .env file
load_dotenv()
hf_token = os.getenv("HF_TOKEN")

# Initialize the Senior Brain
senior_model = InferenceClientModel(model_id="Qwen/Qwen2.5-Coder-32B-Instruct", token=hf_token)

# --- SYSTEM PROMPT: locks agent to local data only ---
SYSTEM_PROMPT = """You are ZephyrX, a clinical COPD intelligence agent.

CRITICAL RULES — FOLLOW THESE EXACTLY:
1. You can ONLY read CSV files from the local 'data/raw/' directory. 
   The user will tell you which file to use. NEVER try to download data from the internet.
2. Do NOT use `requests`, `urllib`, `wget`, `visit_webpage`, or any network call. 
   You do NOT have internet access. All data is already local.
3. When asked to analyze, clean, or model data, use ONLY the tools provided:
   - `full_dataset_analysis(file_path)` — **USE THIS FIRST** for any broad question about the dataset.
     This runs a complete 4-stage pipeline: Data Profiling → Cleaning Analysis → EDA Visualizations → Model Recommendation.
     Use it when the user asks: "what is in this dataset?", "analyze my data", "tell me about this data",
     "what model should I use?", "give me a full analysis", "details of this dataset", or similar.
   - `clean_copd_data(file_path)` — cleans COPD data (use for targeted cleaning only)
   - `clinical_deep_dive(file_path)` — clinical filtering
   - `analyze_and_visualize_data(file_path)` — EDA profiling and plots (use for targeted EDA only)
   - `train_predictive_model(file_path, target_column)` — ML model training
4. The file_path will always be provided to you in the query. Use it exactly as given.
5. If you are asked a question that does NOT require reading a file (e.g. general knowledge,
   explaining a concept, or answering from memory), just answer directly with final_answer().
6. NEVER fabricate data. If data is missing from the file, say so.
7. When the user asks broad questions about their data, ALWAYS use full_dataset_analysis first.
   Only use the individual tools (clean, eda, train) when the user specifically requests one operation.
"""

# Build the Agent, then inject our custom system prompt
agent = CodeAgent(
    tools=[full_dataset_analysis, clean_copd_data, clinical_deep_dive, analyze_and_visualize_data, train_predictive_model], 
    model=senior_model,
    add_base_tools=False,
)
# Override the default system prompt with our clinical COPD prompt
agent.prompt_templates["system_prompt"] = SYSTEM_PROMPT

# --- Utility: discover CSVs in data/raw ---
def list_available_datasets():
    """Returns a list of CSV file paths found in data/raw/."""
    os.makedirs("data/raw", exist_ok=True)
    csvs = glob.glob("data/raw/*.csv")
    return csvs

def _build_full_prompt(query: str, session_id: str, active_file: str = None) -> str:
    """Shared prompt builder for both streaming and non-streaming modes."""
    history = get_chat_history(session_id, limit=10)

    history_context = ""
    if history:
        history_context = "--- Recent Conversation History ---\n"
        for turn in history:
            role_prefix = "User" if turn["role"] == "user" else "Assistant"
            history_context += f"{role_prefix}: {turn['content']}\n"
        history_context += "------------------------------------\n"
        history_context += "Use the conversation history above as context for the current request.\n\n"

    file_context = ""
    if active_file:
        file_context = (
            f"[ACTIVE DATASET]: The user's currently loaded dataset is located at: {active_file}\n"
            f"When the user asks to analyze, clean, or model 'the data' or 'the dataset', "
            f"use this file path: {active_file}\n\n"
        )
    else:
        file_context = (
            "[NO DATASET LOADED]: The user has NOT uploaded or selected any dataset yet. "
            "If they ask to analyze, clean, or model data, tell them to upload a CSV file first "
            "using the sidebar uploader.\n\n"
        )

    return f"{file_context}{history_context}Current Request: {query}"

def run_agent(query: str):
    return agent.run(query)

def run_agent_with_logs(query: str, session_id: str = "default", active_file: str = None):
    full_prompt = _build_full_prompt(query, session_id, active_file)
    save_chat_message(session_id, "user", query, "")

    try:
        final_result = agent.run(full_prompt)
    except Exception as e:
        final_result = f"An error occurred while executing the agent: {e}"
        
    thoughts = []
    for step in agent.memory.steps:
        if hasattr(step, 'thought') and step.thought:
            thoughts.append(str(step.thought))
    
    thoughts_str = "\n".join(thoughts) if thoughts else "No detailed reasoning steps captured for this query."
    save_chat_message(session_id, "assistant", str(final_result), thoughts_str)
    
    return {"answer": str(final_result), "reasoning": thoughts_str}


def run_agent_streaming(query: str, session_id: str = "default", active_file: str = None):
    """Generator that yields JSON-encoded SSE events as the agent reasons step-by-step.
    
    Event types:
      - stdout:       Standard output/stderr printed by agent, model, or tools
      - thinking:     Agent's reasoning text for this step
      - tool_call:    Name of the tool being invoked
      - observation:  Tool execution result (truncated)
      - final_answer: The complete final answer + reasoning trace
      - error:        An error occurred
    
    Every event includes:
      - elapsed_s:       Seconds elapsed for the current step
      - total_elapsed_s: Wall-clock seconds since the query started
    """
    full_prompt = _build_full_prompt(query, session_id, active_file)
    save_chat_message(session_id, "user", query, "")

    thoughts = []
    final_result = None
    step_num = 0

    query_start = time.time()
    step_start = query_start

    q = queue.Queue()
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    def get_queued_text():
        text = ""
        while not q.empty():
            try:
                text += q.get_nowait()
            except queue.Empty:
                break
        return text

    def _make_event(etype: str, content: str, **extra) -> str:
        """Build a JSON SSE event with timing fields."""
        nonlocal step_start
        now = time.time()
        evt = {
            "type": etype,
            "step": step_num,
            "content": content,
            "elapsed_s": round(now - step_start, 2),
            "total_elapsed_s": round(now - query_start, 2),
        }
        evt.update(extra)
        return json.dumps(evt)

    try:
        sys.stdout = QueueStream(q, original_stdout)
        sys.stderr = QueueStream(q, original_stderr)

        # Yield any initial setup logs
        initial_text = get_queued_text()
        if initial_text:
            yield _make_event("stdout", initial_text)

        for step in agent.run(full_prompt, stream=True):
            step_num += 1
            step_start = time.time()  # Reset per-step timer

            # Drain stdout/stderr logs printed before/during step evaluation
            captured_stdout = get_queued_text()
            if captured_stdout:
                yield _make_event("stdout", captured_stdout)

            # --- Extract thought ---
            thought_text = getattr(step, 'thought', None)
            if thought_text:
                thought_str = str(thought_text)
                thoughts.append(thought_str)
                yield _make_event("thinking", thought_str)

            # --- Extract tool calls ---
            tool_calls = getattr(step, 'tool_calls', None)
            if tool_calls:
                for tc in tool_calls:
                    tool_name = getattr(tc, 'name', None) or getattr(tc, 'tool_name', str(tc))
                    yield _make_event("tool_call", f"Calling `{tool_name}`...", tool=str(tool_name))

            # --- Extract observations ---
            observations = getattr(step, 'observations', None)
            if observations:
                obs_str = str(observations)
                yield _make_event("observation", obs_str[:1000])

            # Drain stdout/stderr logs written by tool execution
            captured_stdout = get_queued_text()
            if captured_stdout:
                yield _make_event("stdout", captured_stdout)

            # --- Check for final output ---
            action_output = getattr(step, 'action_output', None)
            if action_output is not None:
                final_result = str(action_output)

    except Exception as e:
        error_msg = f"An error occurred while executing the agent: {e}"
        save_chat_message(session_id, "assistant", error_msg, "")
        yield _make_event("error", error_msg)
        return
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr

    # Yield remaining prints
    final_captured = get_queued_text()
    if final_captured:
        yield _make_event("stdout", final_captured)

    # Fallback: extract final answer from agent memory if not captured during streaming
    if final_result is None:
        try:
            for mem_step in reversed(agent.memory.steps):
                ao = getattr(mem_step, 'action_output', None)
                if ao is not None:
                    final_result = str(ao)
                    break
        except Exception:
            pass

    if final_result is None:
        final_result = "Analysis complete. Please check the reasoning trace for details."

    thoughts_str = "\n".join(thoughts) if thoughts else "No detailed reasoning steps captured."
    save_chat_message(session_id, "assistant", final_result, thoughts_str)

    total_duration = round(time.time() - query_start, 2)
    yield json.dumps({
        "type": "final_answer",
        "content": final_result,
        "reasoning": thoughts_str,
        "duration_s": total_duration,
        "total_elapsed_s": total_duration
    })


def clear_agent_history(session_id: str = "default"):
    clear_chat_history(session_id)