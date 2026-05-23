from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from src.agent_brain import run_agent, run_agent_with_logs, run_agent_streaming, clear_agent_history, list_available_datasets

app = FastAPI()

@app.post("/process")
async def process_data(query: str, session_id: str = "default", active_file: str = None):
    """Process a user query through the agent (non-streaming, returns full result)."""
    result_data = run_agent_with_logs(query, session_id=session_id, active_file=active_file)
    return result_data

@app.post("/process_stream")
def process_stream(query: str, session_id: str = "default", active_file: str = None):
    """Stream agent reasoning steps as Server-Sent Events (SSE).
    Each event is a JSON object with a 'type' field:
      - thinking, tool_call, observation, final_answer, error
    """
    def event_generator():
        for event_json in run_agent_streaming(query, session_id, active_file):
            yield f"data: {event_json}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )

@app.get("/datasets")
async def get_datasets():
    """Returns the list of CSV files available in data/raw/."""
    csvs = list_available_datasets()
    return {"datasets": csvs}

@app.post("/clear_memory")
async def clear_memory(session_id: str = "default"):
    """Clears persistent chat memory for the specified session_id."""
    clear_agent_history(session_id)
    return {"status": "success", "message": f"Memory cleared for session '{session_id}'."}
