import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from feed_agents.feed_agents import build_top_graph
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage
from pydantic import BaseModel
import json
import traceback

CONFIG = {"configurable": {"thread_id": "build"}, "recursion_limit": 40}

graph = build_top_graph(
    model_str="openai:gpt-5.4-mini",
    config=CONFIG,
    checkpointer=InMemorySaver(),
)

PROMPT = "latest reliable news source affecting stock market"

class ResumeBody(BaseModel):
    answer: str

def cfg(thread_id: str):
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}

def sse(graph_input, thread_id: str):
    try:
        for ns, update in graph.stream(
            graph_input, cfg(thread_id), stream_mode="updates", subgraphs=True
        ):
            if "__interrupt__" in update:
                intr = update["__interrupt__"][0]
                body = {"thread_id": thread_id, "id": intr.id, "value": intr.value}
                yield f"event: interrupt\ndata: {json.dumps(body, default=str)}\n\n"
            yield f"data: {json.dumps({'ns': list(ns), 'update': update}, default=str)}\n\n"
        yield "event:done\ndata: {}\n\n"
    except Exception as exc:
        traceback.print_exc()
        yield f"event:error\ndata: {json.dumps({'error': str(exc)})}\n\n"

sub_app = FastAPI(title="Sub App", version="1.0.0")

@sub_app.get("/health_sub")
async def sub_health():
    return {"ok": True}

@sub_app.post("/feedagents/start")
def start():
    thread_id = str(uuid.uuid4())
    payload = {"messages": [HumanMessage(content=PROMPT)]}
    return StreamingResponse(sse(payload, thread_id), media_type="text/event-stream")

@sub_app.post("feedagents/{thread_id}/resume")
def resume(thread_id: str, body: ResumeBody):
    if not graph.get_state(CONFIG).next:
        raise HTTPException(404, "Unknown thread or not paused")
    return StreamingResponse(
        sse(Command(resume=body.answer), thread_id), media_type="text/event-stream"
        )