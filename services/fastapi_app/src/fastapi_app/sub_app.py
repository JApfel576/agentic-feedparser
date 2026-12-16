import uuid
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from feed_agents.feed_agents import build_top_graph
from langgraph.types import Command
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage
from overrides import final
from pydantic import BaseModel
import json
import traceback

graph = build_top_graph(
    model_str="openai:gpt-5.4-mini",
    config={},
    checkpointer=InMemorySaver(),
)


TOPIC = "latest reliable news source affecting stock market"

PROMPT = f"Check the health of the API then provide full URLs prefixed as Google News search queries for relevant sites for {TOPIC}. Next, provide those urls from previous step to the API via provide site tool. Next, process that data with the process_data team. Finally, query the vector store for the relevant information."


class ResumeBody(BaseModel):
    answer: str

YES_NO = {"searcher", "site_requester"}

def pending_interrupt(state):
    """The single interrupt the thread is waiting on, or None."""
    intrs = list(getattr(state, "interrupts", ()) or ())
    if not intrs:
        for t in state.tasks:
            intrs.extend(t.interrupts)
    unique = {i.id: i for i in intrs}
    if len(unique) > 1:
        raise RuntimeError(f"Design violation: {len(unique)} parallel interrupts")
    return next(iter(unique.values()), None)


def validate(value: dict, answer: str) -> str | None:
    kind = value.get("approval_type")
    if kind in YES_NO and answer.strip().lower() not in {"yes", "no"}:
        return f"{kind}: answer must be 'yes' or 'no'"
    if kind == "query_input" and not answer.strip():
        return "query_input: answer must be non-empty text"
    return None


def cfg(thread_id: str):
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 40}

def sse(graph_input, thread_id: str):
    pending = None # first interrupt wins; later ones are subgraph/top-level repeats
    try:
        for ns, update in graph.stream(
            graph_input, cfg(thread_id), stream_mode="updates", subgraphs=True
        ):
            if "__interrupt__" in update:
                if pending is None:
                    intr = update["__interrupt__"][0]
                    pending = {"thread_id": thread_id, "id": intr.id, "value": intr.value}
                continue  # don't forward the stringified duplicate
            yield f"data: {json.dumps({'ns': list(ns), 'update': update}, default=str)}\n\n"
        if pending:
            yield f"event: interrupt\ndata: {json.dumps(pending, default=str)}\n\n"
        else:
            final = graph.get_state(cfg(thread_id)).values
            yield f"event: result\ndata: {json.dumps(final.get('messages', [])[-1:], default=str)}\n\n"
            yield "event: done\ndata: {}\n\n"
    except Exception as exc:
        traceback.print_exc()
        yield f"event: error\ndata: {json.dumps({'error': str(exc)})}\n\n"

sub_app = FastAPI(title="Sub App", version="1.0.0")

@sub_app.get("/health_sub")
async def sub_health():
    return {"ok": True}

@sub_app.post("/feedagents/start")
def start():
    thread_id = str(uuid.uuid4())
    payload = {"messages": [HumanMessage(content=PROMPT)]}
    return StreamingResponse(sse(payload, thread_id), media_type="text/event-stream")

@sub_app.post("/feedagents/{thread_id}/resume")
def resume(thread_id: str, body: ResumeBody):
    state = graph.get_state(cfg(thread_id))

    if not state.next:
        raise HTTPException(404, "Unknown thread or not paused")

    intr = pending_interrupt(state)
    if not intr:
        raise HTTPException(409, "No pending interrupt to resume")

    err = validate(intr.value, body.answer)
    if err:
        raise HTTPException(422, err)

    return StreamingResponse(
        sse(Command(resume=body.answer), thread_id), media_type="text/event-stream"
        )