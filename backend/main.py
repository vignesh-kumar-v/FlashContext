import asyncio
import json
import logging
import time
from uuid import uuid4

import redis.asyncio as redis_lib
from celery.result import AsyncResult
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

from backend.celery_app import celery_app
from backend.config import (
    CORS_ORIGINS,
    EMBED_MODEL,
    EMBEDDING_PROVIDER,
    LLM_MODEL,
    LLM_TIMEOUT,
    MAX_CHUNKS_PER_PAPER,
    RERANK_ENABLED,
    RERANK_MODEL,
    RERANK_TOP_N,
    REDIS_BROKER_URL,
    RETRIEVE_TOP_K,
    validate_session_id,
)
from backend.retrieval import delete_session_collection, list_session_collections
from backend.tasks import run_rag_query, run_scraping_job

log = logging.getLogger(__name__)

app = FastAPI(title="FlashContext", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=4000)
    session_id: str = "default"

    @field_validator("query")
    @classmethod
    def validate_query(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("query must not be empty or whitespace-only")
        return stripped

    @field_validator("session_id")
    @classmethod
    def check_session_id(cls, v: str) -> str:
        return validate_session_id(v)


class TaskResponse(BaseModel):
    task_id: str
    status: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: dict | None = None
    progress: dict | None = None


class DeleteSessionsRequest(BaseModel):
    session_ids: list[str] = Field(..., min_length=1, max_length=100)

    @field_validator("session_ids")
    @classmethod
    def check_session_ids(cls, v: list[str]) -> list[str]:
        return [validate_session_id(sid) for sid in v]


class DeleteSessionsResponse(BaseModel):
    deleted: list[str]
    missing: list[str]
    failed: list[str] = Field(default_factory=list)


class SessionInfo(BaseModel):
    session_id: str
    points_count: int | None = None
    title: str | None = None


# ── HTTP ─────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def config():
    """Effective retrieval configuration — surfaced in the UI."""
    return {
        "llm_model": LLM_MODEL,
        "embed_model": EMBED_MODEL,
        "embedding_provider": EMBEDDING_PROVIDER,
        "rerank_enabled": RERANK_ENABLED,
        "rerank_model": RERANK_MODEL if RERANK_ENABLED else None,
        "retrieve_top_k": RETRIEVE_TOP_K,
        "rerank_top_n": RERANK_TOP_N,
        "max_chunks_per_paper": MAX_CHUNKS_PER_PAPER,
    }


def _status_response(task_id: str) -> TaskStatusResponse:
    result = AsyncResult(task_id, app=celery_app)
    response = TaskStatusResponse(task_id=task_id, status=result.state)
    if result.state == "PROGRESS":
        response.progress = result.info
    elif result.state == "SUCCESS":
        response.result = result.result
    elif result.state == "FAILURE":
        response.result = {"error": str(result.info)}
    return response


@app.post("/scrape", response_model=TaskResponse)
def start_scrape(req: QueryRequest):
    task = run_scraping_job.delay(req.query, session_id=req.session_id)
    return TaskResponse(task_id=task.id, status="PENDING")


@app.get("/scrape/{task_id}", response_model=TaskStatusResponse)
def get_scrape_status(task_id: str):
    return _status_response(task_id)


@app.post("/query", response_model=TaskResponse)
def start_query(req: QueryRequest):
    task = run_rag_query.delay(req.query, session_id=req.session_id)
    return TaskResponse(task_id=task.id, status="PENDING")


@app.get("/query/{task_id}", response_model=TaskStatusResponse)
def get_query_status(task_id: str):
    return _status_response(task_id)


@app.get("/sessions", response_model=list[SessionInfo])
def list_sessions():
    try:
        items = list_session_collections()
    except Exception as e:  # noqa: BLE001
        log.exception("Failed to list sessions")
        raise HTTPException(
            status_code=503, detail=f"Storage error listing sessions: {e}"
        ) from e
    return [SessionInfo(**item) for item in items]


@app.delete("/sessions/{session_id}", response_model=DeleteSessionsResponse)
def delete_session(session_id: str):
    try:
        session_id = validate_session_id(session_id)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e

    try:
        removed = delete_session_collection(session_id)
    except Exception as e:  # noqa: BLE001
        log.exception("Failed to delete session %r", session_id)
        raise HTTPException(
            status_code=503, detail=f"Storage error deleting session: {e}"
        ) from e

    return DeleteSessionsResponse(
        deleted=[session_id] if removed else [],
        missing=[] if removed else [session_id],
    )


@app.post("/sessions/delete", response_model=DeleteSessionsResponse)
def delete_sessions_bulk(req: DeleteSessionsRequest):
    deleted: list[str] = []
    missing: list[str] = []
    failed: list[str] = []
    for session_id in dict.fromkeys(req.session_ids):
        try:
            if delete_session_collection(session_id):
                deleted.append(session_id)
            else:
                missing.append(session_id)
        except Exception:  # noqa: BLE001
            log.exception("Failed to delete session %r in bulk delete", session_id)
            failed.append(session_id)
    return DeleteSessionsResponse(deleted=deleted, missing=missing, failed=failed)


# ── WebSocket ────────────────────────────────────────────────────────

async def _poll_task(task_id: str, websocket: WebSocket):
    """Relay Celery task state for the (non-streaming) scrape path."""
    last_state = None
    last_info = None

    while True:
        result = await asyncio.to_thread(AsyncResult, task_id, app=celery_app)
        state = result.state

        if state != last_state or (state == "PROGRESS" and result.info != last_info):
            last_state = state
            last_info = result.info

            msg = {"task_id": task_id, "status": state}
            if state == "PROGRESS" and result.info:
                msg["progress"] = result.info
            elif state == "SUCCESS":
                msg["result"] = result.result
                await websocket.send_json(msg)
                return
            elif state == "FAILURE":
                msg["result"] = {"error": str(result.info)}
                await websocket.send_json(msg)
                return
            await websocket.send_json(msg)

        await asyncio.sleep(1)


async def _send_json(websocket: WebSocket, send_lock: asyncio.Lock, payload: dict):
    async with send_lock:
        await websocket.send_json(payload)


async def _watch_for_failure(
    task_id: str,
    websocket: WebSocket,
    stop: asyncio.Event,
    send_lock: asyncio.Lock,
):
    """Catch worker crashes that never publish a terminal message to Redis."""
    while not stop.is_set():
        result = await asyncio.to_thread(AsyncResult, task_id, app=celery_app)
        if result.state == "FAILURE":
            stop.set()
            await _send_json(
                websocket,
                send_lock,
                {"status": "FAILURE", "result": {"error": str(result.info)}},
            )
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=1.0)
        except asyncio.TimeoutError:
            continue


async def _stream_query(task_id: str, pubsub, websocket: WebSocket):
    """Forward tokens from Redis pub/sub to the browser as they arrive.

    The caller subscribes *before* dispatching the Celery task, so tokens
    published by a fast worker cannot be missed.
    """
    stop = asyncio.Event()
    send_lock = asyncio.Lock()
    watcher = asyncio.create_task(
        _watch_for_failure(task_id, websocket, stop, send_lock)
    )
    idle_timeout = LLM_TIMEOUT + 30
    last_activity = time.monotonic()

    try:
        while not stop.is_set():
            message = await pubsub.get_message(
                ignore_subscribe_messages=True, timeout=1.0
            )
            if message is None:
                if time.monotonic() - last_activity >= idle_timeout:
                    stop.set()
                    await _send_json(
                        websocket,
                        send_lock,
                        {
                            "status": "FAILURE",
                            "result": {"error": "Stream timed out waiting for worker"},
                        },
                    )
                    break
                continue

            if message.get("type") != "message":
                continue

            last_activity = time.monotonic()

            try:
                data = json.loads(message["data"])
            except (json.JSONDecodeError, TypeError):
                continue

            if "token" in data:
                await _send_json(websocket, send_lock, {"token": data["token"]})
            elif "progress" in data:
                await _send_json(
                    websocket,
                    send_lock,
                    {"status": "PROGRESS", "progress": data["progress"]},
                )
            elif data.get("done"):
                stop.set()
                if data.get("error"):
                    await _send_json(
                        websocket,
                        send_lock,
                        {"status": "FAILURE", "result": {"error": data["error"]}},
                    )
                else:
                    await _send_json(
                        websocket,
                        send_lock,
                        {
                            "status": "SUCCESS",
                            "result": {
                                "status": "completed",
                                "answer": data.get("answer"),
                                "sources": data.get("sources", []),
                            },
                        },
                    )
                break
    finally:
        stop.set()
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            pass


async def _aclose(obj):
    closer = getattr(obj, "aclose", None) or getattr(obj, "close", None)
    if closer is None:
        return
    try:
        result = closer()
        if asyncio.iscoroutine(result):
            await result
    except Exception:  # noqa: BLE001
        pass


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    try:
        data = await websocket.receive_json()
    except (WebSocketDisconnect, json.JSONDecodeError):
        return

    if not isinstance(data, dict):
        await websocket.send_json(
            {"status": "ERROR", "result": {"error": "Invalid message payload"}}
        )
        await websocket.close()
        return

    msg_type = data.get("type")
    raw_query = data.get("query")
    query = raw_query.strip() if isinstance(raw_query, str) else ""

    try:
        session_id = validate_session_id(data.get("session_id", "default"))
    except ValueError as e:
        await websocket.send_json({"status": "ERROR", "result": {"error": str(e)}})
        await websocket.close()
        return

    if not query:
        await websocket.send_json(
            {"status": "ERROR", "result": {"error": "No query provided"}}
        )
        await websocket.close()
        return

    if len(query) > 4000:
        await websocket.send_json(
            {"status": "ERROR", "result": {"error": "Query exceeds maximum length"}}
        )
        await websocket.close()
        return

    try:
        if msg_type == "scrape":
            task = run_scraping_job.delay(query, session_id=session_id)
            await websocket.send_json({"task_id": task.id, "status": "PENDING"})
            await _poll_task(task.id, websocket)

        elif msg_type == "query":
            task_id = str(uuid4())
            client = redis_lib.from_url(REDIS_BROKER_URL)
            pubsub = client.pubsub()
            # Subscribe first, dispatch second: otherwise a fast worker can
            # publish its first tokens before this listener exists.
            await pubsub.subscribe(f"stream:{task_id}")
            try:
                task = run_rag_query.apply_async(
                    args=(query,),
                    kwargs={"session_id": session_id},
                    task_id=task_id,
                )
                await websocket.send_json({"task_id": task.id, "status": "PENDING"})
                await _stream_query(task.id, pubsub, websocket)
            finally:
                try:
                    await pubsub.unsubscribe()
                except Exception:  # noqa: BLE001
                    pass
                await _aclose(pubsub)
                await _aclose(client)

        else:
            await websocket.send_json(
                {"status": "ERROR", "result": {"error": f"Unknown type: {msg_type}"}}
            )
    except WebSocketDisconnect:
        log.info("Client disconnected during %s", msg_type)
        return
    except Exception as e:  # noqa: BLE001
        log.exception("WebSocket handler failed")
        try:
            await websocket.send_json({"status": "FAILURE", "result": {"error": str(e)}})
        except Exception:  # noqa: BLE001
            pass

    try:
        await websocket.close()
    except Exception:  # noqa: BLE001
        pass
