"""
server/api.py - OpenAI compatible API server

run:
  pip install fastapi uvicorn
  python -m minivllm.server.api --model ./qwen2.5-0.5b --port 8000
  (listens on 127.0.0.1 only - pass --host 0.0.0.0 to accept other machines)

test:
  curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"hi!"}]}'
"""
import argparse
import json
import os
import time
import uuid

from minivllm import EngineConfig, LLMEngine, SamplingParams
from minivllm.server.engine_loop import EngineLoop
from minivllm.engine.detokenizer import IncrementalDecoder

try:
    from fastapi import FastAPI, Request
    from pydantic import BaseModel
    from fastapi import HTTPException
    from fastapi.responses import StreamingResponse
    import uvicorn
except ImportError as e:
    raise SystemExit("try after pip install fastapi uvicorn") from e

app = FastAPI(title="minivllm")
engine: LLMEngine = None
engine_loop: EngineLoop = None
model_name: str = None
started_at = int(time.time())

# "error": the request was rejected, "failed": the engine broke while running it
ERROR_STATUS = {"error": 400, "failed": 500}


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 512
    stream: bool = False

async def _complete(outbox, ids, request):
    toks = []
    while True:
        kind, value = await outbox.get()
        if kind == "token":
            toks.append(value)
            if await request.is_disconnected():
                engine_loop.abort(outbox)
                return None
        elif kind in ERROR_STATUS:
            raise HTTPException(status_code=ERROR_STATUS[kind], detail=value)
        else:
            # finish
            break

    text = engine.tokenizer.decode(toks)

    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": value,
        }],
        "usage": {
            "prompt_tokens": len(ids),
            "completion_tokens": len(toks),
            "total_tokens": len(ids) + len(toks),
        },
    }

async def _stream(outbox, first):
    decoder = IncrementalDecoder(engine.tokenizer)
    chat_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    def chunk(delta, finish_reason=None):
        data = {
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }
        return f"data: {json.dumps(data)}\n\n"

    finished = False
    try:
        yield chunk({"role": "assistant"})
        kind, value = first
        while kind == "token":
            piece = decoder.add(value)
            if piece:
                yield chunk({"content": piece})
            kind, value = await outbox.get()
        finished = True
        tail = decoder.finalize()
        if tail:
            yield chunk({"content": tail})
        if kind == "failed":
            # the 200 is long gone, so report it inside the stream
            yield f"data: {json.dumps({'error': {'message': value, 'type': 'server_error'}})}\n\n"
        else:
            yield chunk({}, finish_reason=value)
        yield "data: [DONE]\n\n"
    finally:
        if not finished:
            engine_loop.abort(outbox)

@app.get("/health")
async def health():
    if engine_loop is None or not engine_loop.thread.is_alive():
        raise HTTPException(status_code=503, detail="engine loop is not running")
    return {"status": "ok"}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [{
            "id": model_name,
            "object": "model",
            "created": started_at,
            "owned_by": "minivllm",
        }],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatRequest, request: Request):
    prompt = engine.tokenizer.apply_chat_template(
        [m.model_dump() for m in req.messages],
        add_generation_prompt=True, tokenize=False)
    ids = engine.tokenizer.encode(prompt, add_special_tokens=False)
    params = SamplingParams(temperature=req.temperature, top_p=req.top_p, max_new_tokens=req.max_tokens)
    outbox = engine_loop.submit(ids, params)
    # stream
    if req.stream:
        first = await outbox.get()
        if first[0] in ERROR_STATUS:
            raise HTTPException(status_code=ERROR_STATUS[first[0]], detail=first[1])
        return StreamingResponse(_stream(outbox, first), media_type="text/event-stream")
    return await _complete(outbox, ids, request)


def main():
    global engine, engine_loop, model_name
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-model-name", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--max-batch-size", type=int, default=8)
    args = ap.parse_args()
    model_name = args.served_model_name or os.path.basename(os.path.normpath(args.model))
    engine = LLMEngine(EngineConfig(model_dir=args.model, max_len=args.max_len,
                                    max_batch_size=args.max_batch_size))
    engine_loop = EngineLoop(engine)
    engine_loop.start()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
