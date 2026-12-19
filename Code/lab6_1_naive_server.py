"""Lab 6.1 [CPU or GPU-S]: the simplest real inference server, and why it does not scale.
One model in Hugging Face transformers behind an OpenAI-compatible streaming endpoint.
Requests are served one at a time (a lock), so there is no batching at all.
    pip install torch transformers fastapi uvicorn
    python lab6_1_naive_server.py [model]          # default: a 135M model, fine on CPU
    python lab5_1_benchmark_harness.py --url http://localhost:8000 --n 8
Then run the same harness against vLLM (Chapter 9) and compare the tables.
"""
import json
import sys
import threading
import time

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

MODEL = sys.argv[1] if len(sys.argv) > 1 else "HuggingFaceTB/SmolLM2-135M-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device)
lock = threading.Lock()            # one request at a time: the bottleneck we want to see
app = FastAPI()


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": MODEL, "object": "model"}]}


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    ids = tok.apply_chat_template(body["messages"], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True).to(device)
    streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    kwargs = dict(**ids, streamer=streamer, max_new_tokens=body.get("max_tokens", 64),
                  do_sample=body.get("temperature", 0) > 0, temperature=body.get("temperature") or None)

    def work():
        with lock:
            model.generate(**kwargs)
    threading.Thread(target=work, daemon=True).start()

    def events():
        out = []
        for piece in streamer:
            if piece:
                out.append(piece)
                yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": piece}}]}) + "\n\n"
        usage = {"prompt_tokens": ids["input_ids"].shape[1], "completion_tokens": len(tok("".join(out), add_special_tokens=False)["input_ids"])}
        yield "data: " + json.dumps({"choices": [], "usage": usage}) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    print(f"Serving {MODEL} on {device} at http://localhost:8000 (one request at a time)")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")
