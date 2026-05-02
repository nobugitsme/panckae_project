"""
Pancake - Qwen3-VL-8B-Thinking image analysis server

Start the vllm server first:
  bash src/model_code/vllm_serve.sh /data/nk/weights/Qwen3-VL-8B-Thinking/ 8000 0
"""

import base64
import json
import mimetypes
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

# ──────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "/data/nk/weights/Qwen3-VL-8B-Thinking/")
VLLM_BASE_URL = os.environ.get("VLLM_URL", "http://localhost:8000/v1")
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "4096"))
DEFAULT_SYSTEM_PROMPT = ""

BASE_DIR  = Path(__file__).parent
COT_JSON  = Path("/home/nk/projects/math_project/data/cot_format/cot_version3.json")

def _load_cot_data():
    if COT_JSON.exists():
        with open(COT_JSON, encoding="utf-8") as f:
            return json.load(f)
    return []

COT_DATA = _load_cot_data()

# ──────────────────────────────────────────────
# App
# ──────────────────────────────────────────────
app = FastAPI(title="Pancake")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def index():
    return (BASE_DIR / "static" / "index.html").read_text(encoding="utf-8")


@app.post("/api/analyze")
async def analyze(
    image: UploadFile = File(...),
    prompt: str = Form(default="Please analyze this image in detail."),
    system_prompt: str = Form(default=DEFAULT_SYSTEM_PROMPT),
):
    raw = await image.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Image file is empty.")

    mime_type, _ = mimetypes.guess_type(image.filename or "image.jpg")
    mime_type = mime_type or "image/jpeg"
    b64 = base64.b64encode(raw).decode("utf-8")
    data_url = f"data:{mime_type};base64,{b64}"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": data_url}},
            {"type": "text", "text": prompt},
        ],
    })

    def _stream_generator():
        try:
            client = OpenAI(api_key="EMPTY", base_url=VLLM_BASE_URL)
            stream = client.chat.completions.create(
                model=MODEL_PATH,
                messages=messages,
                stream=True,
                max_tokens=MAX_TOKENS,
                temperature=0.0,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                content = getattr(delta, "content", None)
                if content:
                    payload = json.dumps({"type": "token", "content": content}, ensure_ascii=False)
                    yield f"data: {payload}\n\n"

            yield "data: " + json.dumps({"type": "done"}) + "\n\n"

        except Exception as exc:
            err = json.dumps({"type": "error", "message": str(exc)}, ensure_ascii=False)
            yield f"data: {err}\n\n"

    return StreamingResponse(
        _stream_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


EXAMPLE_INDICES = [0, 292, 635, 895, 161, 346, 514, 1416, 1749]

@app.get("/api/examples")
async def examples():
    """Return fixed example problems from the COT dataset."""
    if not COT_DATA:
        raise HTTPException(status_code=404, detail="COT dataset not found.")
    result = []
    for idx in EXAMPLE_INDICES:
        item = COT_DATA[idx]
        content = item["messages"][0]["content"]
        lines = content.replace("<image>", "").split("\n")
        question = lines[0].strip()
        choices = [l.strip() for l in lines[1:] if l.strip() and not l.startswith("First") and l.strip() != "Choices:"]
        img_path = item["images"][0] if item.get("images") else None
        if not img_path or not Path(img_path).exists():
            continue
        result.append({"image_path": img_path, "question": question, "choices": choices})
    return result


@app.get("/api/example_image")
async def example_image(path: str):
    """Serve a local image file by absolute path."""
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    # restrict to known safe directory
    try:
        p.resolve().relative_to(Path("/home/nk/projects/InterGPS").resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="Access denied.")
    return FileResponse(str(p))


@app.get("/api/health")
async def health():
    """Check vllm server connection"""
    try:
        client = OpenAI(api_key="EMPTY", base_url=VLLM_BASE_URL)
        models = client.models.list()
        names = [m.id for m in models.data]
        return {"status": "ok", "models": names, "vllm_url": VLLM_BASE_URL}
    except Exception as exc:
        return {"status": "error", "message": str(exc), "vllm_url": VLLM_BASE_URL}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=7860, reload=True)
