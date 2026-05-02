# Pancake

Qwen3-VL geometry reasoning web app — upload a geometry image and get step-by-step reasoning.

## Setup

### 1. Start the vLLM server (Terminal 1)

```bash
conda activate cosyvoice_vllm
bash src/model_code/vllm_serve.sh /data/nk/weights/Qwen3-VL-8B-pancake/ 8008 1
```

Arguments: `<model_path> <port> <cuda_device>`

### 2. Start the web server (Terminal 2)

```bash
bash webapp/run.sh
```

Open **http://localhost:7870** in your browser.

Optional: `bash webapp/run.sh [PORT] [VLLM_PORT]`

## Project Structure

```
webapp/
  run.sh          # web server launcher
  server.py       # FastAPI server (proxies to vLLM)
  static/
    index.html    # single-page UI

src/model_code/
  vllm_serve.sh   # vLLM serve launcher
  qwen3_base_eval.py  # evaluation script
```

## Evaluation

```bash
python src/model_code/qwen3_base_eval.py
```
