#!/usr/bin/env python3
"""
serve.py - SageMaker-style entrypoint for the AdaptFM Efficient-Qwen submission.

Exposes on port $SERVE_PORT (default 8080):
    GET  /ping                 -> 200 when the model is loaded and ready
    POST /invocations          -> SageMaker entry; {"prompt"|"messages", "max_tokens", "thinking"}
    POST /v1/completions       -> raw text completions (latency track) - proxied to vLLM
    POST /v1/chat/completions  -> chat completions (quality track) - proxied, streaming-safe

Design
------
We launch an in-container `vllm serve` on 127.0.0.1:$VLLM_PORT and run a thin FastAPI
reverse proxy on $SERVE_PORT. The proxy:
  * adds /ping and /invocations (the SageMaker contract), and
  * forwards /v1/completions and /v1/chat/completions verbatim to vLLM (sub-ms localhost hop).

Every knob is an env var, so this *one* script serves all phases of the sprint - we only
change the env / speculative config to go from "AWQ only" to "AWQ + MTP" to "AWQ + MTP + fp8 KV".

Thinking ON/OFF
---------------
GPQA is scored with thinking ON; MMLU-Pro and IFEval with thinking OFF. We honour the
standard Qwen/vLLM mechanism: a request may carry `chat_template_kwargs.enable_thinking`
(bool); we pass it through to vLLM unchanged. For /invocations we map the top-level
`thinking` flag onto that field. When a chat request does not specify it, we inject
DEFAULT_ENABLE_THINKING. >>> Verify against the real harness in Phase 0/1 (see README in
modal_app.py): if the harness instead expects a server-side no-think template, set
CHAT_TEMPLATE=/opt/program/qwen_no_think.jinja for the MMLU/IFEval pass.

Env vars (defaults in parens)
-----------------------------
    MODEL_PATH (/opt/ml/model)            SERVED_MODEL_NAME (Qwen/Qwen3.5-4B)
    SERVE_PORT (8080)                     VLLM_PORT (8000)
    MAX_MODEL_LEN (16384)                 GPU_MEMORY_UTILIZATION (0.90)
      (>= 12288 GPQA output + prompt; do not lower below ~13500 or GPQA truncates)
    QUANTIZATION ("")                     KV_CACHE_DTYPE (auto)
    SPECULATIVE_CONFIG ("")  JSON, e.g. {"method":"mtp","num_speculative_tokens":2}
    ENFORCE_EAGER (0)                     ENABLE_CHUNKED_PREFILL (1)
    MAX_NUM_SEQS ("")                     DEFAULT_ENABLE_THINKING (0)
    CHAT_TEMPLATE ("")                    DTYPE (bfloat16)
    EXTRA_VLLM_ARGS ("")                  VLLM_STARTUP_TIMEOUT (900)
"""
from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from contextlib import asynccontextmanager

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse


def env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def env_bool(key: str, default: bool = False) -> bool:
    return env(key, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


MODEL_PATH = env("MODEL_PATH", "/opt/ml/model")
SERVED_MODEL_NAME = env("SERVED_MODEL_NAME", "Qwen/Qwen3.5-4B")
SERVE_PORT = int(env("SERVE_PORT", "8080"))
VLLM_PORT = int(env("VLLM_PORT", "8000"))
VLLM_URL = f"http://127.0.0.1:{VLLM_PORT}"
DEFAULT_ENABLE_THINKING = env_bool("DEFAULT_ENABLE_THINKING", False)
STARTUP_TIMEOUT = float(env("VLLM_STARTUP_TIMEOUT", "900"))

_vllm_proc: subprocess.Popen | None = None
_client: httpx.AsyncClient | None = None


def build_vllm_cmd() -> list[str]:
    """Assemble the `vllm serve` command from env vars."""
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", MODEL_PATH,
        "--served-model-name", SERVED_MODEL_NAME,
        "--host", "127.0.0.1",
        "--port", str(VLLM_PORT),
        "--max-model-len", env("MAX_MODEL_LEN", "16384"),
        "--gpu-memory-utilization", env("GPU_MEMORY_UTILIZATION", "0.90"),
        "--dtype", env("DTYPE", "bfloat16"),
        "--disable-log-requests",
    ]
    if env("QUANTIZATION"):
        cmd += ["--quantization", env("QUANTIZATION")]
    if env("KV_CACHE_DTYPE", "auto") != "auto":
        cmd += ["--kv-cache-dtype", env("KV_CACHE_DTYPE")]
    if env("SPECULATIVE_CONFIG"):
        # Validate it is JSON so we fail loudly here rather than deep in vLLM.
        json.loads(env("SPECULATIVE_CONFIG"))
        cmd += ["--speculative-config", env("SPECULATIVE_CONFIG")]
    if env_bool("ENABLE_CHUNKED_PREFILL", True):
        cmd += ["--enable-chunked-prefill"]
    if env_bool("ENFORCE_EAGER", False):
        cmd += ["--enforce-eager"]
    if env("MAX_NUM_SEQS"):
        cmd += ["--max-num-seqs", env("MAX_NUM_SEQS")]
    if env("CHAT_TEMPLATE"):
        cmd += ["--chat-template", env("CHAT_TEMPLATE")]
    if env("EXTRA_VLLM_ARGS"):
        cmd += shlex.split(env("EXTRA_VLLM_ARGS"))
    return cmd


def start_vllm() -> subprocess.Popen:
    cmd = build_vllm_cmd()
    print(f"[serve] launching vLLM:\n  {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    return subprocess.Popen(cmd, env=os.environ.copy())


def wait_for_vllm(timeout: float) -> None:
    """Block until vLLM /health returns 200 (or the process dies / we time out)."""
    deadline = time.time() + timeout
    with httpx.Client(timeout=5.0) as c:
        while time.time() < deadline:
            if _vllm_proc is not None and _vllm_proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early with code {_vllm_proc.returncode}")
            try:
                if c.get(f"{VLLM_URL}/health").status_code == 200:
                    print("[serve] vLLM is ready.", flush=True)
                    return
            except httpx.HTTPError:
                pass
            time.sleep(2.0)
    raise TimeoutError(f"vLLM did not become ready within {timeout}s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _vllm_proc, _client
    _vllm_proc = start_vllm()
    wait_for_vllm(STARTUP_TIMEOUT)
    _client = httpx.AsyncClient(base_url=VLLM_URL, timeout=httpx.Timeout(600.0))
    try:
        yield
    finally:
        if _client is not None:
            await _client.aclose()
        if _vllm_proc is not None and _vllm_proc.poll() is None:
            _vllm_proc.send_signal(signal.SIGINT)
            try:
                _vllm_proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                _vllm_proc.kill()


app = FastAPI(lifespan=lifespan)


@app.get("/ping")
async def ping():
    """SageMaker health check: 200 only once vLLM is actually serving."""
    try:
        r = await _client.get("/health")
        if r.status_code == 200:
            return Response(status_code=200)
    except Exception:
        pass
    return Response(status_code=503)


async def _proxy(path: str, raw_body: bytes, stream: bool):
    """Forward a request body to vLLM; stream the response when stream=True."""
    headers = {"content-type": "application/json"}
    if stream:
        async def gen():
            async with _client.stream("POST", path, content=raw_body, headers=headers) as r:
                async for chunk in r.aiter_raw():
                    yield chunk
        return StreamingResponse(gen(), media_type="text/event-stream")
    r = await _client.post(path, content=raw_body, headers=headers)
    return Response(content=r.content, status_code=r.status_code,
                    media_type=r.headers.get("content-type", "application/json"))


@app.post("/v1/completions")
async def v1_completions(request: Request):
    body = await request.body()
    payload = json.loads(body) if body else {}
    return await _proxy("/v1/completions", body, bool(payload.get("stream")))


@app.post("/v1/chat/completions")
async def v1_chat_completions(request: Request):
    body = await request.body()
    payload = json.loads(body) if body else {}
    # Inject a default thinking mode only if the caller did not specify one.
    ctk = payload.setdefault("chat_template_kwargs", {})
    if "enable_thinking" not in ctk:
        ctk["enable_thinking"] = DEFAULT_ENABLE_THINKING
        body = json.dumps(payload).encode()
    return await _proxy("/v1/chat/completions", body, bool(payload.get("stream")))


@app.post("/invocations")
async def invocations(request: Request):
    """SageMaker entry. Accepts chat ({"messages":...}) or raw ({"prompt":...}).

    Returns the AdaptFM-expected shape: {"choices": [{"text": "<generated text>"}]}.
    """
    payload = await request.json()
    max_tokens = int(payload.get("max_tokens", 512))
    temperature = float(payload.get("temperature", 0.0))

    if "messages" in payload:
        enable_thinking = bool(payload.get("thinking", DEFAULT_ENABLE_THINKING))
        req = {
            "model": SERVED_MODEL_NAME,
            "messages": payload["messages"],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        for k in ("top_p", "top_k", "stop", "seed", "presence_penalty", "frequency_penalty"):
            if k in payload:
                req[k] = payload[k]
        r = await _client.post("/v1/chat/completions", json=req)
        r.raise_for_status()
        choice = r.json()["choices"][0]
        text = choice.get("message", {}).get("content", "")
    else:
        req = {
            "model": SERVED_MODEL_NAME,
            "prompt": payload.get("prompt", payload.get("inputs", "")),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        for k in ("top_p", "top_k", "stop", "seed", "ignore_eos", "min_tokens"):
            if k in payload:
                req[k] = payload[k]
        r = await _client.post("/v1/completions", json=req)
        r.raise_for_status()
        text = r.json()["choices"][0].get("text", "")

    return JSONResponse({"choices": [{"text": text}]})


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=SERVE_PORT, log_level="info")
