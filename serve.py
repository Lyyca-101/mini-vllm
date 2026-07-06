"""nano-vLLM 最小 OpenAI-compatible server。

第一版只实现非 streaming 的 /v1/completions，目标是让 GuideLLM 0.7.1
可以通过 OpenAI HTTP backend 压测 nano-vLLM 的连续批处理路径。

验证命令示例：

    /usr/bin/python3 serve.py \
      --model ~/huggingface/Qwen3-0.6B/ \
      --host 127.0.0.1 \
      --port 8000 \
      --gpu-memory-utilization 0.8 \
      --enforce-eager

    env -u ALL_PROXY -u HTTPS_PROXY -u HTTP_PROXY -u http_proxy -u https_proxy -u all_proxy \
    guidellm run \
      --backend kind=openai_http,target=http://127.0.0.1:8000,model=Qwen3-0.6B,request_format=/v1/completions,stream=false \
      --tokenizer kind=huggingface_auto,model=/home/lee-101/huggingface/Qwen3-0.6B \
      --profile kind=synchronous \
      --constraint kind=max_requests,count=4 \
      --data kind=synthetic_text,prompt_tokens=128,output_tokens=32

本地 GuideLLM 0.7.1 的 openai_http backend 默认 stream=true；第一版 server
只支持非 streaming，所以命令里必须显式设置 stream=false。当前环境还需要清除
SOCKS proxy 变量，并显式传本地 tokenizer 路径，避免 HuggingFace 联网下载。

注意：本 server 暂不实现 streaming，因此 GuideLLM 的 TTFT / ITL 不保证精确；
要测这些指标需要后续补 SSE streaming。非 streaming 下 TPOT 是端到端估算。
"""

from __future__ import annotations

import argparse
import asyncio
import atexit
import itertools
import logging
import os
import time
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sanic import Sanic
from sanic.exceptions import BadRequest
from sanic.request import Request
from sanic.response import HTTPResponse
from sanic.response import json as sanic_json

from nanovllm import LLM, SamplingParams


DEFAULT_MODEL = "~/huggingface/Qwen3-0.6B/"
MIN_TEMPERATURE = 1e-10

logger = logging.getLogger("nano_vllm.server")


@dataclass
class ServerConfig:
    model: str = DEFAULT_MODEL
    host: str = "127.0.0.1"
    port: int = 8000
    max_model_len: int | None = None
    gpu_memory_utilization: float = 0.8
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    mixed_batch: bool = True
    max_num_seqs: int | None = None
    max_queue_size: int = 1024
    request_timeout_s: float = 300.0
    log_requests: bool = True


@dataclass
class ServerRequestState:
    server_request_id: str
    engine_request_id: int | None
    prompt: str
    prompt_token_ids: list[int]
    max_tokens: int
    temperature: float
    ignore_eos: bool
    created_unix_s: int
    future: asyncio.Future
    completion_token_ids: list[int] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    error: str | None = None
    cancelled: bool = False
    enqueued_monotonic_s: float = field(default_factory=time.perf_counter)


class NanoVLLMServer:
    """把 HTTP 请求集中送进一个后台 generation loop。"""

    def __init__(self, config: ServerConfig):
        self.config = config
        self.model_path = os.path.abspath(os.path.expanduser(config.model))
        self.model_id = Path(self.model_path).name
        self.request_counter = itertools.count()

        llm_kwargs: dict[str, Any] = {
            "gpu_memory_utilization": config.gpu_memory_utilization,
            "tensor_parallel_size": config.tensor_parallel_size,
            "enforce_eager": config.enforce_eager,
        }
        if config.max_model_len is not None:
            llm_kwargs["max_model_len"] = config.max_model_len
        if config.max_num_seqs is not None:
            llm_kwargs["max_num_seqs"] = config.max_num_seqs

        logger.info("loading model from %s", self.model_path)
        self.llm = LLM(self.model_path, **llm_kwargs)
        # server 自己在 after_server_stop 里关闭 engine，避免 atexit 二次清理。
        with suppress(Exception):
            atexit.unregister(self.llm.exit)

        if not hasattr(self.llm.scheduler, "mixed_batch"):
            raise RuntimeError(
                "--mixed-batch/--no-mixed-batch requested, but scheduler does not support this control"
            )
        self.llm.scheduler.mixed_batch = config.mixed_batch

        self.pending_queue: asyncio.Queue[ServerRequestState] | None = None
        self.request_event: asyncio.Event | None = None
        self.background_task: asyncio.Task | None = None
        self.running: dict[int, ServerRequestState] = {}
        self.completed_requests = 0
        self.failed_requests = 0
        self.engine_failed = False
        self.shutdown = False

    def build_app(self) -> Sanic:
        app = Sanic("nano_vllm_openai_compatible_server")
        app.ctx.server = self

        @app.listener("before_server_start")
        async def start_background_loop(app_: Sanic):
            # 队列和 Future 都属于 Sanic 的事件循环，必须在 server start 后创建。
            self.pending_queue = asyncio.Queue(maxsize=self.config.max_queue_size)
            self.request_event = asyncio.Event()
            self.background_task = asyncio.create_task(self.generation_loop())
            logger.info(
                "server ready: model=%s mixed_batch=%s max_queue_size=%s",
                self.model_id,
                self.config.mixed_batch,
                self.config.max_queue_size,
            )

        @app.listener("after_server_stop")
        async def stop_background_loop(app_: Sanic):
            self.shutdown = True
            if self.request_event is not None:
                self.request_event.set()
            if self.background_task is not None:
                self.background_task.cancel()
                with suppress(asyncio.CancelledError):
                    await self.background_task
            with suppress(Exception):
                self.llm.exit()

        @app.get("/health")
        async def health(_request: Request):
            if self.engine_failed:
                return sanic_json({"status": "error"}, status=503)
            return sanic_json({"status": "ok"})

        @app.get("/v1/models")
        async def models(_request: Request):
            return sanic_json(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.model_id,
                            "object": "model",
                            "created": 0,
                            "owned_by": "nano-vllm",
                        }
                    ],
                }
            )

        @app.get("/metrics")
        async def metrics(_request: Request):
            pending = self.pending_queue.qsize() if self.pending_queue is not None else 0
            return sanic_json(
                {
                    "pending_requests": pending,
                    "running_requests": len(self.running),
                    "completed_requests": self.completed_requests,
                    "failed_requests": self.failed_requests,
                }
            )

        @app.post("/v1/completions")
        async def completions(request: Request):
            return await self.handle_completion(request)

        return app

    async def handle_completion(self, request: Request):
        if self.engine_failed:
            return error_response("engine is unavailable after an internal failure", 503, code="engine_failed")
        if self.pending_queue is None or self.request_event is None:
            return error_response("server is not ready", 503, code="server_not_ready")

        payload = parse_json_payload(request)
        if isinstance(payload, HTTPResponse):
            return payload

        validation = self.validate_completion_payload(payload)
        if isinstance(validation, HTTPResponse):
            return validation
        prompt, max_tokens, temperature, ignore_eos = validation

        prompt_token_ids = self.llm.tokenizer.encode(prompt)
        if not prompt_token_ids:
            return error_response(
                "prompt must tokenize to at least one token",
                400,
                param="prompt",
                code="empty_prompt",
            )

        if self.pending_queue.full():
            return error_response("request queue is full", 429, code="queue_full")

        request_index = next(self.request_counter)
        server_request_id = f"cmpl-{request_index}"
        future = asyncio.get_running_loop().create_future()
        state = ServerRequestState(
            server_request_id=server_request_id,
            engine_request_id=None,
            prompt=prompt,
            prompt_token_ids=prompt_token_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            ignore_eos=ignore_eos,
            created_unix_s=int(time.time()),
            future=future,
            prompt_tokens=len(prompt_token_ids),
        )

        self.pending_queue.put_nowait(state)
        self.request_event.set()
        if self.config.log_requests:
            logger.info(
                "request enqueued id=%s prompt_tokens=%s max_tokens=%s pending=%s running=%s",
                state.server_request_id,
                state.prompt_tokens,
                state.max_tokens,
                self.pending_queue.qsize(),
                len(self.running),
            )

        try:
            await asyncio.wait_for(asyncio.shield(future), timeout=self.config.request_timeout_s)
        except asyncio.TimeoutError:
            state.cancelled = True
            state.error = "request timed out"
            self.failed_requests += 1
            logger.warning("request timeout id=%s", state.server_request_id)
            return error_response("request timed out", 504, code="request_timeout")
        except Exception:
            self.failed_requests += 1
            logger.exception("request failed id=%s", state.server_request_id)
            return error_response("internal server error", 500, code="internal_error")

        text = self.llm.tokenizer.decode(state.completion_token_ids)
        state.completion_tokens = len(state.completion_token_ids)
        latency_s = time.perf_counter() - state.enqueued_monotonic_s
        if self.config.log_requests:
            logger.info(
                "request complete id=%s prompt_tokens=%s completion_tokens=%s latency_s=%.4f pending=%s running=%s",
                state.server_request_id,
                state.prompt_tokens,
                state.completion_tokens,
                latency_s,
                self.pending_queue.qsize(),
                len(self.running),
            )

        return sanic_json(
            {
                "id": state.server_request_id,
                "object": "text_completion",
                "created": state.created_unix_s,
                "model": self.model_id,
                "choices": [
                    {
                        "text": text,
                        "index": 0,
                        "logprobs": None,
                        "finish_reason": state.finish_reason or "length",
                    }
                ],
                "usage": {
                    "prompt_tokens": state.prompt_tokens,
                    "completion_tokens": state.completion_tokens,
                    "total_tokens": state.prompt_tokens + state.completion_tokens,
                },
            }
        )

    def validate_completion_payload(self, payload: dict[str, Any]):
        if "prompt" not in payload:
            return error_response("missing required field: prompt", 400, param="prompt", code="missing_prompt")

        prompt = payload["prompt"]
        if isinstance(prompt, list):
            return error_response(
                "batch prompt is not implemented; prompt must be a string",
                400,
                param="prompt",
                code="batch_prompt_not_supported",
            )
        if not isinstance(prompt, str):
            return error_response("prompt must be a string", 400, param="prompt", code="invalid_prompt")

        if bool(payload.get("stream", False)):
            return error_response(
                "streaming is not implemented; use stream=false",
                400,
                param="stream",
                code="stream_not_supported",
            )

        max_tokens = payload.get("max_tokens", 16)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
            return error_response(
                "max_tokens must be a positive integer",
                400,
                param="max_tokens",
                code="invalid_max_tokens",
            )

        temperature = payload.get("temperature", 1.0)
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool):
            return error_response(
                "temperature must be a number",
                400,
                param="temperature",
                code="invalid_temperature",
            )
        temperature = float(temperature)
        if temperature <= MIN_TEMPERATURE:
            return error_response(
                f"temperature must be greater than {MIN_TEMPERATURE}",
                400,
                param="temperature",
                code="invalid_temperature",
            )

        ignore_eos = bool(payload.get("ignore_eos", True))
        return prompt, max_tokens, temperature, ignore_eos

    async def generation_loop(self):
        assert self.pending_queue is not None
        assert self.request_event is not None

        while not self.shutdown:
            if not self.running and self.pending_queue.empty():
                self.request_event.clear()
                await self.request_event.wait()
                # 给同一事件循环 tick 内到达的并发 HTTP 请求一个合批窗口。
                await asyncio.sleep(0.001)

            self.drain_pending_requests()
            if not self.running:
                continue

            try:
                outputs, _num_tokens = self.llm.step()
            except Exception as exc:
                self.engine_failed = True
                logger.exception("engine step failed")
                self.fail_active_requests("internal generation error")
                raise exc

            for engine_request_id, completion_token_ids in outputs:
                state = self.running.pop(engine_request_id, None)
                if state is None:
                    continue
                state.completion_token_ids = list(completion_token_ids)
                state.completion_tokens = len(state.completion_token_ids)
                state.finish_reason = (
                    "length" if state.completion_tokens >= state.max_tokens or state.ignore_eos else "stop"
                )
                self.completed_requests += 1
                if not state.cancelled and not state.future.done():
                    state.future.set_result(state)

            # 让 Sanic 有机会接收下一批 HTTP 请求；真正推理仍然只有这个 loop 调用。
            await asyncio.sleep(0)

    def drain_pending_requests(self):
        assert self.pending_queue is not None
        while not self.pending_queue.empty():
            state = self.pending_queue.get_nowait()
            if state.cancelled:
                continue
            sampling_params = SamplingParams(
                temperature=state.temperature,
                max_tokens=state.max_tokens,
                ignore_eos=state.ignore_eos,
            )
            self.llm.add_request(state.prompt_token_ids, sampling_params)
            # LLM.add_request 当前不返回 seq_id，因此从 waiting 队列末尾读取刚加入的 Sequence。
            seq = self.llm.scheduler.waiting[-1]
            state.engine_request_id = seq.seq_id
            self.running[seq.seq_id] = state

    def fail_active_requests(self, message: str):
        for state in list(self.running.values()):
            state.error = message
            self.failed_requests += 1
            if not state.future.done():
                state.future.set_exception(RuntimeError(message))
        self.running.clear()


def parse_json_payload(request: Request):
    try:
        payload = request.json
    except BadRequest:
        return error_response("invalid JSON body", 400, code="invalid_json")
    if not isinstance(payload, dict):
        return error_response("request body must be a JSON object", 400, code="invalid_json")
    return payload


def error_response(
    message: str,
    status: int,
    *,
    param: str | None = None,
    code: str | None = None,
    error_type: str = "invalid_request_error",
):
    return sanic_json(
        {
            "error": {
                "message": message,
                "type": error_type,
                "param": param,
                "code": code,
            }
        },
        status=status,
    )


def parse_args() -> ServerConfig:
    parser = argparse.ArgumentParser(description="Run a minimal nano-vLLM OpenAI-compatible server.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=None)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.8)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--mixed-batch", dest="mixed_batch", action="store_true", default=True)
    parser.add_argument("--no-mixed-batch", dest="mixed_batch", action="store_false")
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-queue-size", type=int, default=1024)
    parser.add_argument("--request-timeout-s", type=float, default=300.0)
    parser.add_argument("--log-requests", dest="log_requests", action="store_true", default=True)
    parser.add_argument("--no-log-requests", dest="log_requests", action="store_false")
    return ServerConfig(**vars(parser.parse_args()))


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    config = parse_args()
    server = NanoVLLMServer(config)
    app = server.build_app()
    app.run(
        host=config.host,
        port=config.port,
        single_process=True,
        access_log=config.log_requests,
    )


if __name__ == "__main__":
    main()
