"""OpenAI-compatible chat route over the shared sampler core, for text slider models.

``qwen4-slider-server`` serves the core's JSON routes (``/health``,
``/samplers``, ``/sample``, ``/merge``, ``/unload``, ``/outputs/...``) plus:

* ``GET  /v1/models``
* ``POST /v1/chat/completions`` with one extra field, ``sliders``: the same
  slider refs as ``/sample`` (``"sl_...:0.8"``, a local path, ``sha256:...`` or
  ``{"ref": ..., "strength": ...}``). Strength 1.0 is each slider's searched best.

The model is a single-turn chat model on the sliders: system messages become
the ``system`` option (text before the prompt in the user turn), exactly one
user message is required, and earlier assistant turns are refused rather than
silently dropped. Decoding is greedy, as on sliders.ntcai.xyz, so
``temperature``/``top_p`` are ignored and reported as such. ``stream: true``
sends server-sent events; products that stream (Glimmer) send tokens as they
are generated, others send the reply as one chunk.

Binds to 127.0.0.1 and has no authentication, like the core server.
"""

from __future__ import annotations

import argparse
from contextvars import copy_context
import hashlib
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import queue
import threading
import time
from urllib.parse import urlsplit
from uuid import uuid4

from particle_sliders.sampling import RequestError
from particle_sliders.sampling.http import make_handler as core_handler

from .sampler import STREAM

DEFAULT_MODEL = "qwen-4-35b-a3b"
_DONE = object()


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if not isinstance(part, dict) or part.get("type") != "text" or not isinstance(part.get("text"), str):
                raise RequestError("only text message parts are supported")
            parts.append(part["text"])
        return "\n".join(parts)
    raise RequestError("message content must be text")


def chat_request(body, models):
    """Translate an OpenAI chat body into a ``particle-slider-sample-v1`` request.

    ``models`` maps every accepted name (ids and aliases) to its canonical model.
    """
    if not isinstance(body, dict):
        raise RequestError("request body must be a JSON object")
    name = body.get("model") or DEFAULT_MODEL
    model = models.get(name) if isinstance(name, str) else None
    if model is None:
        raise RequestError(f"unknown model {name!r}; GET /v1/models lists them")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise RequestError("messages is required")
    system, users = [], []
    for message in messages:
        if not isinstance(message, dict):
            raise RequestError("each message is an object")
        role = message.get("role")
        if role in ("system", "developer"):
            system.append(_text(message.get("content")))
        elif role == "user":
            users.append(_text(message.get("content")))
        else:
            raise RequestError("slider chat is single-turn: send system messages and one user message")
    if len(users) != 1 or messages[-1].get("role") != "user":
        raise RequestError("slider chat is single-turn: send exactly one user message, last")
    if body.get("n", 1) != 1:
        raise RequestError("n must be 1")
    options = {"format": "json"}
    if system:
        options["system"] = "\n\n".join(system)
    tokens = body.get("max_completion_tokens", body.get("max_tokens"))
    if tokens is not None:
        options["max_tokens"] = tokens
    seed = body.get("seed")
    request = {"schema": "particle-slider-sample-v1", "model": model, "prompt": users[0],
               "seed": 0 if seed is None else seed, "sliders": body.get("sliders") or [],
               "options": options}
    return request, bool(body.get("stream", False))


def _completion_id(receipt):
    return "chatcmpl-" + receipt["sha256"][:24]


def completion(receipt, model, reply):
    usage = {"prompt_tokens": reply.get("prompt_tokens"), "completion_tokens": reply["completion_tokens"]}
    if usage["prompt_tokens"] is not None:
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    receipt = dict(receipt, url="/outputs/" + Path(receipt["output"]).name)
    return {"id": _completion_id(receipt), "object": "chat.completion", "created": int(time.time()),
            "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": reply["text"]},
                         "finish_reason": reply["finish_reason"]}],
            "usage": usage, "particle_slider": receipt}


def _reply(receipt):
    return json.loads(Path(receipt["output"]).read_text(encoding="utf-8"))


def make_handler(hub):
    Base = core_handler(hub)

    def models():
        names = {}
        for info in hub.describe():
            if "error" in info:
                continue
            for name in (info["model"], *info.get("aliases", ())):
                names[name] = info["model"]
        return names

    class Handler(Base):
        def _openai_error(self, status, message):
            self._send(status, {"error": {"message": message, "type": "invalid_request_error"
                                          if status == 400 else "server_error"}})

        def do_GET(self):
            if urlsplit(self.path).path == "/v1/models":
                listed = sorted(set(models().values()))
                return self._send(200, {"object": "list", "data": [
                    {"id": m, "object": "model", "owned_by": "particle-sliders"} for m in listed]})
            return super().do_GET()

        def do_POST(self):
            if urlsplit(self.path).path != "/v1/chat/completions":
                return super().do_POST()
            try:
                request, stream = chat_request(self._body(), models())
            except (RequestError, json.JSONDecodeError) as error:
                return self._openai_error(400, str(error))
            try:
                # A chat may repeat an earlier request exactly; give each its own reply file.
                folder = hub.runner(request["model"]).output_dir
            except RequestError as error:
                return self._openai_error(400, str(error))
            request["output"] = str(folder / f"{request['model']}-chat-{uuid4().hex}.json")
            if stream:
                return self._stream(request)
            try:
                receipt = hub.sample(request)
            except (RequestError, FileExistsError) as error:
                return self._openai_error(400, str(error))
            except Exception as error:  # noqa: BLE001 - report, keep serving
                return self._openai_error(500, f"{type(error).__name__}: {error}")
            self._send(200, completion(receipt, request["model"], _reply(receipt)))

        def _stream(self, request):
            events, result = queue.Queue(), {}

            def work():
                STREAM.set(events.put)
                try:
                    result["receipt"] = hub.sample(request)
                except BaseException as error:  # noqa: BLE001 - surfaced to the client
                    result["error"] = error
                finally:
                    events.put(_DONE)

            threading.Thread(target=copy_context().run, args=(work,), daemon=True).start()
            first = events.get()
            if first is _DONE and "error" in result:
                error = result["error"]
                status = 400 if isinstance(error, (RequestError, FileExistsError)) else 500
                return self._openai_error(status, str(error) if status == 400 else f"{type(error).__name__}: {error}")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            stream_id = "chatcmpl-" + hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()[:24]
            created = int(time.time())

            def chunk(delta, finish=None):
                payload = {"id": stream_id, "object": "chat.completion.chunk", "created": created,
                           "model": request["model"],
                           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                self.wfile.write(b"data: " + json.dumps(payload).encode() + b"\n\n")
                self.wfile.flush()

            chunk({"role": "assistant"})
            sent = ""
            event = first
            while event is not _DONE:
                sent += event
                chunk({"content": event})
                event = events.get()
            if "error" in result:
                error = result["error"]
                self.wfile.write(b"data: " + json.dumps({"error": {"message": f"{type(error).__name__}: {error}"}})
                                 .encode() + b"\n\n")
            else:
                reply = _reply(result["receipt"])
                if reply["text"].startswith(sent) and len(reply["text"]) > len(sent):
                    chunk({"content": reply["text"][len(sent):]})
                chunk({}, reply["finish_reason"])
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def serve(hub, host="127.0.0.1", port=8921):
    server = ThreadingHTTPServer((host, port), make_handler(hub))
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main(argv=None):
    from particle_sliders.sampling.hub import Hub

    parser = argparse.ArgumentParser(prog="qwen4-slider-server", description=__doc__.split("\n\n")[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8921)
    parser.add_argument("--model", action="append", help="serve only these models (default: qwen-4-35b-a3b)")
    parser.add_argument("--output-dir", type=Path, help="where replies and merges are written")
    args = parser.parse_args(argv)
    serve(Hub(args.model or [DEFAULT_MODEL], output_dir=args.output_dir), args.host, args.port)


if __name__ == "__main__":
    main()
