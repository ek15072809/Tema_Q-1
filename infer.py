#!/usr/bin/env python3
"""Tema_Q-1 chat, one-shot generation, and OpenAI-compatible API server.

CPU: native int4 engine (temaq_engine.dll) + the 4-bit model folder.
GPU: pass --device cuda and --f16-model pointing at the f16 model folder.

Chat and generate stream tokens by default (--no-stream for one-shot).
Default context window and generation budget are 4096 tokens each;
override with --max-seq / --max-new-tokens.
"""
import argparse, json, os, re, sys, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from temaq_engine import MODEL_NAME, ChatModel, Engine, DEFAULT_MAX_SEQ, DEFAULT_MAX_NEW

HERE = os.path.dirname(os.path.abspath(__file__))


def _console_clean(text):
    """Drop characters the console cannot represent (③) and control chars."""
    enc = (sys.stdout.encoding or "utf-8")
    try:
        text.encode(enc)
    except (UnicodeEncodeError, LookupError):
        text = text.encode(enc, errors="ignore").decode(enc, errors="ignore")
    text = text.replace(chr(0xFFFD), "")
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\x80-\x9f]", "", text)


def cprint(text="", end="\n"):
    sys.stdout.write(_console_clean(text) + end)
    sys.stdout.flush()


TAG_OPEN = '<think>'
TAG_CLOSE = '</think>'




class HFBackend:
    """Optional CUDA path using the f16 model and transformers."""

    def __init__(self, model_dir, max_seq=DEFAULT_MAX_SEQ):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, dtype=torch.float16, device_map="cuda",
            low_cpu_mem_usage=True, trust_remote_code=True)
        self.model.eval()
        self.max_seq = max_seq
        self.eos = self.tok.eos_token_id

    def _ids(self, messages, thinking=False):
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=bool(thinking))
        return self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")

    def _eos_ids(self, thinking=False):
        ids = []
        if isinstance(self.tok.eos_token_id, int):
            ids.append(self.tok.eos_token_id)
        tokens = [124895]  # the end-of-turn marker id
        if not thinking:
            # In direct-answer mode a repeated " response" closes the turn.
            tokens.append(124902)
        for t in tokens:
            i = t if isinstance(t, int) else self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i not in ids:
                ids.append(i)
        return ids

    def chat_full(self, messages, max_new_tokens=DEFAULT_MAX_NEW, temperature=0.7, top_p=0.9,
                  thinking=True, **kw):
        ids = self._ids(messages, thinking=thinking)
        with self.torch.no_grad():
            out = self.model.generate(
                ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
                temperature=max(temperature, 1e-5), top_p=top_p,
                eos_token_id=self._eos_ids(thinking=thinking),
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        new = out[0, ids.shape[1]:].tolist()
        n_new = len(new)
        reasoning = ""
        if thinking:
            i = self.tok.convert_tokens_to_ids(" response")
            if isinstance(i, int) and i in new:
                idx = new.index(i)
                reasoning = self.tok.decode(new[:idx], skip_special_tokens=True).strip()
                new = new[idx + 1:]
        text = self.tok.decode(new, skip_special_tokens=True).strip()
        return {"text": text, "reasoning": reasoning,
                "prompt_tokens": ids.shape[1], "completion_tokens": n_new}

    def chat(self, messages, max_new_tokens=DEFAULT_MAX_NEW, temperature=0.7, top_p=0.9,
             thinking=True, **kw):
        r = self.chat_full(messages, max_new_tokens=max_new_tokens,
                           temperature=temperature, top_p=top_p,
                           thinking=thinking, **kw)
        return r["text"], r["prompt_tokens"], r["completion_tokens"]

    def stream_events(self, messages, max_new_tokens=DEFAULT_MAX_NEW, temperature=0.7,
                      top_p=0.9, thinking=True, **kw):
        # The GPU path is one-shot; it is delivered as a single event.
        r = self.chat_full(messages, max_new_tokens=max_new_tokens, temperature=temperature,
                           top_p=top_p, thinking=thinking)
        if r["reasoning"]:
            yield ("reasoning", r["reasoning"])
        yield ("content", r["text"])


class Backend:
    def __init__(self, args):
        if args.device == "cuda":
            model_dir = args.f16_model or args.model
            quantized = False
            try:
                cfg = json.load(open(os.path.join(args.model, "config.json"), encoding="utf-8"))
                quantized = "quantization_config" in cfg
            except Exception:
                pass
            if args.f16_model or not quantized:
                if not os.path.exists(os.path.join(model_dir, "model.safetensors.index.json")):
                    raise SystemExit("--device cuda needs the f16 model (--f16-model), not the int4 file")
                self.impl = HFBackend(model_dir, max_seq=args.max_seq)
                self.kind = "cuda"
            else:
                from gpu_backend import GPU4BitBackend
                self.impl = GPU4BitBackend(args.model, max_seq=args.max_seq)
                self.kind = "cuda4"
        else:
            self.impl = ChatModel(args.model, threads=args.threads, max_seq=args.max_seq,
                                  thinking=getattr(args, "thinking", True))
            self.kind = "cpu"

    def chat_full(self, messages, max_new_tokens=DEFAULT_MAX_NEW, temperature=0.7, top_p=0.9, top_k=0,
                  repetition_penalty=1.05, thinking=True):
        if self.kind == "cpu":
            r = self.impl.chat_full(
                messages, max_new_tokens=max_new_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
                thinking=thinking)
            return {"text": r["text"], "reasoning": r["reasoning"],
                    "prompt_tokens": len(r["prompt_ids"]),
                    "completion_tokens": len(r["out_ids"])}
        if hasattr(self.impl, "chat_full"):
            return self.impl.chat_full(
                messages, max_new_tokens=max_new_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
                thinking=thinking)
        text, pt, ct = self.impl.chat(
            messages, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p,
            top_k=top_k, repetition_penalty=repetition_penalty, thinking=thinking)
        return {"text": text, "reasoning": "", "prompt_tokens": pt, "completion_tokens": ct}

    def chat(self, messages, max_new_tokens=DEFAULT_MAX_NEW, temperature=0.7, top_p=0.9, top_k=0,
             repetition_penalty=1.05, thinking=True):
        r = self.chat_full(messages, max_new_tokens=max_new_tokens,
                           temperature=temperature, top_p=top_p, top_k=top_k,
                           repetition_penalty=repetition_penalty, thinking=thinking)
        return r["text"], r["prompt_tokens"], r["completion_tokens"]

    def stream_events(self, messages, max_new_tokens=DEFAULT_MAX_NEW, temperature=0.7,
                      top_p=0.9, top_k=0, repetition_penalty=1.05, thinking=True):
        if self.kind == "cpu":
            return self.impl.stream_events(
                messages, max_new_tokens=max_new_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k, repetition_penalty=repetition_penalty,
                thinking=thinking)
        return self.impl.stream_events(
            messages, max_new_tokens=max_new_tokens, temperature=temperature,
            top_p=top_p, thinking=thinking)

    @property
    def tok(self):
        return self.impl.tok


# ---------------------------------------------------------------- server

def sse(obj):
    return ("data: " + json.dumps(obj, ensure_ascii=False) + "\n\n").encode("utf-8")


def make_handler(backend, lock):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"
        server_version = "TemaQ/1.0"

        def log_message(self, fmt, *args):
            if os.environ.get("TEMAQ_LOG"):
                sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

        def _cors(self):
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

        def _json(self, code, obj):
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            return json.loads(raw.decode("utf-8"))

        def do_OPTIONS(self):
            self.send_response(204)
            self._cors()
            self.end_headers()

        def do_GET(self):
            if self.path in ("/health", "/v1/health"):
                self._json(200, {"status": "ok", "model": MODEL_NAME, "backend": backend.kind})
            elif self.path == "/v1/models":
                self._json(200, {"object": "list", "data": [{
                    "id": MODEL_NAME, "object": "model", "created": 0, "owned_by": "local"}]})
            else:
                self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def do_POST(self):
            try:
                body = self._body()
            except Exception as e:
                self._json(400, {"error": {"message": str(e), "type": "invalid_request_error"}})
                return
            if self.path in ("/v1/chat/completions", "/chat/completions"):
                self.chat(body)
            elif self.path in ("/v1/completions", "/completions"):
                self.completions(body)
            else:
                self._json(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

        def _params(self, body):
            return dict(
                max_new_tokens=int(body.get("max_tokens") or body.get("max_completion_tokens") or DEFAULT_MAX_NEW),
                temperature=float(body.get("temperature", 0.7) if body.get("temperature") is not None else 0.7),
                top_p=float(body.get("top_p", 0.9) if body.get("top_p") is not None else 0.9),
                top_k=int(body.get("top_k", 0) or 0),
                repetition_penalty=float(body.get("repetition_penalty", 1.05) or 1.05),
                thinking=bool(body.get("enable_thinking", True)),
            )

        def chat(self, body):
            messages = body.get("messages")
            if not isinstance(messages, list) or not messages:
                self._json(400, {"error": {"message": "messages must be a non-empty list", "type": "invalid_request_error"}})
                return
            p = self._params(body)
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(body.get("stream", False))
            if not stream:
                with lock:
                    r = backend.chat_full(messages, **p)
                msg = {"role": "assistant", "content": r["text"]}
                if r["reasoning"]:
                    msg["reasoning_content"] = r["reasoning"]
                    msg["thinking"] = " thinking\n" + r["reasoning"] + "\n response"
                pt, ct = r["prompt_tokens"], r["completion_tokens"]
                self._json(200, {
                    "id": cid, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                    "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
                })
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self._cors()
            self.end_headers()
            first = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                     "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}
            self.wfile.write(sse(first)); self.wfile.flush()
            with lock:
                for kind, delta in backend.stream_events(messages, **p):
                    if not delta:
                        continue
                    field = "reasoning_content" if kind == "reasoning" else "content"
                    chunk = {"id": cid, "object": "chat.completion.chunk", "created": created,
                             "model": MODEL_NAME,
                             "choices": [{"index": 0, "delta": {field: delta}, "finish_reason": None}]}
                    self.wfile.write(sse(chunk)); self.wfile.flush()
            end = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": MODEL_NAME,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            self.wfile.write(sse(end))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def completions(self, body):
            prompt = body.get("prompt", "")
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
            p = self._params(body)
            # the chat template is intentionally used for a raw completion too
            text, pt, ct = backend.chat([{"role": "user", "content": str(prompt)}], **p)
            cid = "cmpl-" + uuid.uuid4().hex[:24]
            self._json(200, {
                "id": cid, "object": "text_completion", "created": int(time.time()), "model": MODEL_NAME,
                "choices": [{"index": 0, "text": text, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            })

    return Handler


def cmd_serve(args):
    backend = Backend(args)
    lock = threading.Lock()
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(backend, lock))
    print(f"{MODEL_NAME} OpenAI-compatible server: http://{args.host}:{args.port}/v1", flush=True)
    print("CPU engine" if backend.kind == "cpu" else "CUDA/f16 backend", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nbye", flush=True)
    finally:
        srv.server_close()


def trim_history(backend, history, max_new_tokens):
    """Drop the oldest non-system pair until the prompt fits the window."""
    kept_system = history[:1] if history and history[0]["role"] == "system" else []
    rest = history[len(kept_system):]
    while rest:
        kept_system_len = 0
        try:
            if backend.kind == "cpu":
                enc = backend.impl.encode_chat(kept_system + rest, thinking=True)
                return kept_system + rest, len(enc)
            return kept_system + rest, 0
        except Exception:
            pass
        del rest[:2]
    return kept_system, 0


def cmd_chat(args):
    backend = Backend(args)
    history = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    mode = "streaming" if args.stream else "one-shot"
    print(f"{MODEL_NAME} chat ({mode}). /reset, /exit", flush=True)
    while True:
        try:
            line = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/reset":
            history = [{"role": "system", "content": args.system}] if args.system else []
            print("(reset)")
            continue
        history.append({"role": "user", "content": line})
        print(f"\n{MODEL_NAME}: ", end="", flush=True)
        parts = []
        try:
            for _attempt in range(10):
                try:
                    if args.stream:
                        in_think = False
                        for kind, delta in backend.stream_events(
                                history, max_new_tokens=args.max_new_tokens,
                                temperature=args.temperature, top_p=args.top_p,
                                top_k=args.top_k,
                                repetition_penalty=args.repetition_penalty,
                                thinking=args.thinking):
                            if not delta:
                                continue
                            if kind == "reasoning":
                                if not args.show_thinking:
                                    continue
                                if not in_think:
                                    cprint("\n" + TAG_OPEN + "\n", end="")
                                    in_think = True
                                cprint(delta, end="")
                            else:
                                if in_think:
                                    cprint("\n" + TAG_CLOSE + "\n", end="")
                                    in_think = False
                                cprint(delta, end="")
                                parts.append(delta)
                        if in_think:
                            cprint("\n" + TAG_CLOSE + "\n", end="")
                    else:
                        r = backend.chat_full(
                            history, max_new_tokens=args.max_new_tokens,
                            temperature=args.temperature, top_p=args.top_p,
                            top_k=args.top_k,
                            repetition_penalty=args.repetition_penalty,
                            thinking=args.thinking)
                        if r["reasoning"] and args.show_thinking:
                            cprint("\n" + TAG_OPEN + "\n" + r["reasoning"] + "\n" + TAG_CLOSE + "\n", end="")
                        cprint(r["text"], end="\n")
                        parts.append(r["text"])
                    break
                except ValueError as e:
                    if "context window" in str(e) and len(history) > 1:
                        start = 1 if history[0]["role"] == "system" else 0
                        if len(history) <= start + 1:
                            raise
                        del history[start:start + 2]
                        print(f"\n(context window full - trimmed the oldest turns)", flush=True)
                        continue
                    raise
        except Exception as e:
            print(f"\n[error] {e}", flush=True)
            history.pop()
            continue
        print()
        history.append({"role": "assistant", "content": "".join(parts)})


def cmd_generate(args):
    backend = Backend(args)
    messages = [{"role": "user", "content": args.prompt}]
    gen_kw = dict(max_new_tokens=args.max_new_tokens, temperature=args.temperature,
                  top_p=args.top_p, top_k=args.top_k,
                  repetition_penalty=args.repetition_penalty, thinking=args.thinking)
    if args.stream:
        sink = [] if args.show_usage else None
        in_think = False
        for kind, delta in backend.stream_events(messages, **gen_kw):
            if not delta:
                continue
            if kind == "reasoning":
                if not args.show_thinking:
                    continue
                if not in_think:
                    cprint("\n" + TAG_OPEN + "\n", end="")
                    in_think = True
                cprint(delta, end="")
            else:
                if in_think:
                    cprint("\n" + TAG_CLOSE + "\n", end="")
                    in_think = False
                cprint(delta, end="")
        if in_think:
            cprint("\n" + TAG_CLOSE + "\n", end="")
        print(flush=True)
        if args.show_usage:
            r = backend.chat_full(messages, **gen_kw)
            print(f"\n[prompt {r['prompt_tokens']} tokens, completion {r['completion_tokens']} tokens]",
                  file=sys.stderr)
    else:
        r = backend.chat_full(messages, **gen_kw)
        if r["reasoning"] and args.show_thinking:
            cprint("\n" + TAG_OPEN + "\n" + r["reasoning"] + "\n" + TAG_CLOSE + "\n", end="")
        print(r["text"])
        if args.show_usage:
            print(f"\n[prompt {r['prompt_tokens']} tokens, completion {r['completion_tokens']} tokens]",
                  file=sys.stderr)


def main():
    for _s in (sys.stdout, sys.stderr):
        try:
            _s.reconfigure(errors="ignore")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="Tema_Q-1 inference")
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", default=os.path.join(HERE, "..", "huggingface-4bit"))
    common.add_argument("--f16-model", default=None)
    common.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    common.add_argument("--threads", type=int, default=0,
                        help="CPU threads (0 = auto: P-cores on hybrid CPUs)")
    common.add_argument("--max-seq", type=int, default=DEFAULT_MAX_SEQ,
                        help="context window in tokens (default 4096)")
    common.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW,
                        help="generation budget in tokens (default 4096)")
    common.add_argument("--temperature", type=float, default=0.7)
    common.add_argument("--top-p", type=float, default=0.9)
    common.add_argument("--top-k", type=int, default=0)
    common.add_argument("--repetition-penalty", type=float, default=1.05)
    common.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=True,
                        help="let the model emit a thinking block (default: on)")
    common.add_argument("--show-thinking", action="store_true",
                        help="also print the thinking stream")
    common.add_argument("--no-stream", dest="stream", action="store_false", default=True,
                        help="disable token streaming (print the full answer at once)")

    p = sub.add_parser("chat", parents=[common])
    p.add_argument("--system", default=None)
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("generate", parents=[common])
    p.add_argument("--prompt", required=True)
    p.add_argument("--show-usage", action="store_true")
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("serve", parents=[common])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
