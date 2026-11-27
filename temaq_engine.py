"""Python wrapper for the Tema_Q-1 native int4 engine and a small sampler."""
import ctypes, json, os, time
import numpy as np

MODEL_NAME = "Tema_Q-1"
DEFAULT_MAX_SEQ = 4096
DEFAULT_MAX_NEW = 4096


class Engine:
    def __init__(self, model_file, dll_path=None, threads=0, max_seq=DEFAULT_MAX_SEQ):
        self.dll_path = os.path.abspath(dll_path or os.path.join(os.path.dirname(__file__), "temaq_engine.dll"))
        self.model_file = os.path.abspath(model_file)
        if not os.path.exists(self.dll_path):
            raise FileNotFoundError(self.dll_path)
        if not os.path.exists(self.model_file):
            raise FileNotFoundError(self.model_file)
        if threads and threads > 0:
            os.environ["TEMAQ_THREADS"] = str(threads)
        os.environ["TEMAQ_MAX_SEQ"] = str(max_seq)
        self.lib = ctypes.CDLL(self.dll_path)
        self.lib.temaq_load.argtypes = [ctypes.c_char_p]
        self.lib.temaq_load.restype = ctypes.c_void_p
        self.lib.temaq_free.argtypes = [ctypes.c_void_p]
        self.lib.temaq_reset.argtypes = [ctypes.c_void_p]
        self.lib.temaq_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        self.lib.temaq_step.restype = ctypes.POINTER(ctypes.c_float)
        self.lib.temaq_vocab.argtypes = [ctypes.c_void_p]
        self.lib.temaq_vocab.restype = ctypes.c_int
        self.lib.temaq_hidden.argtypes = [ctypes.c_void_p]
        self.lib.temaq_hidden.restype = ctypes.c_int
        self.lib.temaq_set_max_seq.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.temaq_set_max_seq.restype = ctypes.c_int
        self.lib.temaq_recommended_threads.restype = ctypes.c_int
        self.lib.temaq_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.temaq_set_moe_scale.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self.lib.temaq_set_domain_tau.argtypes = [ctypes.c_void_p, ctypes.c_float]
        self.ptr = self.lib.temaq_load(self.model_file.encode("utf-8"))
        if not self.ptr:
            raise RuntimeError("temaq_load failed")
        n = int(threads) if threads and threads > 0 else self.lib.temaq_recommended_threads()
        self.lib.temaq_set_threads(self.ptr, n)
        self.threads = n
        tau = 1.0
        try:
            cfg_path = os.path.join(os.path.dirname(self.model_file), "config.json")
            tau = float(json.load(open(cfg_path, encoding="utf-8")).get("moe_domain_tau", 1.0))
        except Exception:
            pass
        self.domain_tau = tau
        if tau != 1.0:
            self.set_domain_tau(tau)
        self.vocab = self.lib.temaq_vocab(self.ptr)
        self.hidden = self.lib.temaq_hidden(self.ptr)
        self.max_seq = self.lib.temaq_set_max_seq(self.ptr, int(max_seq))

    def reset(self):
        self.lib.temaq_reset(self.ptr)

    def set_moe_scale(self, scale):
        """Override the per-layer MoE output scale (for quality experiments)."""
        self.lib.temaq_set_moe_scale(self.ptr, float(scale))

    def set_domain_tau(self, tau):
        """Sharpen (tau < 1) or soften (tau > 1) the per-token domain softmax."""
        self.lib.temaq_set_domain_tau(self.ptr, float(tau))

    def step(self, token, pos, want_logits=True, copy=True):
        p = self.lib.temaq_step(self.ptr, int(token), int(pos), 1 if want_logits else 0)
        if not p:
            if not want_logits:
                return None  # logits were not requested for this step
            raise RuntimeError(
                f"engine step failed at pos={pos} (max_seq={self.max_seq}); "
                "the context window was exceeded")
        a = np.ctypeslib.as_array(p, shape=(self.vocab,))
        # the buffer is reused by the next step; copy=True hands out a private
        # array, copy=False is for tight generate loops that consume at once
        return a.copy() if copy else a

    def close(self):
        if getattr(self, "ptr", None):
            self.lib.temaq_free(self.ptr)
            self.ptr = None

    def __del__(self):
        self.close()


def _softmax(x):
    x = x - np.max(x)
    e = np.exp(x)
    return e / np.sum(e)


def sample(logits, temperature=0.7, top_p=0.9, top_k=0, repetition_penalty=1.0, seen=None):
    if logits is None:
        raise RuntimeError("no logits available (context window exhausted?)")
    if temperature is None or temperature <= 0:
        return int(np.argmax(logits))
    x = logits if logits.dtype == np.float32 else logits.astype(np.float32)
    if repetition_penalty and repetition_penalty != 1.0 and seen:
        idx = np.fromiter((int(v) for v in set(seen) if 0 <= v < x.shape[0]), dtype=np.int64)
        if idx.size:
            vals = x[idx]
            x[idx] = np.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
    # candidate pre-filter: partition once on raw logits, then softmax only
    # over the candidates (the full-vocab exp/cumsum dominates otherwise)
    cand_n = 128 if not (top_k and 0 < top_k) else min(int(top_k), 512)
    part = np.argpartition(x, -cand_n)[-cand_n:]
    q = x[part].astype(np.float32)
    q /= float(temperature)
    q -= q.max()
    q = np.exp(q)
    q /= q.sum()
    if top_p and 0 < top_p < 1.0:
        order = np.argsort(q)[::-1]
        csum = np.cumsum(q[order])
        keep = csum <= top_p
        if not keep.any():
            keep[0] = True
        else:
            keep[np.searchsorted(csum, top_p)] = True
        picked = order[keep]
    else:
        picked = np.arange(q.shape[0], dtype=np.int64)
    w = q[picked]
    w /= w.sum()
    # picked indexes the candidate array; map back to token ids
    return int(part[picked[np.searchsorted(np.cumsum(w), np.random.random() * w[-1], side="right")]])


class ChatModel:
    """Tokenizer + engine.  Keeps the native KV cache for one conversation."""

    def __init__(self, model_dir, engine=None, threads=0, max_seq=DEFAULT_MAX_SEQ, thinking=True):
        from transformers import AutoTokenizer
        self.model_dir = os.path.abspath(model_dir)
        self.tok = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)
        self.engine = engine or Engine(os.path.join(self.model_dir, "model.safetensors"),
                                       threads=threads, max_seq=max_seq)
        self.max_seq = self.engine.max_seq
        self.thinking = thinking
        self.eos = self.tok.eos_token_id
        # <|im_end|> and the end-of-turn marker always end a turn.
        self.stop_turn = {124900, 124895}
        # " response" closes a thinking block.  In direct-answer mode it is a
        # spurious repeat of the prompt suffix and must stop the turn; in
        # thinking mode it is the separator between reasoning and answer.
        self.stop_direct = set(self.stop_turn) | {124902}
        if isinstance(self.eos, int):
            self.stop_turn.add(self.eos)
            self.stop_direct.add(self.eos)
        elif self.eos:
            self.stop_turn.update(self.eos)
            self.stop_direct.update(self.eos)
        # Default for low-level generate() calls: direct-answer behaviour.
        self.eos_ids = set(self.stop_direct)

    def encode_chat(self, messages, thinking=None):
        thinking = self.thinking if thinking is None else thinking
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=bool(thinking))
        return self.tok(text, return_tensors=None, add_special_tokens=False).input_ids

    def encode_text(self, prompt):
        return self.tok(prompt, return_tensors=None, add_special_tokens=True).input_ids

    def _prefill(self, ids):
        if len(ids) >= self.max_seq:
            raise ValueError(
                f"prompt has {len(ids)} tokens; context window is {self.max_seq}. "
                "Shorten the prompt/history or raise --max-seq.")
        self.engine.reset()
        logits = None
        for i, t in enumerate(ids):
            logits = self.engine.step(t, i, want_logits=(i == len(ids) - 1))
        return logits

    def generate(self, ids, max_new_tokens=DEFAULT_MAX_NEW, temperature=0.7, top_p=0.9, top_k=0,
                 repetition_penalty=1.05, stream=False, stop_ids=None):
        if stream:
            return self._generate_stream(ids, max_new_tokens, temperature, top_p, top_k,
                                         repetition_penalty, stop_ids)
        stop_ids = self.eos_ids if stop_ids is None else set(stop_ids)
        logits = self._prefill(ids)
        out = []
        pos = len(ids)
        limit = min(max_new_tokens, self.max_seq - pos)
        for _ in range(max(0, limit)):
            nxt = sample(logits, temperature, top_p, top_k, repetition_penalty, ids + out)
            if nxt in stop_ids:
                break
            out.append(nxt)
            if len(out) >= limit:
                break
            logits = self.engine.step(nxt, pos, want_logits=True, copy=False)
            pos += 1
        return out

    def _generate_stream(self, ids, max_new_tokens, temperature, top_p, top_k,
                         repetition_penalty, stop_ids=None):
        stop_ids = self.eos_ids if stop_ids is None else set(stop_ids)
        logits = self._prefill(ids)
        out = []
        pos = len(ids)
        limit = min(max_new_tokens, self.max_seq - pos)
        for _ in range(max(0, limit)):
            nxt = sample(logits, temperature, top_p, top_k, repetition_penalty, ids + out)
            if nxt in stop_ids:
                break
            out.append(nxt)
            yield nxt
            if len(out) >= limit:
                break
            logits = self.engine.step(nxt, pos, want_logits=True, copy=False)
            pos += 1

    def decode(self, ids):
        ids = [i for i in ids if i not in (124901, 124902)]
        return self.tok.decode(ids, skip_special_tokens=True)

    def split_thinking(self, ids):
        """Return (reasoning, answer) from a thinking-mode token sequence."""
        ids = list(ids)
        if 124902 in ids:
            i = ids.index(124902)
            think, ans = ids[:i], ids[i + 1:]
        else:
            think, ans = [], ids
        think = [i for i in think if i != 124901]
        return (self.tok.decode(think, skip_special_tokens=True).strip(),
                self.tok.decode(ans, skip_special_tokens=True).strip())

    def extract_answer(self, ids, thinking=None):
        thinking = self.thinking if thinking is None else thinking
        if thinking:
            return self.split_thinking(ids)[1]
        return self.decode(ids).strip()

    def chat_full(self, messages, thinking=None, **kw):
        thinking = self.thinking if thinking is None else thinking
        ids = self.encode_chat(messages, thinking=thinking)
        kw.setdefault("stop_ids", self.stop_turn if thinking else self.stop_direct)
        kw.setdefault("max_new_tokens", DEFAULT_MAX_NEW)
        out = self.generate(ids, **kw)
        if thinking:
            reasoning, answer = self.split_thinking(out)
        else:
            reasoning, answer = "", self.decode(out).strip()
        return {"text": answer, "reasoning": reasoning,
                "prompt_ids": ids, "out_ids": out}

    def chat(self, messages, thinking=None, **kw):
        r = self.chat_full(messages, thinking=thinking, **kw)
        return r["text"], r["prompt_ids"], r["out_ids"]

    def stream_events(self, messages, thinking=None, **kw):
        """Yield (kind, delta); kind is 'reasoning' or 'content'.

        In thinking mode the reasoning is streamed until the model closes the
        block with " response".  If the separator never arrives, everything
        generated is surfaced as content so the answer is never empty.
        """
        thinking = self.thinking if thinking is None else thinking
        ids = self.encode_chat(messages, thinking=thinking)
        kw.setdefault("stop_ids", self.stop_turn if thinking else self.stop_direct)
        kw.setdefault("max_new_tokens", DEFAULT_MAX_NEW)
        out, prev, rprev = [], "", ""
        in_reason = bool(thinking)
        for nxt in self.generate(ids, stream=True, **kw):
            out.append(nxt)
            if in_reason:
                if nxt == 124902:
                    in_reason = False
                    out, prev, rprev = [], "", ""
                    continue
                rt = self.tok.decode([i for i in out if i != 124901], skip_special_tokens=True)
                d = rt[len(rprev):] if rt.startswith(rprev) else rt
                rprev = rt
                if d:
                    yield ("reasoning", d)
                continue
            text = self.tok.decode(out, skip_special_tokens=True)
            delta = text[len(prev):] if text.startswith(prev) else text
            prev = text
            if delta:
                yield ("content", delta)
        if thinking and in_reason and out:
            # the model never closed the thinking block: surface the rest as
            # the answer instead of dropping it
            full = self.tok.decode([i for i in out if i != 124901], skip_special_tokens=True)
            tail = full[len(rprev):] if full.startswith(rprev) else full
            if tail.strip():
                yield ("content", tail.strip())

    def stream_chat(self, messages, thinking=None, **kw):
        thinking = self.thinking if thinking is None else thinking
        for kind, delta in self.stream_events(messages, thinking=thinking, **kw):
            if kind == "content" and delta:
                yield delta, None


def find_model_file(model_dir):
    p = os.path.join(model_dir, "model.safetensors")
    if os.path.exists(p):
        return p
    raise FileNotFoundError(p)
