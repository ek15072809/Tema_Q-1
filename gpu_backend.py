"""Optional CUDA backend for the int4 model.

The CPU engine is the primary path.  On a machine with enough VRAM this module
streams the 4-bit safetensors file, dequantizes one tensor at a time, and loads
the result into the custom TemaqForCausalLM on the GPU.  The f16 model can also
be used directly with transformers (see infer.py --f16-model).
"""
import json, os, threading
import torch


def dequantize_qweight(q, scales, group):
    """q: uint8 [..., in/2], scales: f16 [..., in/group] -> f16 [..., in]."""
    in_dim = q.shape[-1] * 2
    out_shape = list(q.shape[:-1]) + [in_dim]
    qf = q.reshape(-1, q.shape[-1])
    sf = scales.reshape(-1, scales.shape[-1])
    out = torch.empty(out_shape, dtype=torch.float16)
    of = out.reshape(-1, in_dim)
    rows = qf.shape[0]
    chunk = max(1, min(rows, 2_000_000 // max(qf.shape[-1], 1)))
    for r in range(0, rows, chunk):
        c = min(chunk, rows - r)
        qq = qf[r:r + c]
        lo = (qq & 0x0F).to(torch.int16) - 8
        hi = (qq >> 4).to(torch.int16) - 8
        vals = torch.stack([lo, hi], dim=-1).reshape(c, in_dim).float()
        w = (vals.reshape(c, sf.shape[-1], group) *
             sf[r:r + c].float().unsqueeze(-1)).reshape(c, in_dim)
        of[r:r + c] = w.half()
    return out


class GPU4BitBackend:
    def __init__(self, model_dir, max_seq=2048, dtype=torch.float16):
        from safetensors import safe_open
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        try:
            from accelerate import init_empty_weights
        except Exception:
            init_empty_weights = None

        self.torch = torch
        self.model_dir = os.path.abspath(model_dir)
        self.max_seq = max_seq
        self.tok = AutoTokenizer.from_pretrained(self.model_dir, trust_remote_code=True)
        config = AutoConfig.from_pretrained(self.model_dir, trust_remote_code=True)
        config._attn_implementation = "eager"
        cls = get_class_from_dynamic_module("modeling_temaq.TemaqForCausalLM", self.model_dir)

        if init_empty_weights is not None:
            with init_empty_weights():
                model = cls(config)
        else:
            with torch.device("meta"):
                model = cls(config)

        path = os.path.join(self.model_dir, "model.safetensors")
        state = {}
        with safe_open(path, framework="pt", device="cpu") as f:
            keys = list(f.keys())
            for k in keys:
                if k.endswith(".scales"):
                    continue
                if k.endswith(".qweight"):
                    base = k[:-len(".qweight")]
                    q = f.get_tensor(k)
                    s = f.get_tensor(base + ".scales")
                    group = (q.shape[-1] * 2) // s.shape[-1]
                    w = dequantize_qweight(q, s, group).to("cuda")
                    state[base] = w
                else:
                    state[k] = f.get_tensor(k).to("cuda")
        missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
        del state
        torch.cuda.empty_cache()

        # non-persistent rotary buffers are not in the checkpoint
        Rotary = get_class_from_dynamic_module("modeling_lfm3.Lfm3RotaryEmbedding", self.model_dir)
        model.model.rotary_emb = Rotary(config=config).to("cuda")
        if getattr(config, "tie_word_embeddings", False):
            model.lm_head.weight = model.model.embed_tokens.weight
        model.eval()
        self.model = model
        self.missing = [m for m in missing if "rotary" not in m and "lm_head" not in m]
        self.unexpected = unexpected

    def _ids(self, messages, max_new_tokens, thinking=True):
        text = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=bool(thinking))
        ids = self.tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda")
        keep = max(1, self.max_seq - max_new_tokens)
        if ids.shape[1] > keep:
            ids = ids[:, -keep:]
        return ids

    def _eos_ids(self, thinking=True):
        ids = []
        if isinstance(self.tok.eos_token_id, int):
            ids.append(self.tok.eos_token_id)
        tokens = ["<|endoftext|>"] + ([] if thinking else [" response"])
        for t in tokens:
            i = self.tok.convert_tokens_to_ids(t)
            if isinstance(i, int) and i >= 0 and i not in ids:
                ids.append(i)
        return ids

    def _gen(self, ids, max_new_tokens, temperature, top_p, repetition_penalty,
             thinking=True, top_k=0):
        kw = dict(
            max_new_tokens=max_new_tokens, do_sample=temperature > 0,
            temperature=max(float(temperature), 1e-5), top_p=float(top_p),
            repetition_penalty=float(repetition_penalty or 1.0),
            eos_token_id=self._eos_ids(thinking),
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        if top_k and top_k > 0:
            kw["top_k"] = int(top_k)
        return self.model.generate(ids, **kw)

    def chat_full(self, messages, max_new_tokens=256, temperature=0.7, top_p=0.9,
                  thinking=True, **kw):
        ids = self._ids(messages, max_new_tokens, thinking=thinking)
        with torch.no_grad():
            out = self._gen(ids, max_new_tokens, temperature, top_p,
                            kw.get("repetition_penalty", 1.05), thinking=thinking,
                            top_k=kw.get("top_k", 0))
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

    def chat(self, messages, max_new_tokens=256, temperature=0.7, top_p=0.9, **kw):
        thinking = kw.pop("thinking", True)
        r = self.chat_full(messages, max_new_tokens=max_new_tokens,
                           temperature=temperature, top_p=top_p,
                           thinking=thinking, **kw)
        return r["text"], r["prompt_tokens"], r["completion_tokens"]

    def stream_chat(self, messages, max_new_tokens=256, temperature=0.7, top_p=0.9, **kw):
        from transformers import TextIteratorStreamer
        thinking = kw.get("thinking", True)
        ids = self._ids(messages, max_new_tokens, thinking=thinking)
        streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
        args = dict(
            input_ids=ids, max_new_tokens=max_new_tokens, do_sample=temperature > 0,
            temperature=max(float(temperature), 1e-5), top_p=float(top_p),
            repetition_penalty=float(kw.get("repetition_penalty", 1.05) or 1.0),
            eos_token_id=self._eos_ids(thinking),
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
            streamer=streamer)
        th = threading.Thread(target=self._gen_stream, args=(args,), daemon=True)
        th.start()
        for text in streamer:
            if text:
                yield text, None
        th.join(timeout=1.0)

    def _gen_stream(self, args):
        with torch.no_grad():
            self.model.generate(**args)
