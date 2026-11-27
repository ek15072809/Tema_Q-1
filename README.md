# Tema_Q-1 tools

A set of tools for the Tema_Q-1 architecture: int4 quantization, CPU/GPU inference, chat, and an OpenAI-compatible API server.

Models:

- [LFM3-Surogate3.7-Merged-8B-A2B](https://huggingface.co/ek15072809/LFM3-Surogate3.7-Merged-8B-A2B)
- [LFM3-Surogate3.7-Merged-8B-A2B-4bit](https://huggingface.co/ek15072809/LFM3-Surogate3.7-Merged-8B-A2B-4bit)

## Requirements

- Windows 10/11 x64
- Python 3.10 or later
- `pip install -r requirements.txt`
- Building the CPU engine requires `g++` (MinGW-w64). On this machine, `C:\w64devkit\bin\g++.exe` is used.
- A CPU that supports AVX2 / F16C / OpenMP
- Guideline for 4-bit inference: 16 GB RAM, at least 5 GB free disk space

## Build

```powershell
python build_engine.py
```

`temaq_engine.dll` will be generated. You can specify the compiler with the `CXX` environment variable.

## Quantization

```powershell
python quantize_temaq.py --src ..\huggingface-f16 --dst ..\huggingface-4bit
```

- Symmetric group-wise int4 (group 64)
- Two values per byte, lower nibble first, +8 bias
- `w = (nibble - 8) * scale`
- Embeddings, norm, depthwise conv, and router remain F16
- Output is a single `model.safetensors` and `quantization_info.json`

## Chat (with CoT)

```powershell
python infer.py chat --model ..\huggingface-4bit --threads 12 --show-thinking
```

- `thinking=True` by default. The model generates internal reasoning in ` thinking ... `, followed by the final answer.
- With `--show-thinking`, the internal reasoning is displayed enclosed in `<think>` to `</think>`. Without it, only the final answer is displayed.
- `/reset` clears the history, and `/exit` exits.
- Characters that cannot be displayed in the console encoding (such as emoji) are automatically removed when displayed.
- Normally, no system prompt is added. Use `--system` only when you want to add one.

### Direct answer (JSON / for agents)

```powershell
python infer.py chat --model ..\huggingface-4bit --threads 12 --no-thinking
```

`--no-thinking` applies the chat template with `enable_thinking=False` and treats `` as a stop token. Use this when you want structured output without reasoning, such as JSON output or tool calls. Because this model's long CoT for agents may not reach `</think>`, direct answers are recommended for JSON tasks.

## Single-shot generation

```powershell
python infer.py generate --model ..\huggingface-4bit `
  --prompt "Write a Python function that returns the n-th Fibonacci number." `
  --max-new-tokens 2560 --temperature 0.1 --show-thinking
```

Without `--show-thinking`, only the final answer is displayed. `--no-thinking` can also be specified.

## OpenAI-compatible server

```powershell
python infer.py serve --model ..\huggingface-4bit --host 127.0.0.1 --port 8000 --threads 12
```

Supported endpoints:

- `GET /v1/models`
- `POST /v1/chat/completions` (supports SSE with `stream: true`)
- `POST /v1/completions`
- `GET /health`

### `POST /v1/chat/completions` (non-stream)

```powershell
curl.exe http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"Tema_Q-1\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":128}'
```

The default is `enable_thinking: true`. The final answer is in `choices[0].message.content`, and the internal reasoning is in `choices[0].message.reasoning_content` and `choices[0].message.thinking`.

If you want to receive JSON directly:

```json
{
  "model": "Tema_Q-1",
  "messages": [{"role": "user", "content": "Return a JSON object with keys a and b."}],
  "max_tokens": 2560,
  "enable_thinking": false
}
```

### Stream (SSE)

```powershell
curl.exe -N http://127.0.0.1:8000/v1/chat/completions `
  -H "Content-Type: application/json" `
  -d '{\"model\":\"Tema_Q-1\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":128,\"stream\":true}'
```

It can also be used from the OpenAI Python SDK with `base_url="http://127.0.0.1:8000/v1"`.

## GPU

```powershell
# Dequantize int4 on GPU (approximately 16 GB VRAM)
python infer.py serve --device cuda --model ..\huggingface-4bit --max-seq 4096

# Use f16 directly
python infer.py serve --device cuda --f16-model ..\huggingface-f16 --model ..\huggingface-f16
```

The GPU path is unverified because there is no CUDA environment on my PC. GPU streaming uses `transformers`' `TextIteratorStreamer`.

## How inference works

- The safetensors file is mmap'ed, and int4 GEMV is executed with AVX2/F16C and OpenMP.
- The KV cache is kept per layer. During prefill, lm_head is computed only for the last token.
- 4-bit embeddings remain F16.
- The default context length is 4096. It can be changed with `--max-seq`.
- The MoE router input is 1.3 RMS, and the expert input is 0.37 RMS. The top-8 raw outputs are summed, then the domain-specific channel gain `moe.gain` [5, 2048] is blended by domain mixture and multiplied by the domain-weighted scale (5-domain junction / junction mode 2). The gain, classifier, scale, and τ are baked into the model file.
- Runtime scale override is possible with `ChatModel.engine.set_moe_scale(x)`, and domain temperature with `set_domain_tau(t)` (experimental). Normally these are unnecessary.
- The GEMV kernel uses a VPMADDWD-based int4×int16 quantized activation scheme. Allocations in the token loop are eliminated by preallocation.
- The chat / generation CLI uses streaming output by default (disable with `--no-stream`). The defaults for context and maximum generated tokens are 4096 (`--max-seq` / `--max-new-tokens`).

## License

The code is MIT (`LICENSE`). The weights license follows that of the models before merging.