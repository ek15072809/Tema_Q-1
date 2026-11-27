#!/usr/bin/env python3
"""Quantize a TEMAQ f16 model to the TEMAQ int4 format.

The output is a single safetensors file with symmetric group-wise int4
weights.  Every quantized matrix has a `.qweight` U8 tensor (two signed
nibbles per byte, stored with +8 bias) and a `.scales` F16 tensor.  Norms,
the token embedding, the depthwise convolution and the router stay F16.

Usage:
    python quantize_temaq.py --src ../huggingface-f16 --dst ../huggingface-4bit
"""
import argparse, json, os, shutil, struct
import numpy as np
import torch

GROUP = 64
BITS = 4


def parse_header(path):
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        hdr = json.loads(f.read(n).decode("utf-8"))
    return hdr, 8 + n


def read_tensor_rows(path, base, info, r0, r1):
    """Read rows [r0, r1) of an F16 safetensors tensor without loading it all."""
    shape = info["shape"]
    row_elems = int(np.prod(shape[1:]))
    start = info["data_offsets"][0] + r0 * row_elems * 2
    n = (r1 - r0) * row_elems * 2
    with open(path, "rb") as f:
        f.seek(base + start)
        buf = f.read(n)
    arr = np.frombuffer(buf, dtype=np.uint16).copy()
    return torch.from_numpy(arr).view(torch.float16).reshape([r1 - r0] + shape[1:])


def should_quantize(name, shape):
    if len(shape) < 2 or shape[-1] % GROUP != 0:
        return False
    if name in ("model.embed_tokens.weight",):
        return False
    if name.endswith("conv.conv.weight") or "norm" in name:
        return False
    if ".moe." in name:
        return name.endswith(".gate_up") or name.endswith(".down")
    return name.endswith((".weight",)) and any(
        k in name for k in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
                            "feed_forward.", "conv.in_proj", "conv.out_proj"))


def quantize(x, group=GROUP):
    """x: [..., in] float16.  Returns packed uint8 and f16 scales."""
    shape = list(x.shape)
    in_dim = shape[-1]
    rows = int(np.prod(shape[:-1]))
    xf = x.float().reshape(rows, in_dim)
    xg = xf.reshape(rows, in_dim // group, group)
    scale = xg.abs().amax(-1, keepdim=True).clamp_min(1e-8) / 7.0
    q = torch.round(xg / scale).clamp(-8, 7).to(torch.int8)
    qu = (q + 8).to(torch.uint8)
    packed = (qu[..., 0::2] | (qu[..., 1::2] << 4)).reshape(rows, in_dim // 2)
    scales = scale.squeeze(-1).to(torch.float16).reshape(*shape[:-1], in_dim // group)
    return packed.reshape(*shape[:-1], in_dim // 2), scales


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--group", type=int, default=GROUP)
    args = ap.parse_args()
    src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
    os.makedirs(dst, exist_ok=True)
    group = args.group

    idx_path = os.path.join(src, "model.safetensors.index.json")
    with open(idx_path, encoding="utf-8") as f:
        index = json.load(f)
    weight_map = index["weight_map"]
    shards = sorted(set(weight_map.values()))
    shard_headers = {s: parse_header(os.path.join(src, s)) for s in shards}

    entries = []  # (out_name, shape, dtype, source_shard, source_info or None, packed)
    total = 0
    for s in shards:
        hdr, base = shard_headers[s]
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            shape = info["shape"]
            if should_quantize(name, shape):
                rows = int(np.prod(shape[:-1]))
                in_dim = shape[-1]
                entries.append((name + ".qweight", list(shape[:-1]) + [in_dim // 2], "U8", s, info, "q"))
                entries.append((name + ".scales", list(shape[:-1]) + [in_dim // group], "F16", s, info, "s"))
            else:
                entries.append((name, shape, "F16", s, info, "f"))

    for _, shape, dt, _, _, _ in entries:
        total += int(np.prod(shape)) * (1 if dt == "U8" else 2)
    meta = {}
    off = 0
    for name, shape, dt, _, _, _ in entries:
        n = int(np.prod(shape)) * (1 if dt == "U8" else 2)
        meta[name] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + n]}
        off += n
    hdr = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad = (8 - (8 + len(hdr)) % 8) % 8
    hdr += b" " * pad

    out_path = os.path.join(dst, "model.safetensors")
    stats = []
    with open(out_path, "wb") as out:
        out.write(struct.pack("<Q", len(hdr)))
        out.write(hdr)
        for name, shape, dt, s, info, kind in entries:
            if kind == "s":
                continue  # written together with the preceding .qweight
            path = os.path.join(src, s)
            _, base = shard_headers[s]
            if kind == "f":
                start, end = info["data_offsets"]
                with open(path, "rb") as f:
                    f.seek(base + start)
                    left = end - start
                    while left:
                        buf = f.read(min(left, 8 << 20))
                        if not buf:
                            raise IOError("short read")
                        out.write(buf)
                        left -= len(buf)
                continue

            in_dim = shape[-1] * 2
            rows = int(info["shape"][0])
            row_elems = int(np.prod(info["shape"][1:]))
            chunk_rows = max(1, min(rows, 4_000_000 // max(row_elems, 1)))
            sc_parts = []
            first = None
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                t = read_tensor_rows(path, base, info, r0, r1)
                q, sc = quantize(t, group)
                out.write(q.numpy().tobytes())
                sc_parts.append(sc.numpy().tobytes())
                if first is None:
                    first = (t, q, sc)
            for b in sc_parts:
                out.write(b)
            t, q, sc = first
            qr = q.reshape(-1, in_dim // 2)
            scr = sc.reshape(-1, in_dim // group)
            tr = t.reshape(-1, in_dim)
            nr = min(qr.shape[0], 8)
            qu = qr[:nr].to(torch.uint8)
            lo = (qu & 0xF).to(torch.int16) - 8
            hi = (qu >> 4).to(torch.int16) - 8
            vals = torch.stack([lo, hi], dim=-1).reshape(nr, in_dim).float()
            groups = in_dim // group
            deq = (vals.reshape(nr, groups, group) *
                   scr[:nr].float().unsqueeze(-1)).reshape(nr, in_dim)
            tf = tr[:nr].float()
            err = deq - tf
            stats.append((name[:-7], float(err.pow(2).mean().sqrt()), float(tf.pow(2).mean().sqrt())))
            if len(stats) % 10 == 0:
                print(f"  {name}", flush=True)
    print("wrote", out_path, f"{total/1e9:.2f} GB")

    # config, tokenizer and custom code
    cfg = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    cfg["quantization_config"] = {
        "quant_method": "temaq_int4", "bits": BITS, "group_size": group,
        "packed_dtype": "U8", "scale_dtype": "F16", "bias": 8,
        "description": "Symmetric group-wise int4; two nibbles per byte; q=(nibble-8)*scale.",
    }
    with open(os.path.join(dst, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    for name in ["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "chat_template.jinja", "generation_config.json", ".gitattributes"]:
        p = os.path.join(src, name)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(dst, name))
    for name in ["configuration_lfm3.py", "lfm3_conv.py", "modeling_lfm3.py", "modeling_temaq.py"]:
        p = os.path.join(src, name)
        if os.path.exists(p):
            shutil.copy2(p, os.path.join(dst, name))
    with open(os.path.join(dst, "quantization_info.json"), "w", encoding="utf-8") as f:
        json.dump({
            "format": "temaq_int4_v1", "bits": BITS, "group_size": group,
            "packing": "low nibble = first value, high nibble = second, both +8 biased",
            "dequant": "w = (nibble - 8) * scale",
            "stats": sorted(stats, key=lambda x: x[1], reverse=True)[:20],
        }, f, ensure_ascii=False, indent=1)
    print("mean relative RMS error", float(np.mean([e / max(r, 1e-8) for _, e, r in stats])))


if __name__ == "__main__":
    main()
