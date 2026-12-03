"""Load the pinned Inkling text GGUF into Transformers for GEAR? experiments."""
import argparse
import hashlib
import os
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch
from accelerate.hooks import AlignDevicesHook, add_hook_to_module
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopForCausalLM, Inkling2LoopTextConfig,
)

SHA = "b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1"
TOKENIZER_REPO = "unsloth/Inkling-2-Mini"
TOKENIZER_REV = "78ac8edb76a2b7379a97067be7f1c4ac86d11c99"

ROOT = {
    "model.embed_tokens.weight": "token_embd.weight",
    "model.embed_tokens.embed_norm.weight": "token_embd_norm.weight",
    "model.norm.weight": "output_norm.weight",
    "model.final_input.query": "output_res_query.weight",
    "lm_head.weight": "output.weight",
}
LAYER = {
    "attention_input.query": "attn_res_query",
    "mlp_input.query": "ffn_res_query",
    "input_layernorm.weight": "attn_norm",
    "post_attention_layernorm.weight": "ffn_norm",
    "self_attn.q_proj.norm.scale": "attn_q_clip",
    "self_attn.o_proj.linear.weight": "attn_output",
    "self_attn.o_proj.gate_proj.weight": "attn_gate",
    "self_attn.sink_proj.weight": "attn_sink_proj",
    "self_attn.relative_position_bias.proj": "attn_rel_bias",
    "self_attn.relative_position_bias.linear.weight": "attn_rel",
    "self_attn.relative_position_bias.norm.scale": "attn_rel_clip",
    "mlp.gate.weight": "ffn_gate_inp",
    "mlp.experts.gate_up_proj": "ffn_gate_up_exps",
    "mlp.experts.down_proj": "ffn_down_exps",
    "post_attention_convolution.conv1d.weight": "attn_post_conv",
    "post_mlp_convolution.conv1d.weight": "ffn_post_conv",
}
for qkv in "qkv":
    LAYER[f"self_attn.{qkv}_proj.linear.weight"] = f"attn_{qkv}"
    LAYER[f"{qkv}_input_layernorm.weight"] = f"attn_{qkv}_inp_norm"
for kv in "kv":
    for suffix in ("conv1d.weight", "static_weight"):
        LAYER[f"self_attn.{kv}_proj.sconv.{suffix}"] = f"attn_{kv}_conv"
    LAYER[f"self_attn.{kv}_proj.sconv.weight_proj.weight"] = f"attn_{kv}_conv_proj"
for stream in ("q", "k", "v", "mlp"):
    source = "ffn" if stream == "mlp" else stream
    for target, component in (("down_proj", "down"), ("message_gate_proj", "gain"), ("forget_gate_proj", "forget")):
        LAYER[f"{stream}_message_gate.{target}.weight"] = f"loop_{source}_ctrl_{component}"


def sources(key):
    if key in ROOT:
        return [ROOT[key]]
    if key == "model.message_input.query":
        return [f"blk.{i}.loop_msg_query.weight" for i in range(6, 18)]
    _, _, layer, part = key.split(".", 3)
    prefix = f"blk.{layer}."
    if part == "mlp.gate.e_score_correction_bias":
        return [prefix + "exp_probs_b.bias"]
    name = prefix + LAYER[part]
    names = [name + ".weight"]
    if part.startswith("mlp.experts.") and int(layer) < 20:
        names.append(name + ".scale")
    return names


def check_digest(path):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != SHA:
        raise ValueError(f"{path}: unexpected SHA256 {actual}, expected {SHA}")


def skeleton():
    with torch.device("meta"):
        return Inkling2LoopForCausalLM(Inkling2LoopTextConfig())


def decoded(tensor, raw):
    return gguf.dequantize(raw, tensor.tensor_type)


def chunks(key, tensors, shape):
    """Yield slices in HF layout, bounding transient dequantization memory."""
    main = tensors[0]
    if key == "model.message_input.query":
        for i, t in enumerate(tensors):
            yield i, decoded(t, t.data)
    elif ".experts." in key:
        scales = tensors[1].data if len(tensors) == 2 else np.ones(shape[0], dtype=np.float32)
        if scales.shape != (shape[0],):
            raise ValueError(f"{key}: bad per-expert scales")
        for i, scale in enumerate(scales):
            yield i, decoded(main, main.data[i]) * float(scale)
    elif key.endswith("relative_position_bias.proj"):
        yield Ellipsis, decoded(main, main.data).T
    elif key.endswith("static_weight"):
        yield Ellipsis, decoded(main, main.data).T[::-1]
    elif key.endswith("conv1d.weight"):
        yield Ellipsis, decoded(main, main.data)[:, None, :]
    elif len(shape) == 1:
        yield Ellipsis, decoded(main, main.data)
    else:
        for i in range(0, shape[0], 256):
            rows = slice(i, min(i + 256, shape[0]))
            yield rows, decoded(main, main.data[rows])


def target_dtype(key):
    strict = Inkling2LoopForCausalLM._keep_in_fp32_modules_strict
    return np.float32 if any(p in key for p in strict) else np.float16


def prepare(path, cache, inspect=False):
    check_digest(path)
    if not hasattr(gguf.GGMLQuantizationType, "Q2_0"):
        raise RuntimeError("Install the pinned gguf dependency in requirements.txt")
    reader = gguf.GGUFReader(path)
    by_name = {t.name: t for t in reader.tensors}
    model = skeleton()
    state = model.state_dict()
    used = {name for key in state for name in sources(key)}
    if used != set(by_name):
        raise ValueError(f"GGUF mapping mismatch: {used.symmetric_difference(by_name.keys())}")
    cache = cache / ("inkling-v1-" + SHA[:12])
    if not inspect:
        cache.mkdir(parents=True, exist_ok=True)
    total = 0
    for key, param in state.items():
        dtype = target_dtype(key)
        total += param.numel() * np.dtype(dtype).itemsize
        dest = cache / (key + ".npy")
        tensors = [by_name[n] for n in sources(key)]
        if dest.exists() and not inspect:
            a = np.load(dest, mmap_mode="r")
            if a.shape != tuple(param.shape) or a.dtype != dtype:
                raise ValueError(f"Invalid cached tensor {dest}")
            continue
        iterator = chunks(key, tensors, tuple(param.shape))
        if inspect:
            # Exercise each layout and decoder, including each physical layer.
            index, data = next(iterator)
            expected = np.broadcast_to(np.uint8(0), tuple(param.shape))[index].shape
            if data.shape != expected or not np.isfinite(data).all():
                raise ValueError(f"{key}: decoded {data.shape}, expected {expected}")
            continue
        fd, tmp = tempfile.mkstemp(dir=cache, suffix=".partial")
        os.close(fd)
        try:
            a = np.lib.format.open_memmap(tmp, mode="w+", dtype=dtype, shape=tuple(param.shape))
            for index, data in iterator:
                if a[index].shape != data.shape:
                    raise ValueError(f"{key}: decoded {data.shape}, expected {a[index].shape}")
                a[index] = data
                if not np.isfinite(a[index]).all():
                    raise ValueError(f"{key}: nonfinite decoded weight")
            a.flush()
            del a
            os.replace(tmp, dest)
        finally:
            Path(tmp).unlink(missing_ok=True)
        if ".experts." in key:
            print("Decoded", key, flush=True)
    print(f"{len(by_name)} GGUF tensors mapped; decoded weights {total / 2**30:.2f} GiB", flush=True)
    return cache


def load(path, cache, device_map="auto"):
    cache = prepare(path, cache)
    model = skeleton()
    primary = torch.device("cpu" if device_map == "cpu" else "cuda:0")
    devices = [primary] * len(model.model.layers)
    if primary.type == "cuda":
        # Place whole layers, reserving room for calibration, logits and backward.
        # Leave overflow layers backed by the CPU file mapping.
        budgets = [max(0, torch.cuda.mem_get_info(i)[0] - 4 * 2**30)
                   for i in range(min(torch.cuda.device_count(), 2))]
        budgets[0] -= 2 * 2**30  # embeddings and LM head
        for i, layer in enumerate(model.model.layers):
            size = sum(t.numel() * np.dtype(target_dtype(k)).itemsize for k, t in layer.state_dict().items())
            gpu = max(range(len(budgets)), key=budgets.__getitem__)
            if budgets[gpu] >= size:
                devices[i] = torch.device("cuda", gpu)
                budgets[gpu] -= size
            else:
                devices[i] = torch.device("cpu")
    for key in model.state_dict():
        device = devices[int(key.split(".")[2])] if key.startswith("model.layers.") else primary
        data = np.load(cache / (key + ".npy"), mmap_mode="c")
        t = torch.from_numpy(data).to(device)
        prefix, attr = key.rsplit(".", 1)
        module = model.get_submodule(prefix)
        if attr in module._parameters:
            setattr(module, attr, torch.nn.Parameter(t, requires_grad=False))
        else:
            setattr(module, attr, t)
    for layer, device in zip(model.model.layers, devices):
        if device != primary:
            add_hook_to_module(layer, AlignDevicesHook(execution_device=device, io_same_device=True))
    model.gear2_layer_devices = list(map(str, devices))
    print("Physical layer devices", model.gear2_layer_devices, flush=True)
    return model.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("file", type=Path)
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache/gear2")
    p.add_argument("--inspect", action="store_true", help="validate digest, mapping and decode samples without writing cache")
    args = p.parse_args()
    prepare(args.file, args.cache, args.inspect)
