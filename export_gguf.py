"""Export the frozen quantized Inkling experts and GEAR2 state as one GGUF v3."""
import argparse
import hashlib
import json
import os
import struct
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch

from inkling_gguf import SHA, check_digest


def records(reader, state):
    layers = state["layers"]
    threshold = float(state["metadata"]["threshold"])
    if not 0 < threshold <= 1 or len(layers) != 24:
        raise ValueError("Expected 24 Inkling layers and a valid threshold")
    by_name = {t.name: t for t in reader.tensors}
    selected = {}
    for i in range(24):
        layer = layers[f"model.layers.{i}.mlp"]
        keep = layer["keep"]
        if keep.dtype != torch.bool or keep.shape != (128,) or int(keep.sum()) != 64:
            raise ValueError(f"Expected full50 mask in layer {i}")
        selected[i] = np.flatnonzero(keep.numpy())
        mapping = np.full(128, -1, dtype=np.float32)
        mapping[selected[i]] = np.arange(64)
        prefix = f"blk.{i}."
        yield prefix + "gear2.map", mapping, 0, mapping.shape
        for key, shape in (("A", (32, 2304)), ("B", (2304, 32)), ("mean", (128, 2304)),
                           ("scale", (128, 128)), ("error", (128, 128))):
            a = layer[key].float().numpy()
            if key == "error":
                a = np.where(np.isposinf(a), np.float32(1e30), a)
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError(f"Bad {key} in layer {i}")
            yield prefix + "gear2." + key, np.ascontiguousarray(a), 0, shape[::-1]
        for original, key in (("ffn_gate_inp.weight", "router"), ("exp_probs_b.bias", "bias")):
            t = by_name[prefix + original]
            if int(t.tensor_type) != 0:
                raise ValueError(f"Expected F32 {t.name}")
            yield prefix + "gear2." + key, t.data, 0, tuple(t.shape)
    yield "gear2.threshold", np.array([threshold], dtype="<f4"), 0, (1,)
    for t in reader.tensors:
        shape = list(map(int, t.shape))
        data = t.data
        if t.name.startswith("blk."):
            _, idx, part = t.name.split(".", 2)
            if part in ("ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_gate_up_exps.weight",
                        "ffn_down_exps.weight", "ffn_gate_up_exps.scale", "ffn_down_exps.scale"):
                if shape[-1] != 128 or data.shape[0] != 128:
                    raise ValueError(t.name)
                shape[-1] = 64
                data = data[selected[int(idx)]]
        yield t.name, data, int(t.tensor_type), tuple(shape)


def export(source, checkpoint, output):
    if output.exists():
        raise FileExistsError(output)
    check_digest(source)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    reader = gguf.GGUFReader(source)
    # Copy the original metadata verbatim, including tokenizer byte strings.
    header = bytearray(reader.data[:reader.tensors[0].field.offset])
    count = reader.get_field("inkling2_loop.expert_count")
    if count.contents() != 128 or count.types != [gguf.GGUFValueType.UINT32]:
        raise ValueError("Unexpected expert metadata")
    struct.pack_into("<I", header, count.offset + 12 + len(count.name), 64)
    align = reader.alignment
    table = []
    offset = 0
    for name, data, kind, shape in records(reader, state):
        encoded = name.encode()
        header.extend(struct.pack("<Q", len(encoded)) + encoded)
        header.extend(struct.pack("<I" + "Q"*len(shape) + "IQ", len(shape), *shape, kind, offset))
        table.append((name, shape, kind, data.nbytes))
        offset += data.nbytes + (-data.nbytes % align)
    struct.pack_into("<Q", header, 8, len(table))
    output.parent.mkdir(exist_ok=True, parents=True)
    fd, filename = tempfile.mkstemp(dir=output.parent, suffix=".partial")
    tmp = Path(filename)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(header)
            stream.write(bytes(-len(header) % align))
            for name, data, kind, shape in records(reader, state):
                stream.write(memoryview(data).cast("B"))
                stream.write(bytes(-data.nbytes % align))
                if name.endswith("ffn_down_exps.weight"):
                    print("Wrote", name, flush=True)
        del data, reader, count
        result = gguf.GGUFReader(tmp)
        if result.get_field("inkling2_loop.expert_count").contents() != 64:
            raise ValueError("Bad output expert count")
        for t, expected in zip(result.tensors, table, strict=True):
            if (t.name, tuple(t.shape), int(t.tensor_type), t.n_bytes) != expected:
                raise ValueError(f"Bad output tensor {t.name}")
        if result.data_offset + offset != tmp.stat().st_size:
            raise ValueError("Truncated output")
        del t, result
        with tmp.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        os.link(tmp, output)
        print(output, output.stat().st_size, "bytes", digest, flush=True)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--output", type=Path, default=Path.home() / "models/Inkling-GEAR2-50.gguf")
    args = parser.parse_args()
    root = Path(os.environ.get("RUN_ROOT", "~/inkling-gear2-runs")).expanduser()
    result = args.result
    if not result:
        candidates = sorted(
            (path for path in root.glob("full50-*/result")
             if (path / "gear2.pt").is_file() or (path / "compacted-experts.pt").is_file()),
            key=lambda path: (path / "manifest.json").stat().st_mtime,
        )
        if not candidates:
            parser.error(f"No completed full50 training under {root}")
        result = candidates[-1]
    manifest = json.loads((result / "manifest.json").read_text())
    if manifest["gguf_sha256"] != SHA:
        parser.error("Unexpected GGUF source")
    source = Path(os.environ.get("MODEL", manifest["arguments"]["gguf_file"])).expanduser()
    print("Using", result, flush=True)
    checkpoint = result / "gear2.pt"
    if not checkpoint.is_file():
        checkpoint = result / "compacted-experts.pt"
    export(source, checkpoint, args.output)


if __name__ == "__main__":
    main()
