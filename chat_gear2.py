"""Interactive text inference for saved Inkling GEAR2 runs."""
import argparse
import json
import os
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

from gear2_torch import install, load_compacted
from inkling_gguf import SHA, TOKENIZER_REPO, TOKENIZER_REV, load


def latest(root):
    paths = [p for p in root.glob("full50-*/result") if
             any((p / f).is_file() for f in ("gear2.pt", "compacted-experts.pt"))]
    if not paths:
        raise SystemExit(f"No full50 checkpoint in {root}. Specify --result /path/to/result")
    return max(paths, key=lambda p: (p / "manifest.json").stat().st_mtime)


@torch.no_grad()
def restore(model, path):
    if path.name == "compacted-experts.pt":
        return load_compacted(model, path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    layers = state["layers"]
    wrappers = install(model, rank=state["metadata"]["rank"])
    if set(layers) != {name for name, _ in wrappers}:
        raise ValueError("Checkpoint does not match model layers")
    for name, wrapper in wrappers:
        for key in ("A", "B", "keep", "mean", "scale", "error"):
            target = getattr(wrapper, key)
            if layers[name][key].shape != target.shape:
                raise ValueError(f"Bad shape: {name}.{key}")
            target.copy_(layers[name][key])
        wrapper.tau = float(state["metadata"]["threshold"])
        wrapper.compact()
        wrapper.mode = "gear2"
    return wrappers


@torch.inference_mode()
def reply(model, tokenizer, history, limit):
    prompt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    for role, message in history:
        prompt += f"<|message_{role}|><|content_text|>{message}<|end_message|>"
        if role == "model":
            prompt += "<|content_model_end_sampling|>"
    prompt += "<|message_model|><|content_text|>"
    ids = tokenizer.encode(prompt, add_special_tokens=False, return_tensors="pt")
    ids = ids.to(model.get_input_embeddings().weight.device)
    stop = {tokenizer.convert_tokens_to_ids(token) for token in
            ("<|end_message|>", "<|content_model_end_sampling|>", "<|endoftext|>")}
    generated = []
    printed = ""
    for _ in range(limit):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits
        token = logits[0, -1].argmax().item()
        if token in stop:
            break
        generated.append(token)
        text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if not text.endswith("\ufffd"):
            print(text[len(printed):], end="", flush=True)
            printed = text
        ids = torch.cat((ids, ids.new_tensor([[token]])), dim=1)
    print()
    return printed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--checkpoint", choices=["gear2.pt", "compacted-experts.pt", "best.pt", "last.pt"])
    args = parser.parse_args()
    root = Path(os.environ.get("RUN_ROOT", "~/inkling-gear2-runs")).expanduser()
    result = args.result or latest(root)
    manifest = json.loads((result / "manifest.json").read_text())
    if manifest.get("gguf_sha256") != SHA:
        raise SystemExit("Expected the pinned Inkling UD-Q2_K_XL run")
    config = manifest["arguments"]
    name = args.checkpoint or ("gear2.pt" if (result / "gear2.pt").exists() else "compacted-experts.pt")
    checkpoint = result / name
    if not checkpoint.is_file():
        raise SystemExit(f"Missing {checkpoint}")
    print("Checkpoint", checkpoint, flush=True)
    model_path = Path(os.environ.get("MODEL", config["gguf_file"])).expanduser()
    cache = Path(os.environ.get("WEIGHT_CACHE", config["weight_cache"])).expanduser()
    tokenizer_file = hf_hub_download(TOKENIZER_REPO, "tokenizer.json", revision=TOKENIZER_REV)
    tokenizer = PreTrainedTokenizerFast(tokenizer_file=tokenizer_file)
    model = load(model_path, cache)
    wrappers = restore(model, checkpoint)
    model.eval()
    print("Retained experts:", sum(int(w.keep.sum()) for _, w in wrappers),
          "/", sum(w.n for _, w in wrappers), flush=True)
    history = []
    while True:
        try:
            question = args.prompt if args.prompt is not None else input("You (/clear, /exit)> ")
        except EOFError:
            break
        if question == "/exit":
            break
        if question == "/clear":
            history.clear()
        elif question.strip():
            history.append(("user", question))
            answer = reply(model, tokenizer, history, args.max_tokens)
            history.append(("model", answer))
        if args.prompt is not None:
            break


if __name__ == "__main__":
    main()
