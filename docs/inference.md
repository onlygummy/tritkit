# Inference and GGUF

Pretraining produces a base model for raw text continuation.

## Python

```python
from tritkit import Generator, generate

text = generate(run.checkpoint, "Once upon a time", max_new_tokens=32)
print(text)

generator = Generator(
    run.checkpoint,
    max_new_tokens=64,
    temperature=0.7,
    top_k=40,
    seed=42,
)
print(generator("Once upon a time"))
print(generator("The capital city"))
```

`generate()` returns only the decoded continuation, not the input prompt.
Reuse `Generator` to avoid reloading the checkpoint for each independent
prompt. Each prompt is a fresh request, not a conversation.

Temperature zero uses greedy decoding. A positive temperature samples,
optionally restricted by `top_k`. The default device is CPU; pass
`device="cuda"` only with a working CUDA runtime. KV caching is on by default,
and sliding windows are recomputed once context fills. Disable with
`use_cache=False` for comparison.

## llama.cpp

Default training exports GPT-NeoX metadata and TQ1_0 ternary projection
weights. Open the exported artifact in a compatible
[llama.cpp](https://github.com/ggml-org/llama.cpp) build:

```sh
llama-completion -m ./runs/first-model/checkpoint.ternary.gguf -no-cnv -p "Once upon a time" -n 24
```

A compatible model width and ternary group are required. To skip GGUF creation,
pass `export=()` to `pretrain()`; the safetensors checkpoint remains usable.

The integration test exercises the actual pinned llama.cpp CPU runtime.
It does not imply every external runner or hardware combination is supported.

See [generate and Generator](reference/generation.md).
