# Nemotron-Labs-Diffusion-8B-MLX

An unofficial MLX port of [nvidia/Nemotron-Labs-Diffusion-8B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B) for Apple Silicon. It includes the model's speculative decoding mode and a custom Metal kernel that makes checking a block of drafted tokens almost as cheap as generating one.

**40.3 tokens/s on an M2 Max, 1.98x faster than the same model generating one token at a time, with the same output.**

This project is not affiliated with or endorsed by NVIDIA.

## Results

Mac Studio (M2 Max, 32 GB), fp16 weights, 10 prompts (2 each of code, math, chat, prose and lists), up to 256 new tokens each, greedy decoding.

| Mode | tok/s | Speedup |
|---|---|---|
| One token per pass (autoregressive) | 20.4 | 1.00x |
| Speculative, block 8, NVIDIA drafter LoRA, custom kernel | **40.3** | **1.98x** |

By task, speculative mode:

| Task | tok/s | Speedup |
|---|---|---|
| Math | 57–65 | 2.8–3.2x |
| Code | 41–57 | 2.0–2.8x |
| Lists | 37–45 | 1.8–2.2x |
| Chat | 31–35 | 1.5–1.7x |
| Prose | 30–32 | 1.5–1.6x |

For comparison, NVIDIA's reference PyTorch code ran the same mode at 18.4 tok/s on the same machine (one prompt, block 8).

### Correctness

The MLX model was checked against NVIDIA's PyTorch implementation at four points: prefill, drafting with and without the LoRA, and verification. The top token matched 100% of the time, with logits within 0.3%. Speculative output is identical to one-token-at-a-time output on the prompts compared.

## How it works

Nemotron-Labs-Diffusion-8B can draft a block of tokens in one bidirectional pass, then verify them in one causal pass. Each round accepts the drafted tokens up to the first one the model would not have produced itself.

On a GPU like the M2's, a pass is limited by reading the weights from memory, so checking 8 tokens should cost about the same as generating 1. MLX's built-in matrix routine does not achieve that: a pass of 2–8 tokens costs 1.35–1.65x a single-token pass. The custom Metal kernel in `bench/metal.py` brings that to about 1.04x per layer, so a block of 8 tokens costs about 1.19x a single token end to end.

Blocks of 8 are the sweet spot on an M2. Larger blocks accept more tokens per round but become compute-bound: block 16 gives 2.65 tokens per pass but only 35.2 tok/s.

## Requirements

- A Mac with Apple Silicon and at least 32 GB of memory
- Python 3.12 or later
- `mlx`, `mlx-lm`, `transformers`, `numpy`, `safetensors`

Tested with mlx 0.33.0, mlx-lm 0.32.2 and transformers 5.27.1 on macOS 27.4.

## Usage

```bash
python -m venv .venv
.venv/bin/pip install mlx mlx-lm transformers numpy safetensors
.venv/bin/hf download nvidia/Nemotron-Labs-Diffusion-8B
.venv/bin/python bench/spec.py spec 8
```

`bench/spec.py <mode> <block> [flags]`

| Mode | What it does |
|---|---|
| `spec` | Speculative decoding over the 10 benchmark prompts |
| `ar` | One token per pass, for comparison |
| `time` | Times single passes of each kind |
| `check` | Compares against a PyTorch reference made by `bench/dump.py` |

| Flag | Effect |
|---|---|
| `plain` | Use MLX's built-in matrix routine instead of the custom kernel |
| `nolora` | Draft without NVIDIA's drafter LoRA |
| `one` | Run a single prompt |

## Files

| File | Contents |
|---|---|
| `bench/spec.py` | MLX model, speculative loop and benchmark |
| `bench/metal.py` | Custom Metal kernels |
| `bench/dump.py` | PyTorch reference dump used by `check` |
| `bench/kernel.py` | Standalone kernel benchmark |
| `bench/nemo.py`, `bench/mix.py` | NVIDIA's PyTorch code, for comparison |

## License

The model weights, and code derived from NVIDIA's implementation, are covered by the [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/). See `LICENSE` and `NOTICE`.

Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License.

## Credits

The model and drafter LoRA are by NVIDIA. This repository only ports them to MLX and adds the Metal kernel.
