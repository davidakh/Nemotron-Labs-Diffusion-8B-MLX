# Nemotron-Labs-Diffusion-8B-MLX

An unofficial MLX port of [nvidia/Nemotron-Labs-Diffusion-8B](https://huggingface.co/nvidia/Nemotron-Labs-Diffusion-8B) for Apple Silicon. It includes the model's speculative decoding mode and custom Metal kernels, for 16-bit and 4-bit weights, that make checking a block of drafted tokens much cheaper than in stock MLX.

**On an M2 Max: 85.7 tokens/s at 4-bit (1.37x the same model generating one token at a time) and 41.0 tokens/s at 16-bit (1.97x).**

This project is not affiliated with or endorsed by NVIDIA.

## Results

Mac Studio (M2 Max, 32 GB), 10 prompts (2 each of code, math, chat, prose and lists), up to 256 new tokens each, greedy decoding, block 8, NVIDIA's drafter LoRA.

| Weights | One token per pass | Speculative, stock MLX | Speculative, custom kernels | Speedup |
|---|---|---|---|---|
| 4-bit | 62.7 tok/s | 74.0 tok/s | **85.7 tok/s** | **1.37x** |
| 16-bit (fp16) | 20.8 tok/s | 30.5 tok/s | **41.0 tok/s** | **1.97x** |

By task, speculative mode with custom kernels:

| Task | 4-bit tok/s | 4-bit speedup | 16-bit tok/s | 16-bit speedup |
|---|---|---|---|---|
| Math | 131.4 | 2.11x | 62.7 | 3.06x |
| Code | 101.6 | 1.61x | 49.4 | 2.41x |
| Lists | 78.9 | 1.26x | 41.9 | 2.08x |
| Prose | 71.4 | 1.13x | 31.5 | 1.53x |
| Chat | 69.2 | 1.11x | 32.3 | 1.58x |

For comparison, NVIDIA's reference PyTorch code ran the same mode at 18.4 tok/s on the same machine (one prompt, block 8).

### Correctness

The MLX model was checked against NVIDIA's PyTorch implementation at four points: prefill, drafting with and without the LoRA, and verification. The top token matched 100% of the time, with logits within 0.3%.

Speculative decoding accepts only tokens the model would have produced itself, so in exact arithmetic its output equals one-token-at-a-time output. In 16-bit arithmetic, a block of 8 and a single token round slightly differently, so long answers can drift apart after a while. Speculative output matched one-token-at-a-time output on 9 of 10 benchmark prompts at 4-bit and 6 of 10 at 16-bit; the rest diverge after a few sentences into an equally valid wording. Stock MLX shows the same effect.

## How it works

Nemotron-Labs-Diffusion-8B can draft a block of tokens in one bidirectional pass, then verify them in one causal pass. Each round accepts the drafted tokens up to the first one the model would not have produced itself.

On a GPU like the M2's, a 16-bit pass is limited by reading the weights from memory, so checking 8 tokens should cost about the same as generating 1. MLX's built-in matrix routine does not achieve that: a pass of 2–8 tokens costs 1.35–1.65x a single-token pass. The fp16 kernels in `bench/metal.py` bring that to about 1.04x per layer, so a block of 8 tokens costs about 1.14x a single token end to end.

At 4-bit, reading the weights takes a quarter of the time, so the arithmetic for 8 tokens matters as much as the memory traffic. The 4-bit kernel decodes weights straight into simdgroup matrix registers, splits each row across simdgroups, and is tuned per matrix shape. A block of 8 costs about 1.6x a single token (stock MLX: 1.9x). The remaining gap is the M2's matrix throughput, not memory, which is why the 4-bit speedup is smaller than the 16-bit one.

Two smaller changes help both: the built-in causal mask instead of a boolean one, and, at 4-bit, NVIDIA's drafter LoRA merged into a separate 4-bit drafting copy of each `o_proj`. The drafting weights only decide which tokens are proposed, never the final output.

Blocks of 8 are the sweet spot on an M2. Larger blocks accept more tokens per round but become compute-bound: block 16 gives 2.52 tokens per pass at 4-bit but only 62.4 tok/s.

## Requirements

- A Mac with Apple Silicon: 16 GB of memory for 4-bit, 32 GB for 16-bit
- Python 3.12 or later. The `python3` that ships with macOS is 3.9 and will not work; install a newer one with `brew install python@3.13`.
- The packages in `requirements.txt`

Tested with mlx 0.33.0, mlx-lm 0.32.2 and transformers 5.27.1 on macOS 27.4.

## Usage

```bash
git clone https://github.com/davidakh/Nemotron-Labs-Diffusion-8B-MLX.git
cd Nemotron-Labs-Diffusion-8B-MLX
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python bench/spec.py chat "Explain how a refrigerator keeps food cold." model=DavidAkh/Nemotron-Labs-Diffusion-8B-MLX-4bit
```

That runs the pre-converted 4-bit weights (5.5 GB). For 16-bit, use `model=DavidAkh/Nemotron-Labs-Diffusion-8B-MLX` (16 GB). Leaving out `model=` downloads NVIDIA's original weights and converts them in memory. Adding `q4` quantizes NVIDIA's weights to 4-bit on the fly.

`bench/spec.py <mode> [question or folder] [block] [flags]`

| Mode | What it does |
|---|---|
| `chat` | Answers your question, streaming, and prints tok/s |
| `spec` | Speculative decoding over the 10 benchmark prompts |
| `ar` | One token per pass, for comparison |
| `time` | Times single passes of each kind |
| `check` | Compares against a PyTorch reference made by `bench/dump.py` (needs PyTorch) |
| `save` | Writes the loaded weights to a folder in the pre-converted format, e.g. `save out q4` |

| Flag | Effect |
|---|---|
| `plain` | Use MLX's built-in matrix routine instead of the custom kernel |
| `nolora` | Draft without NVIDIA's drafter LoRA |
| `one` | Run a single prompt |
| `q4` | Quantize NVIDIA's weights to 4-bit when loading |
| `model=<repo or folder>` | Load weights from another Hugging Face repo or a local folder |

## Files

| File | Contents |
|---|---|
| `bench/spec.py` | MLX model, speculative loop and benchmark |
| `bench/metal.py` | Custom Metal kernels |
| `bench/kernel.py` | Standalone kernel benchmark |
| `bench/dump.py` | PyTorch reference dump used by `check` |
| `bench/nemo.py`, `bench/mix.py` | NVIDIA's PyTorch implementation, for comparison |

`dump.py`, `nemo.py` and `mix.py` need PyTorch and PEFT: `.venv/bin/pip install torch peft`.

## License

The model weights, and code derived from NVIDIA's implementation, are covered by the [NVIDIA Nemotron Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-nemotron-open-model-license/). See `LICENSE` and `NOTICE`.

Licensed by NVIDIA Corporation under the NVIDIA Nemotron Model License.

## Credits

The model and drafter LoRA are by NVIDIA. This repository only ports them to MLX and adds the Metal kernels. The 4-bit kernel's fragment layout follows MLX's own `qmv_mma` kernel.
