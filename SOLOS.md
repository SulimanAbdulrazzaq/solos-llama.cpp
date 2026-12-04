# SOLOS fork of llama.cpp

This fork runs **SOLOS GGUF files**: sub-3-bit and 2-bit models made with SOLOS, a post-training quantization tool.
A SOLOS GGUF keeps every tile in its stored, compressed form; this fork computes with the tiles packed (the weights
are decoded in registers, never expanded in memory). Mainline llama.cpp cannot load these files.

Base: llama.cpp [`72a780e6`](https://github.com/ggml-org/llama.cpp/commit/72a780e6a6b5e64aee96379f67765760003d7948)
(master of 2026-12-03). Everything else in this tree is upstream llama.cpp, unchanged except for the hooks the SOLOS
operations need.

## Models

Architectures checked with SOLOS weights: `llama`, `qwen3`, `qwen3moe`, `olmoe`, `qwen35`, `qwen35moe` (Qwen3.5 / 3.6 /
3.8), `inkling2_loop` (Inkling 2 Mini) and, since 2026-12-04, `qwen4exp` (Qwen4), with its n-gram table read from the
file and its MTP block (`--spec-type draft-mtp` drafts from the same file). Since 2026-12-04 the fork also reads tiles
stored as several EXL3 matrices with an index (row groups, kept parts, a table by row usage): CPU only so far.

## Build

```bash
# NVIDIA GPU (CUDA 12.x; sm_75 and newer)
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-cli llama-completion llama-bench llama-perplexity

# CPU only
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-server llama-cli
```

### Windows with an NVIDIA GPU

1. Install Visual Studio 2022 Build Tools (workload "Desktop development with C++"), the CUDA Toolkit 12.x and CMake.
2. In a "x64 Native Tools Command Prompt for VS 2022":

```bat
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j --target llama-server llama-cli
build\bin\Release\llama-server.exe -m MODEL.solos.gguf -ngl 99 --jinja
```

Or run the Linux CUDA build inside WSL2: the NVIDIA GPU works there.

Prebuilt binaries (Linux x86-64 CUDA 12.8 with every common NVIDIA card from sm_75 to sm_120; Windows x86-64 CPU) are on
the Releases page.

## Run

```bash
./build/bin/llama-server -m MODEL.solos.gguf -ngl 99 --jinja
./build/bin/llama-cli    -m MODEL.solos.gguf -ngl 99 --jinja
```

`--jinja` is needed for chat with models whose template llama.cpp reads through Jinja (Inkling 2 Mini is one).

### With a draft model (DFlash2)

llama.cpp's speculative decoding works with a SOLOS file when built from this branch (the prebuilt packages of release
`solos-b1` do not have it yet). Off by default; add the draft model and its type:

```bash
./build/bin/llama-server -m MODEL.solos.gguf -md DRAFT.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 -ngl 99 -ngld 99 --jinja
```

A DFlash draft has no token embeddings or output head of its own and borrows the target's; this fork reads them from
their packed form. Checked on CPU with Inkling 2 Mini at 2.43 BPW and the community DFlash2 draft: the answers are
identical with and without the draft (greedy). Not yet run on a GPU, and no speed is claimed: on a CPU a draft step
checks several tokens at once, so it is faster on code and slower on plain text. EAGLE3 and Gemma 4 assistant drafts
that borrow the target's embedding or head read them the same way (built, not yet run with such a draft).

### RAM or SSD for a large table

A model with a large per-layer or n-gram table (Qwen4) chooses where the table lives with llama.cpp's `--lazy-mode`:

| `--lazy-mode` | The table |
|---|---|
| `on` | on the SSD, read on demand; the rows of each lookup are prefetched |
| `off` | in RAM with the model (`--mlock` pins it) |
| `auto` (default) | on the SSD when it is larger than 4 GiB, else in RAM |

Only the table moves: `-lzm on -lm none` keeps every other weight in RAM and the table on the SSD. Checked on CPU: the
same output in every combination.

### Several GPUs and the MoE cache

`-sm row`, `-sm tensor` (with `LLAMA_SOLOS_TENSOR_SPLIT=1`) and `--moe-cache-mib` also take the EXL3 tile forms (row
groups, kept parts, their experts). Built and checked on CPU; not yet run on GPUs.

## Backends

| Backend | State |
|---|---|
| CPU (x86-64, ARM) | supported |
| CUDA (NVIDIA, sm_75+) | supported; prefill on the tensor cores from sm_80 |
| Metal, Vulkan, ROCm/HIP, SYCL, OpenCL, WebGPU | not yet: SOLOS tensors stay on the CPU there |

## Speed (measured)

Inkling 2 Mini at 2.43 BPW (SOLOS GGUF, 8.09 GB), every layer on one NVIDIA L4 (24 GB), `llama-bench`:

| | prompt 512 | prompt 2048 | generation |
|---|---|---|---|
| tensor-core prefill (default) | **888 t/s** | **851 t/s** | 37.0 t/s |
| `GGML_SOLOS_EXL3_MMA=0` | 36 t/s | 35 t/s | 35.9 t/s |

WikiText-2 perplexity (4 x 512 tokens): 7.136 with the tensor-core prefill, 7.142 with the plain kernels.

## Switches (environment)

| Variable | Default | Effect |
|---|---|---|
| `GGML_SOLOS_EXL3_MMA` | `1` | EXL3 prefill on the tensor cores (sm_80+). `0`: the plain kernels |
| `GGML_SOLOS_EXL3_TILE` | `1` | EXL3 generation (up to 8 tokens) by the tile kernels. `0`: the plain kernels |
| `LLAMA_SOLOS_TENSOR_SPLIT` | `0` | `1`: SOLOS weights take part in `-sm tensor` (else they stay on the CPU there) |

## Checks

`llama-solos-cuda-check kernels --full` runs every SOLOS kernel of a device against the reference kernels (bars: max
relative error 2e-2, cosine 0.9995). `llama-solos-cuda-check model MODEL.gguf --tokens 1,2,3` compares a whole model on
the device with the host run.

## Using it from other apps

Any app that starts an external `llama-server` can use this build. Unsloth Studio reads a custom llama.cpp folder
(`UNSLOTH_LLAMA_CPP_PATH=<folder>`, or `LLAMA_SERVER_PATH=<path to llama-server>`); not tested here yet.

## Credits

See [NOTICE-SOLOS.md](NOTICE-SOLOS.md). llama.cpp is MIT licensed ([LICENSE](LICENSE)); the SOLOS additions are under
the same licence.
