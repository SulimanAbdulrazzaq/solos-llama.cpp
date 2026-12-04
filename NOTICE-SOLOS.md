# Notices

This fork includes or follows work from the projects below. Their licence texts are in `licenses/`.

| Project | Licence | What this fork uses |
|---|---|---|
| [llama.cpp](https://github.com/ggml-org/llama.cpp) (c) the ggml authors | MIT ([LICENSE](LICENSE)) | the whole base tree |
| [ExLlamaV3](https://github.com/turboderp-org/exllamav3) (c) 2025 turboderp | MIT ([licenses/LICENSE-exllamav3](licenses/LICENSE-exllamav3)) | the EXL3 format: the trellis bitstream, the procedural codebooks (3inst, mcg, mul1), the 16 x 16 tile and mma fragment layout, the Hadamard rotations; the decode in `ggml/src/ggml-solos.c` and `ggml/src/ggml-cuda/solos-*.cu` is a port of its reference |
| [cuda-exl3](https://github.com/Zeuss5/cuda-exl3) (c) 2026 cuda-exl3 contributors | MIT ([licenses/LICENSE-cuda-exl3](licenses/LICENSE-cuda-exl3)) | the design of the tensor-core prefill in `ggml/src/ggml-cuda/solos-exl3-mma.cu`: M-tiled GEMM reading the trellis once per row block, one warp per n-tile, cp.async pipeline with a padded A stride, split-k, device-side expert grouping |

The SOLOS additions (the files named `*solos*`, `tools/solos-*`, and the hooks in the edited upstream files) are MIT
licensed under the terms of [LICENSE](LICENSE).
