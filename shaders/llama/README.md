# Vendored llama.cpp Vulkan shaders

These files are copied verbatim from [llama.cpp](https://github.com/llama.cpp)'s Vulkan backend,
`ggml/src/ggml-vulkan/vulkan-shaders/`, at commit `edd6e2bbd` (MIT License, "Copyright (c) 2023-2026
The ggml authors"). See llama.cpp's `LICENSE` for the full text.

They are compiled here by our own CMake rules rather than by llama.cpp's generator, and driven
through Muyo's RenderGraph. Each one has a **contract** — a set of `-D` defines, a `push_constant`
block layout, descriptor bindings, and specialization constants — that
`ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp` and `ggml-vulkan/ggml-vulkan.cpp` define. Our
side of that contract lives in `src/LlamaContracts.h` and the per-shader compile rules in
`CMakeLists.txt`; a mismatch shows up as a wrong number, not an error.

Do not edit these files to make them fit, **except for the descriptor-heap port recorded below and in
`docs/Findings.md` F25**. Any further edit to a vendored file is a finding rather than a fix.

## Descriptor-heap port (recorded divergence)

Muyo B1b made the graph descriptor-heap-only: a node's resources are `layout(descriptor_heap)` arrays
indexed from a `heap[]` push-data field, not `layout(set = 0, binding = N)`. Ten vendored files were
therefore ported locally when this consumer migrated:

| File | Ported change |
| --- | --- |
| `add.comp` | `A`/`B`/`D`/`PartialSums` buffers become heap arrays; push block gains `heap[4]`. |
| `argmax.comp` | `A`/`D` buffers become heap arrays; push block gains `heap[2]`. |
| `generic_binary_head.glsl` | Its `layout(binding = N)` declarations become heap arrays and every `data_*` use indexes them. |
| `generic_head.glsl` | Same, for `argmax.comp`'s push block and buffer declarations. |
| `generic_unary_head.glsl` | Same, for `copy.comp`'s declarations. |
| `glu_head.glsl` | Same, for `swiglu.comp`'s `A`/`B`/`D`. |
| `mul_mat_vec_base.glsl` | Adds `uint heap[5]` to the push block (A, B, D, FUSE0, FUSE1). |
| `mul_mat_vec_iface.glsl` | Declares every operand type as a heap array and aliases `data_*` through `p.heap[]`; `MUL_MAT_ID` is a compile error because the contract has no sixth slot. |
| `rope_head.glsl` | Its `X`/`Y`/`Z`/`D`/`I` buffers become heap arrays; push block gains `heap[5]`. |
| `soft_max.comp` | `X`/`Y`/`Z`/`D` become heap arrays; push block gains `heap[4]`. |

The port is mechanical: `layout(binding = N) buffer X { ... };` becomes
`layout(descriptor_heap) buffer X { ... } xHeap[];`, each use becomes
`xHeap[p.heap[N]].x`, and `#extension GL_EXT_nonuniform_qualifier` is added where the compiler needs
it. The matching `heap[]` fields and their `static_assert` sizes are in `src/LlamaContracts.h`; the
node side fills them with `ctx.GetHeapIndex` in `src/HeapIndices.h` and the per-op execute lambdas.

`mul_mm.comp` is **not** ported: it still declares set/binding and is compiled only as evidence (its
variants are not dispatched; M2 owns the GEMM conversion). When llama.cpp grows a
`GL_EXT_descriptor_heap` path, diff these ten files against a newer upstream commit, drop the local
port, and delete this section. Do not add an eleventh ported file without recording it here and in
F25.

## Vendored so far

| File | Why |
| --- | --- |
| `add.comp` | Elementwise binary op; the first real op through the graph (M1). |
| `mul_mm.comp` | Tiled GEMM; the matmul kernel. Compiled in M1 as evidence, dispatched in M2. |
| `types.glsl` | Included by both; ggml tensor type and block definitions. |
| `generic_binary_head.glsl` | `add.comp`'s push-constant block and index helpers. |
| `utils.glsl` | Index decomposition and fast division used by the head. |
| `dot_product_funcs.glsl` | `mul_mm.comp`'s inner-product helpers. |
| `mul_mm_funcs.glsl` | `mul_mm.comp`'s tile load/store helpers. |
| `mul_mm_id_funcs.glsl` | Included unconditionally by `mul_mm.comp` (guarded uses are inside). |
| `mul_mat_vec.comp` | GEMV; the decode workhorse (M1). |
| `mul_mat_vec_base.glsl` | Its push-constant block, reductions and offsets. |
| `mul_mat_vec_iface.glsl` | Its bindings and operand types. |
| `dequant_funcs.glsl` | Included by GEMV; the non-quant F32/F16 paths live here too. |
| `copy.comp` | Strided/transposing copy; the KV-cache value append (M3b). |
| `generic_unary_head.glsl` | `copy.comp`'s push-constant block and index helpers. |
