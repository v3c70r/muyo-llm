# muyo-llm — implementation plan

A lightweight LLM inference engine built on Muyo's RenderGraph. Its purpose is not
throughput: it is the **second, non-renderer consumer** of `muyo_rg`, and therefore the
boundary test the Muyo roadmap asks for (`docs/Roadmap.md`, Risk #4; `docs/RenderGraph-Library-Design.md`).

Status: draft for review. No code yet.

---

## 1. Goal and non-goals

**Goal.** Run a small decoder-only LLM on the GPU through `muyo_rg`, decode-only, and use
that workload to find where the RenderGraph is not yet ready to be a library. Deliver two
artifacts:

1. a working engine, held to the same code, formatting, sanitizer and documentation standards
   as Muyo;
2. an assessment of RenderGraph maturity — a list of findings, each with a reproduction
   command or other evidence, filed upstream as issues or pull requests.

**Non-goals (v1).** Performance and throughput targets; an HTTP/server surface; multi-model or
multi-session serving; training; prefill/batching (deferred to v2); quantization other than F16
(deferred, see §8).

## 2. Scope

- **Phase:** decode only — one token per graph execution, repeated.
- **Precision:** F16 weights, F32 accumulation.
- **Model:** Qwen2.5-0.5B (GQA: asymmetric KV head count, which exercises the KV cache).
- **Shaders:** llama.cpp's Vulkan compute shaders (`ggml-vulkan/vulkan-shaders`), reused as
  source and compiled by us. `ggml-vulkan` itself is not linked.
- **Platform:** Vulkan 1.4 with `VK_EXT_descriptor_heap` + `VK_KHR_shader_untyped_pointers` (the
  graph is descriptor-heap-only since Muyo B1b). Cooperative matrix is the target for the GEMM
  path (§5.3), not a requirement of the current 12 modes; this sandbox reaches only llvmpipe, which
  covers both, while the PHOENIX2 review host has both on a physical driver (F23).

## 3. Why this workload

Muyo's roadmap names ML/LLM inference as the intended second consumer and states that "a
small compute-only example is worth more than any amount of interface design" (Risk #4). The
library constraints it lists are exactly what decode stresses:

| Constraint (Muyo roadmap) | How decode exercises it |
| --- | --- |
| No frame boundary in the library | Each execution is one token; weights and KV cache outlive it. |
| Compute-only is first-class | No window, no swapchain, no colour attachment anywhere. |
| Long-lived resources are first-class | Weights (process lifetime) and KV cache (generation lifetime). |
| Device/allocator/descriptor injected, not global | The descriptor heap is injected since B1b (`RenderGraphServices::descriptorHeap`); the device and allocators are still reached through globals (#53). |
| Diagnostics an agent can act on | Failures surface as wrong numbers, not validation errors. |

Decode is a deep, narrow graph (~7 nodes x N layers per token, tiny M) with a growing KV
cache — the case the current `RenderGraphBuilder` (single in-flight slot, transient
single-instance resources) is least proven on. Prefill is a wide graph much closer to a
render frame and can follow.

## 4. Decisions

| Area | Decision | Rationale |
| --- | --- | --- |
| Repository | `muyo-llm`, separate from Muyo | Keeps consumer and library separate; same owner (`v3c70r`). |
| Consuming Muyo | git submodule + `add_subdirectory`; link `muyo_rg` (which links `muyo_device` PUBLIC) and `muyo_debug` for host validation; own the device and memory allocator | **Works as of Muyo #68**, merged `0617102`. Muyo #318 removed the engine target, its third-party stack and the `Shaders` target, so the library edge is `muyo_rg` + `muyo_device`; the shader corpus and assets live in `muyo-renderer` and this repo supplies its own. Muyo #324 removed the process-wide device/allocator, so `HeadlessContext` owns both and constructs `VkGraphResourceAllocator(device, allocator)`; the graph's public buffer declarations use `GraphMemoryUsage` (#293). The embed still needs the **Vulkan SDK 1.4.363+ on the environment and sourced** (the graph is descriptor-heap-only, so `glslc` must accept `GL_EXT_descriptor_heap`; `muyo_device` propagates the SDK include directory since #338) and still needs **network** (VMA is fetched). Third-party target names (`SPIRV-Reflect`, `VulkanMemoryAllocator`) remain global. Muyo #73 landed the installable package, which is the alternative to the submodule. |
| Shaders | Vendor llama.cpp `vulkan-shaders` sources + our own `glslc` rules | No `ggml-vulkan` dependency; only sources and contracts. Since Muyo B1b the graph is descriptor-heap-only, so the vendored heads and the dispatched shaders are compiled with `GL_EXT_descriptor_heap` and index a `heap[]` table in push data. |
| Shader contract layer | Per-op C++ wrapper replicating defines, spec constants, push-constant struct and heap slots | Muyo has no such layer; this is the bulk of the work. |
| Push data | Define the struct in muyo-llm; fill `heap[]` from `ctx.GetHeapIndex` and record the block with `ctx.PushData` | The heap pipeline has no `VkPipelineLayout`, so `vkCmdPushConstants` is gone; see §5.1. |
| Spec constants | Supported upstream since Muyo PR #66 | Resolved; see §5.2. |
| Graph mapping | One compute node per op; explicit `AddDependency` chains | Matches the current API (no implicit edges). |
| Weights / KV | Imported / `Persistent` buffers, reused across executions | Directly tests the long-lived-resource constraint. |
| Correctness oracle | Primary: llama.cpp **Vulkan** backend, bit-exact. Secondary: ggml **CPU**, tolerance. | See §7. |
| Documentation language | English | Requested; matches Muyo. |

## 5. Upstream gaps

### 5.1 Push data — the pipeline layout is gone

Muyo B1b deleted the descriptor-set path: a graph pipeline is created with
`VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT` and `layout = VK_NULL_HANDLE`, resources are reached
through `layout(descriptor_heap)` arrays indexed by a word the node supplies, and the node records
its block with `RenderGraphNodeContext::PushData` (`vkCmdPushDataEXT`). `ctx.pipelineLayout` and
`vkCmdPushConstants` no longer exist on the graph path.

The consumer's ABI is therefore the struct plus the `heap[]` table at its end, both of which must
match the shader field for field. `src/HeapIndices.h` fills a table entry from
`GetHeapIndex(handle, usage)` so a missing use is a named record-time error rather than a zero index
reading another resource's descriptor. The graph now checks that every reflected push range is
covered by `PushData`, which closes the old "no build-time check that a pushed range matches
reflection" gap. `ResourceUsage::PUSH_CONSTANTS` remains a dead enum.

### 5.2 Specialization constants — resolved upstream in Muyo PR #66

**Landed.** Muyo PR #66 applies `VkSpecializationInfo` at pipeline creation on both the compute and
graphics paths, after fixing the reflection half (which had modelled the value as a `uint32_t` and
expected a `format` field SPIRV-Reflect does not have — a 64-bit constant's default is 8 bytes). Nodes
now declare `{constant_id, value}` and the graph takes the width from reflection, so a caller cannot
disagree with the shader about the size of its own constant; unknown ids fail at `Build()` naming the node.

Kept below because it is why the gap mattered: the graph reflected these constants and never passed
`VkSpecializationInfo` when creating a pipeline, and llama.cpp shaders require it.

- `mul_mm.comp` emits **74 `OpSpecConstant`s** in the `DATA_A_F32` x `B_TYPE=mat2x4` variant
  (verified locally with `glslc` 2023.8 + `spirv-dis | grep -c OpSpecConstant`);
- `mul_mat_vec.comp` uses `layout(local_size_x_id = 0, ...)`, so the workgroup size itself is a
  specialization constant.

Upstream: [issue #62](https://github.com/v3c70r/Muyo/issues/62) (closed by [PR #66](https://github.com/v3c70r/Muyo/pull/66)).

### 5.3 Cooperative matrix — enablement landed; reading the shapes is the open risk

Decision: target Vulkan 1.3+ and use cooperative matrix where available; do not carry a
separate non-coopmat path. **That decision is what makes this blocking** — with no fallback, enablement is a
prerequisite for the implementation rather than for one milestone.

**Where it is available on this machine, and where it is not.** The extension list was previously read
from an unqualified `vulkaninfo | grep cooperative_matrix`, which does not say which GPU a line belongs to.
Probing per physical device and per ICD:

| Device | Driver | `VK_KHR_cooperative_matrix` | F16/F16->F32 |
| --- | --- | --- | --- |
| AMD Radeon Graphics (RADV REMBRANDT) | RADV, RDNA2 | **no** | - |
| AMD Radeon Graphics | AMDVLK | **YES, rev 2** | **M=16 N=16 K=16**, 11 property sets |
| llvmpipe | lavapipe | YES, rev 2 | M=8 N=8 K=8 |

The table predates the descriptor-heap-only graph. Since B1b the graph requires
`VK_EXT_descriptor_heap`. The round-2 review host (`qgu-mini-builder`, AMD Radeon 740M / RADV
PHOENIX2) reports both descriptor heap and cooperative matrix, so a physical driver with both
capabilities exists; this sandbox still reaches only llvmpipe (F23). The current 12 modes do not need
cooperative matrix: they only query it (`src/main.cpp:89`), and no shader is compiled with `COOPMAT`.

The M2 no-fallback decision is therefore still conditional on a host with both: the PHOENIX2 host
can validate the coopmat GEMM, while the sandbox's llvmpipe is a software substitute, and
`--forward` already stops there at F18. Keep the F32/F16 GEMV path as the validated fallback until
that validation runs.

**Enablement landed** in [Muyo #63](https://github.com/v3c70r/Muyo/issues/63): the device layer queries the
extension and its feature, enables both when the extension is requested, and fails with a named error when a
requested extension is absent or its feature is false. Nothing is enabled unless asked, so the renderer is
unaffected.

**What is not resolved is reading the shapes.** Enumerating the property sets dereferences a NULL driver
dispatch entry under at least one validation-layer version - deterministic SIGSEGV on NVIDIA + VVL 1.4.363,
in a process that has been building pipelines - and it cannot be probed for, because the crash is the probe.
So the device layer fetches the sets only on request, and a consumer that asks still inherits the fault:
[Muyo #72](https://github.com/v3c70r/Muyo/issues/72), which carries the backtrace and the isolation matrix.
On the affected pairing this project cannot pick a kernel shape; on AMDVLK here it reads 11 sets with
`F16/F16->F32` at 16x16x16. Worth checking on any new machine before planning around it.

Two things to know about running it here:

- **AMDVLK is opt-in.** Its package ships an implicit `VK_LAYER_AMD_switchable_graphics_64` layer which,
  when active, replaces device enumeration for every application rather than adding a device; the session
  disables it so the desktop keeps RADV, and selects AMDVLK explicitly with
  `VK_DRIVER_FILES=/etc/vulkan/icd.d/amd_icd64.json`.
- **The property sets are driver-specific.** AMDVLK advertises 16x16x16 among eleven sets; llvmpipe
  advertises 8x8x8. A test that assumes a shape is testing the driver, so the shape used should come from
  the queried properties rather than from a constant.

This makes the development path workable without a second machine, and it narrows the decision above to
one question that remains open: **whether the coopmat path must also run on RADV**, where llama.cpp's
`COOPMAT` kernels cannot. That is a fallback-path question, not a hardware-availability one.

But Muyo never queries or enables it at all (`grep -rni cooperative_matrix src/ docs/ CMakeLists.txt`
→ no matches) and its device creation only enables `synchronization2` and `timelineSemaphore`
(`VkRenderDevice.cpp:227-315`). A consumer that needs cooperative matrix cannot ask for it.

**Prior art exists in the repository.** Branch `origin/coopMat`, commit `5bf2840` ("Add GEMM pass
with cooperative matrix extension"), experiments with this in the legacy `RenderPassManager`
path:

- `src/helloVulkan.cpp` adds `VK_NV_COOPERATIVE_MATRIX_EXTENSION_NAME` to the required device
extensions and puts `VkPhysicalDeviceCooperativeMatrixFeaturesNV` on the device feature chain;
- `src/RenderDevice/RenderPassGEMM.{h,cpp}` and `shaders/shmem.comp` run a cooperative-matrix
GEMM and query `VkCooperativeMatrixPropertiesNV`;
- `ComputePipelineBuilder::AddShaderModule` gains a `const VkSpecializationInfo*` parameter —
which upstream later did its own way, on the graph's compute and graphics paths, in Muyo PR #66.

The graph path needs the equivalent, targeting `VK_KHR_cooperative_matrix` (the portable
extension llama.cpp's `COOPMAT` shaders use, rather than the NV one the branch targeted). This is
needed from the coopmat GEMM path; Muyo's roadmap places it in its library track.

### 5.4 Shader source injection

Resolved by Muyo #292: `RenderGraphServices::shaderSource` takes an `IShaderSourceProvider`, so a
host can supply SPIR-V words from memory or a configurable search path; the default remains the
`shaders/<name>.spv` file lookup. This repo still uses the default, because its build writes the
`.spv` files next to the binary and runs from the build directory.

### 5.5 Known constraints, to be measured rather than assumed

- The consumer owns its `VkRenderDevice` and `VkMemoryAllocator` in `HeadlessContext`; Muyo #324
  removed the process-wide device and allocator (consumer side of #383). `RenderGraphServices` is
  `{device, resourceAllocator, descriptorHeap}` (plus optional caches and shader source); #272
  removed `resourceManager` and #318 removed the engine that owned it. Graph buffers use
  `GraphMemoryUsage`, not VMA enums (#293).
- `RenderGraphNodeContext` no longer exposes `meshManager`: #272 took the engine types out of the
  graph's public surface. This consumer's node callbacks see only the command buffer, pipeline state
  and the injected heap.
- No implicit data-flow edges: sharing a resource does not order nodes (`docs/RenderGraph.md`).
- `RenderGraphBuilder` owns a single in-flight slot (`inFlightCount == 1`), so a second
  `Execute()` blocks; cross-token overlap needs the executor API directly and touches the
  transient single-instance limitation.

## 6. Milestones

Each milestone lists its deliverable and its acceptance check.

### M0 — Skeleton, host, and smoke graph

- CMake project, Muyo submodule, `.clang-format` / `.clang-tidy` / `san.supp` copied from
  Muyo, a `scripts/sanity.sh` analogue, English `docs/`.
- Headless host modelled on `src/tests/GraphicsTestEnv.h`: device, memory allocator, resource
  manager, descriptor heap. No window.
- One compute node through `RenderGraphBuilder` + `Execute()`.

**Acceptance:** `./build/muyo_llm --smoke` exits 0 and prints the compiled node/resource list.
**Side artifact:** the list of engine pieces that had to be pulled in to run headless (first
batch of findings).

### M1 — llama.cpp shader pipeline and the first real op

- Vendor the shader sources; build `add.comp` (elementwise) to SPIR-V with an explicit define set.
- ~~Wire specialization constants into Muyo~~ — done upstream in Muyo PR #66; nothing to carry here.
- Push-constant wrapper for one op.

**Acceptance:** `C = A + B` matches a CPU reference elementwise; reverting the spec-constant
wiring makes the test fail (teeth). Confirm `mul_mm.comp` with its 74 constants also compiles
and dispatches.

### M2 — Model loading and embedding

- GGUF parser (F16/F32 only), tensor manifest, weight upload.
- Tokenizer (BPE; reuse llama.cpp's vocab parsing or a minimal port).
- `get_rows.comp` for embedding.

**Acceptance:** target model loads; embedding for a fixed token matches the ggml reference.

### M3 — One transformer layer

- `rms_norm`, QKV `mul_mat_vec`, `rope_*`, KV write, attention, `swiglu`, output projection,
  residual `add`.
- KV cache as a `Persistent` buffer; position via push constant.

**Acceptance:** single-layer hidden state matches the reference within tolerance, with the
comparison command recorded.

**M3a — the layer, no cache writes (`--layer`, done).** The fourteen nodes run end to end and match
`ReferenceLayer`; the layer reads a host-provided transposed V cache and omits the K/V projections,
because the append itself is M3b.

**M3b — the append (`--kvcache`, done).** The key of the current token is roped into `KeyCache` at
`d_offset = position * kv_dim`, and the value is scattered into `ValueCacheT` as a column through
`copy.comp`'s `dst_idx`/`misalign_offsets` (Finding F12). Attention then runs over the keys written
so far; the softmax's `KX` and the GEMV's dispatch grow with the position. Both positions of a
two-token cache match the CPU reference. This needed no new Muyo primitive — see Findings F9/M3b.

### M4 — Full model and sampling

- N layers, final norm, LM head, `argmax` greedy sampling.
- End-to-end generation.

**Acceptance:** for one prompt and model, the first K greedy tokens match `llama-cli`, and
logits match the CPU reference within tolerance.

**Done (`--forward`, M4).** The whole 24-layer Qwen2.5-0.5B runs as one 436-node graph: embedding,
24 layers of `rms_norm` → QKV projections (bias folded in through `mul_mat_vec`'s `BIAS0` fusion) →
RoPE → GQA attention (`mul_mat_vec` batched over heads) → output projection → residual → gated MLP,
then the final norm, the LM head and `argmax`. The KV cache is 48 persistent buffers, appended in
place each step (M3b). Greedy tokens match llama.cpp's CPU backend exactly —
`scripts/verify-forward.sh` builds a small oracle against `libllama` and compares, e.g.
`Hello world` → `! I'm trying to create a program`. A numpy reference (`tools/reference_qwen2.py`)
and the `MUYO_LOGITS`/`MUYO_DUMP` dumps were what localised the two bugs found on the way (a score
GEMV dispatched over `position` instead of `position + 1`, and the `copy.comp` fastdiv shift amounts
packed in the wrong order — F12).

**M4 as a basic CLI (done).** `--forward` takes text (`-p`) or ids (`--tokens`), samples with
`--temp/--top-k/--top-p/--repeat-penalty/--repeat-last-n/--seed` (greedy by default), streams the
reply to stdout with the UTF-8 boundary held back across byte-piece tokens, and reports tok/s.
`--chat` applies Qwen2's ChatML template and `-i` keeps a conversation, appending each turn to the
KV cache rather than re-prefilling. The tokenizer is llama.cpp's pre-tokenizer — its Unicode helpers
are vendored under `src/llama/`, the same verbatim-reuse rule as the shaders — so any script
tokenizes, and special tokens are recognized and not printed. `scripts/verify-forward.sh` still
diffs greedy tokens against llama.cpp, and now also diffs token ids for ASCII, accented Latin,
Japanese, emoji and a rendered ChatML turn. Not done: batched prefill (the prompt is still fed one
token at a time).

**Reopened at `2895de6`, resolved at `d636ee7`.** The reviewer's RTX 3090 produced wrong,
nondeterministic tokens at `2895de6` and at `main` (F24; Muyo #344). The barrier state now keeps
every reader and orders each reader after a pending write (`3ec8198`); the fix was verified on the
RADV PHOENIX2 and RTX 3090 review hosts and #344 is closed. This sandbox still cannot run
`--forward`, so the 12 small modes and the review-host runs are the evidence.

### M5 — Maturity assessment and feedback

- Findings written in Muyo's format (`C/A/N/P`, confidence, acceptance criterion).
- A cross-token pipeline experiment: overlap token N+1 with token N; record the concrete limits.
- Produce `docs/Assessment.md` and file/PR the upstream fixes.

**Acceptance:** every finding has a copy-pasteable reproduction command or other evidence.

### M6+ (deferred)

Prefill with `mul_mm` (M = P) and `flash_attn`; quantization (Q4_0, Q8_0, K-quants).

## 7. Verification strategy

Three layers, because bit-exactness against a CPU is not a fair target.

Floating-point results differ between any two accumulation orders: GPU GEMMs reduce over tiles
in parallel, CPUs sum sequentially; FMA and fast-math differ; special functions (exp, erf,
rsqrt) are approximated differently. llama.cpp is itself not bit-exact across backends. So:

| Layer | Oracle | Standard | Purpose |
| --- | --- | --- | --- |
| Single op | llama.cpp **Vulkan**, same variant and spec constants | **bit-exact** | Isolates graph-level faults (barriers, ordering, lifetime). Same math, so any difference is ours. |
| Whole-model logits | ggml **CPU** | tolerance (e.g. max abs diff < 1e-2) | Coarse correctness; catches systematic errors. |
| End-to-end | `llama-cli` greedy | first N token ids match; record any divergence point | User-visible behaviour. |

The key property: Muyo's barriers and ordering do not change values. When the oracle is the
same shader with the same parameters, a numeric difference points at our graph wiring, not at
floating-point luck.

## 8. Quantization (deferred) — what it costs

F16 is the easy case: weights are f16 arrays, matmul reads them directly. Adding quantization
means:

1. **Shader variants.** Each quant type has a `dequant_*.comp` and matmul variants selected by
   `-D` (`mul_mat_vecq.comp` for decode, `mul_mmq.comp` for prefill). We compile only the
   variants the target model needs.
2. **Block layouts.** Weights are block-quantized (`block_q4_0`, K-quants with 256-element
   blocks, ...); C++ offsets and strides must match `types.glsl`.
3. **In-shader dequantization**, accumulation still F32, so the precision loss is the
   quantization's, not ours.
4. **Two kernels per phase.** Decode and prefill use different matmul shaders.

Design mitigation: make weights a `TensorDesc` carrying a dtype (mapping to a ggml type id)
from the first commit, so adding a quant type is a new node factory plus variants, not a
refactor.

## 9. Repository and engineering standards

Mirrors Muyo so a change is reviewable in the same terms:

- `.clang-format` (clang-format 18.1.3), `.clang-tidy`, `san.supp` copied from Muyo.
- `scripts/sanity.sh` with `docs` / `format` / `tidy` / `sanitize` subcommands; formatting
  checked on changed lines only (`clang-format-diff`), never the world.
- Sanitizer build (`CMAKE_BUILD_TYPE=Sanitize`, ASan + UBSan) run for anything touching
  memory, lifetimes or resource ownership.
- Doxygen coverage for public entities, with the same "undocumented public entity fails the
  build" rule (`docs/Doxyfile`, a coverage checker).
- A working agreement (`AGENTS.md`-style) because work spans sessions; and, per the consumer
  discussion, a `docs/Consumers.md` in **Muyo** listing consumers and the guarantees they rely
  on, so "library boundary" is a checkable list rather than a slogan.

**Upstream contribution:** consumer-driven Muyo changes follow Muyo's process — file an issue
first if the roadmap does not already cover the gap, then a `rg-*` branch, squash PR, a test
with teeth, and the standard verification table. `AGENTS.md` updates may go straight to trunk.

## 10. Risks

1. **Shader contract reconstruction.** Each op needs its define set, spec constants,
   push-constant layout and bindings read out of `vulkan-shaders-gen.cpp` and
   `ggml-vulkan.cpp`. Not hard, but large and silent: a wrong field yields a wrong number, not
   an error. Mitigation: one op at a time, each verified bit-exact against llama.cpp Vulkan.
2. **Cooperative matrix enablement, and the hardware.** Muyo does not enable the extension (§5.3), and the
   development machine's GPU does not expose it — only llvmpipe does. So this risk is two-layered: the
   upstream change, and where the coopmat path actually gets exercised once it exists.
3. **glslc version.** Locally 2023.8; llama.cpp's newer shaders may need a newer toolchain for
   some variants. Mitigation: pin the variants we use and record the toolchain.
4. **Scope creep into performance work.** Out of scope; the deliverable is the maturity
   assessment.

## 11. Open items

- Muyo #63 landed. The remaining blocker is **#72**: reading the property sets can crash under one
  driver + validation-layer pairing, which matters here because picking a kernel shape needs them.
- **Decide whether the coopmat path must also run on RADV** (§5.3). It cannot today: RADV does not expose
  the extension, while AMDVLK on the same GPU does. So the open question is a fallback path, not hardware.
- Muyo #68 **landed** (`0617102`): the submodule plus `add_subdirectory` integration configures. What
  remains from it is prerequisites rather than blockers — the Vulkan SDK on the environment for
  `slangc`/`glslangValidator`, network at configure for VMA, and global third-party target names — filed
  as Muyo #73, which also carries the install/export set we are not waiting for. The SDK is now a
  **version** requirement too: the graph path needs `VK_EXT_descriptor_heap` headers and a `glslc`
  that accepts `GL_EXT_descriptor_heap` (1.4.363+), not merely any SDK.
- File (or fold into #53) shader-source injection.
- `docs/Assessment.md` lives in this repository (decided).
- muyo-llm is registered in Muyo as a first-party architecture-validation consumer; Muyo's
  `docs/Consumers.md` states the guarantees this project relies on.

## 12. References

- Muyo roadmap: `~/Projects/Muyo/docs/Roadmap.md` (Risk #4, constraints table).
- Muyo library design: `~/Projects/Muyo/docs/RenderGraph-Library-Design.md`.
- RenderGraph concept: `~/Projects/Muyo/docs/RenderGraph.md`.
- Muyo working agreement: `~/Projects/Muyo/AGENTS.md`.
- Specialization constants gap: <https://github.com/v3c70r/Muyo/issues/62>.
- llama.cpp shaders: `~/Projects/llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/`.
