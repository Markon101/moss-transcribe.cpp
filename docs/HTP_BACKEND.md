# Backend design

The app uses the v79 DSP skeleton through ggml and the handset FastRPC
driver. The runtime snapshot is a build-time dependency. The CPU,
CUDA, Metal, Vulkan, and HIP configurations still use upstream ggml
when the external runtime is omitted.

## Graph ownership and placement

| Stage | Default Termux HTP profile | Alternative |
| --- | --- | --- |
| WAV, mel extraction, tokenizer and greedy sampling | CPU | |
| Whisper | CPU, with weights allocated directly on CPU | `--encoder htp` uses HTP/CPU subgraphs |
| Audio adaptor | HTP scheduler | CPU reference with `--device cpu` |
| Qwen prefill and decode | HTP scheduler with CPU fallback for unsupported operations | CPU reference |
| Input token lookup and tied vocabulary projection | One CPU-resident token table | |

1. The HTP scheduler gives supported compute nodes priority on HTP.
   A ggml view inherits its backing tensor's backend. Pinning a reshape
   independently caused the scheduler to omit a copy after Whisper's
   CPU im2col and hand the DSP an invalid CPU buffer descriptor.
2. A CPU buffer owns the tied vocabulary table and optional Whisper
   weights. The checkpoint stores a Q8 row layout that can be read
   directly by CPU. Hexagon repacks Q8 and rejects nonzero read offsets.
   HTP also caps quantized matrix weights at 16,384 rows, below the
   151,936 vocabulary rows. The CPU projection uses the same table.
3. CPU-owned weights load directly into CPU storage. HTP-owned weights
   still pass through the backend's upload and repack API. Small F16
   promotions, when needed, follow their source buffer's placement.
4. The default decoder keeps F32 KV and explicit attention. The opt-in
   `--flash-attn` profile stores F16 K/V and uses a F16 causal mask in
   prefill. It passes strided, non-transposed cache views to the HTP
   flash kernel and follows its `[head_dim, heads, tokens, batch]`
   result layout. That profile rejects CPU placement of the flash op.
   The JSONL trace reports HTP and CPU flash counts independently.

## Optional projection packing and encoder reuse

The packed decoder reads original GGUF Q8 rows in Q/K/V or gate/up
order and uploads each combined tensor once. It replaces the source
tensors in a separate runtime metadata context. Flash decoder
prefill materializes strided Q/K/V slices when multiple positions
are present. A single-token step can use contiguous views.
The process-wide scheduler retains the runtime's layout and alias guards.

The experimental Whisper flash graph replaces explicit score,
softmax, and value multiplication with bidirectional fused attention.
The host route uses F32 KV. The mixed HTP encoder casts K/V to F16
before the flash operation. This avoids handing explicit score tensors
to the CPU fallback, while Q8 projections retain the runtime's
1,024-row limit.

The audio cache is placed after the adaptor and before prompt tokenization.
Its key covers normalized PCM, the GGUF file identity, the runtime
manifest when launched from Termux, the backend and encoder settings,
and a cache version. Bump the version when audio arithmetic or the
format changes. The cache checksum joins the payload with the entry
name. Validate each encoder change against cold and warm outputs before
promoting its profile.

## Optimization priorities

- Start with the CPU Whisper profile and measure phase costs. A short WAV
  is padded to the full Whisper window, giving 1,500 encoder positions.
  The tested HTP Q8 matrix path caps input rows at 1,024, so most Whisper
  matrices stay on CPU when the mixed scheduler tries the full encoder.
- Consider tiled Q8 Whisper projections after measuring the remaining
  cost of CPU projection fallback in the fused encoder. Start
  from the real 1,500-position graph and compare encoder output against
  CPU before evaluating transcripts. Moving individual small operations
  can introduce many CPU/DSP boundaries.
- Profile the tied CPU output projection and HTP decoder separately
  before implementing vocabulary tiling or merging graphs. A vocabulary
  candidate must preserve earliest-index ties, token IDs, and timestamps.
- Check long prompts before increasing default context. Prefill and
  decode have different tensor layouts and support coverage. The
  current prefill is a single graph, and Q8 projections are limited
  to 1,024 input rows by the HTP kernel. The Qwen
  runtime's previous [long-context attention investigation](https://github.com/Markon101/qwen3-tts.cpp/blob/npu-max-icl-fix/docs/performance/htp-long-context-20261027/REPORT.md)
  demonstrates a useful shape-level CPU oracle and replay method.
