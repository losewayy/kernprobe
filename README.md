# kernprobe

Experimental Python toolkit for differential numerical checks, engine-vs-engine verification, and operator roofline inspection of GPU kernels and local LLM runtimes (WIP).

English | [简体中文](README.zh-CN.md)

This is an early personal research tool used alongside [inferpeak](https://github.com/losewayy/inferpeak) and [fusionrt](https://github.com/losewayy/fusionrt), primarily tested on Windows with CUDA and Vulkan.

## Related projects (all WIP)

- [fusionrt](https://github.com/losewayy/fusionrt): Inference engine generating op traces, receipts, and logits dumps.
- [inferpeak](https://github.com/losewayy/inferpeak): Hardware calibration profiler producing `inferpeak.json` / `device_profile.json`.
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT): ComfyUI node extension sharing `fusionrt_ops`.

## Scope

- **Kernel differential checks**: Fault-injection and numerical parity checks across PyTorch/Triton, CUDA, and Vulkan kernels.
- **Engine comparison and receipts**: `engine-diff`, reproducible token receipts (`receipt` / `receipt-diff --fail-on-mismatch`), and paired logits quality diffs (`quality-diff`: mean/p95/max KLD, perplexity delta, near-tie agreement).
- **Operator roofline (`roofline`, `roofline-diff`)**: Binds runtime op traces to `inferpeak` device calibrations by backend, device index, and GPU UUID.
- **Interfaces**: Local WebUI (`python -m kernprobe ui`) and stdio MCP server (`python -m kernprobe mcp`).

## Install and test

Requires Python 3.11+.

```bash
pip install -e .
python -m unittest discover -s tests
```

Optional environment variables when tools or weights are not on `PATH`: `KERNPROBE_DATA_DIR`, `KERNPROBE_MODELS_DIR`, `LLAMA_BIN_DIR`.

## Common commands

```bash
python -m kernprobe roofline --profile inferpeak.json --trace ops.json --backend cuda
python -m kernprobe receipt --model model.gguf --run run.json --run-key fused --metadata metadata.json --out candidate.json
python -m kernprobe receipt-diff --base baseline.json --target candidate.json --context 4 --fail-on-mismatch
python -m kernprobe quality-diff --base base-logits.json --target candidate-logits.json --out quality.json --md quality.md
```

## Operator differential verification

`verify-ops` runs native operators on reproducible synthetic tensors; it does not need model files or load a model. The built-in linear adapter calls the ComfyUI-FusionRT native bridge. Run it in an environment where ComfyUI and the built `fusionrt_comfy` package are importable (for a source checkout, add both roots to `PYTHONPATH`). For attention, provide a library exporting the `fusionrt_ops_attention_*_v1` functions or the companion `fusionrt_attention_bench` DLL/SO. To build the shim from a fusionrt revision that contains it, configure with `-DFUSIONRT_BUILD_OPS_ONLY=ON -DFUSIONRT_ENABLE_CUDA=ON -DFUSIONRT_ENABLE_VULKAN=OFF -DFUSIONRT_BUILD_ATTENTION_BENCH=ON`, then build the `fusionrt_attention_bench` target.

The attention adapter checks the native v1 layout probe before enqueueing work. Rebuild older shims that only export unversioned entry points. When `suite` requests a CUDA operator trace, it also checks that FusionRT applied the expected GPU profile.

```bash
python -m kernprobe verify-ops linear --device cuda --out linear.json
python -m kernprobe verify-ops attention --device cuda --library path/to/fusionrt_attention_bench.dll --out attention.json
```

- **Linear:** `Q4_K`, `Q4_KA`, `Q5_KA`, `Q6_K`, and `NVFP4` with FP16/BF16 activations, one-row and multi-row cases, and bias. The FP32 reference uses independently decoded weights and the supplied activations before any internal activation quantization. Use `--format`, `--dtype`, `--rows`, `--in-features`, `--out-features`, and `--no-bias` to change coverage.
- **Attention:** head dimensions 64 and 128, FP16/BF16, native or rowwise `int8_qk`, and query lengths 73, 513, and 4097. Use `--qk-mode int8_qk_fp8_pv` to check the experimental SM 120 path with a v2 shim. The adapter validates the v2 layout and device capability, then applies a separate synthetic gate (relative L2 ≤ 0.055, cosine ≥ 0.9985, SNR ≥ 25.2 dB, maximum absolute error ≤ `1e-5 + 0.10 * max(abs(reference))`). The FP32 reference uses the supplied Q/K/V before quantization and runs unmasked softmax over all keys. `--kv-len` tests cross-attention, `--layout blhd` tests strided inputs, and `--scale` overrides `1/sqrt(head_dim)`.
- **Reports:** `--out` writes `operator_verification.v1` JSON; `--json` writes JSON to stdout and the summary to stderr. Each case reports `rel_l2`, `max_abs`, `cosine`, `snr_db`, gate limits, and the worst element's zero-based output coordinates and values. The absolute limit is `atol + rtol * max(abs(reference))`. Nonfinite outputs fail; infinite or undefined metrics use JSON `null` with `snr_state` distinguishing exact matches and zero-reference cases. Exit codes: `0` all passed, `1` case failed or errored, `2` command/setup error.

Both built-in and custom CLI targets must return output on the input device and in the input dtype. The report includes the output device and dtype for completed comparisons.

Custom targets can use `--target module:fn` for `fn(q, k, v, *, qk_mode, scale)` (logical `[B,H,L,D]`, `scale=None` for the default), or `--adapter module:fn` for a linear factory `fn(case, device, seed)` returning `kernprobe.operator_cases.PackedFixture`. The Python primitives `kernprobe.operator_verify.verify_packed_linear` and `verify_attention` also accept user-provided tensors and a `PrecisionGate` override. Target callables run in-process; load only trusted code or libraries.

To include the native tests in `unittest discover`, set `KERNPROBE_TEST_COMFY_LINEAR=1` with the ComfyUI bridge importable, and set `KERNPROBE_TEST_ATTENTION_LIBRARY` to the built attention library. The CPU contract tests require neither companion.

## WebUI access and security notes

`python -m kernprobe ui` binds loopback (`127.0.0.1`) by default. When exposing it remotely, supply a bearer token (`KERNPROBE_UI_AUTH_TOKEN`), TLS cert/key (`--tls-cert`, `--tls-key`), and `KERNPROBE_UI_ALLOWED_HOST` if accessed via an external hostname:

```bash
python -m kernprobe ui --host 0.0.0.0 --tls-cert server-chain.pem --tls-key server-key.pem --no-open
```

Keep `KERNPROBE_DATA_DIR` and `KERNPROBE_MODELS_DIR` writable only by trusted local users.

## License

MIT ([LICENSE](LICENSE))
