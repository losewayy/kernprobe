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

## WebUI access and security notes

`python -m kernprobe ui` binds loopback (`127.0.0.1`) by default. When exposing it remotely, supply a bearer token (`KERNPROBE_UI_AUTH_TOKEN`), TLS cert/key (`--tls-cert`, `--tls-key`), and `KERNPROBE_UI_ALLOWED_HOST` if accessed via an external hostname:

```bash
python -m kernprobe ui --host 0.0.0.0 --tls-cert server-chain.pem --tls-key server-key.pem --no-open
```

Keep `KERNPROBE_DATA_DIR` and `KERNPROBE_MODELS_DIR` writable only by trusted local users.

## License

MIT ([LICENSE](LICENSE))
