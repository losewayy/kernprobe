# kernprobe

Experimental Python toolkit for differential testing, timing, and basic roofline inspection of GPU kernels and local LLM engines.

This is an early personal research project used alongside [inferpeak](https://github.com/losewayy/inferpeak) and [fusionrt](https://github.com/losewayy/fusionrt).

## Scope

- Differential numerical checks and fault-injection self-tests across PyTorch/Triton, CUDA, and Vulkan.
- Engine comparison (`engine-diff`), per-op roofline summaries (`roofline`), and run snapshot diffs.
- Local WebUI (`python -m kernprobe ui`) and stdio MCP server (`python -m kernprobe mcp`).

## Install and run

Requires Python 3.11+.

```bash
pip install -e .
python -m unittest discover -s tests
```

Optional environment variables if binaries or models are not on `PATH`: `KERNPROBE_DATA_DIR`, `KERNPROBE_MODELS_DIR`, `LLAMA_BIN_DIR`.

Mostly tested on Windows with CUDA and Vulkan.

## License

MIT ([LICENSE](LICENSE))
