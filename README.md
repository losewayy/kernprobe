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

## Generation checks

Save `engine-diff` output with `--out run.json`, then create a receipt for a token-producing side such as `fused`, `unfused`, or `fusionrt`. For a standalone run JSON, omit `--run-key` and provide `prompt_ids` and `generated_ids`.

```bash
python -m kernprobe receipt --model model.gguf --run run.json --run-key fused --metadata metadata.json --out candidate.json
python -m kernprobe receipt-diff --base baseline.json --target candidate.json --context 4 --fail-on-mismatch
```

Provide the actual run settings in `metadata.json`. For example:

```json
{"git_commit":"abc1234","build":{"backend":"cuda","kv_type":"f16"},"device_uuid":"00000000-0000-4000-8000-000000000001","template":"chatml","sampling":{"temperature":0},"seed":42}
```

Use `null` for the device UUID on CPU or the seed when the run uses no RNG. The receipt hashes the entire model file and saves the post-template prompt IDs and committed output IDs. Indices are zero-based within each sequence. The first extra token counts as a divergence, and `--fail-on-mismatch` gates on token IDs. With two receipts, the JSON report also shows changed provenance fields. With two raw engine reports, select the run objects with `--base-run-key` and `--target-run-key`.

For distribution checks, export raw next-token logits from both engines while feeding the same token sequence and using the same vocabulary order. Each capture uses this JSON shape:

```json
{"token_ids":[0,2,1],"rows":[{"position":1,"phase":"prefill","logits":[0.1,0.2,0.3]},{"position":2,"phase":"decode","logits":[0.2,0.4,0.1]}]}
```

Each scored position appears once. A row at position `i` predicts `token_ids[i]` after consuming `token_ids[:i]`. Both captures must score the same positions, with `prefill` paired with `prefill`. A candidate `verify` row can pair with a baseline `decode` row and is reported in the `verify` bucket.

```bash
python -m kernprobe quality-diff --base base-logits.json --target candidate-logits.json --out quality.json --md quality.md
```

Each bucket reports mean, p95, and max KLD from baseline to candidate in nats, candidate minus baseline perplexity on the supplied tokens, and top-1 agreement. A near tie means either engine's top-two logits are within `--near-tie-margin` (default `0.1`). Use `--max-kld` to fail the command if any pair exceeds your limit.

## License

MIT ([LICENSE](LICENSE))
