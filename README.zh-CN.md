# kernprobe

用于 GPU 核函数与本地推理引擎的差分数值检验、跨引擎对比及算子 Roofline 分析的 Python 工具集（WIP）。

[English](README.md) | 简体中文

这是一个个人早期研究工具，主要在 Windows CUDA 与 Vulkan 环境下配合 [inferpeak](https://github.com/losewayy/inferpeak) 和 [fusionrt](https://github.com/losewayy/fusionrt) 使用。

## 关联项目（均处于 WIP 开发阶段）

- [fusionrt](https://github.com/losewayy/fusionrt)：输出算子 trace、生成回执与 logits 样本的推理引擎。
- [inferpeak](https://github.com/losewayy/inferpeak)：生成 `inferpeak.json` / `device_profile.json` 校准数据的硬件测速器。
- [ComfyUI-FusionRT](https://github.com/losewayy/ComfyUI-FusionRT)：共享 `fusionrt_ops` 的 ComfyUI 节点扩展。

## 功能范围

- **核函数差分检测**：针对 PyTorch/Triton、CUDA 与 Vulkan 算子进行数值一致性比对和故障注入自测。
- **引擎对比与可复现回执**：提供 `engine-diff`、`receipt` / `receipt-diff --fail-on-mismatch`（对比模型哈希、模板后 prompt ID 与输出 token），以及成对 logits 分布比对 `quality-diff`（输出均值/P95/最大 KL 散度、困惑度差值与 Top 候选接近时的一致率）。
- **算子 Roofline（`roofline`、`roofline-diff`）**：按后端、设备索引与 GPU UUID 把运行时算子耗时绑定到 `inferpeak` 实测设备参数，归因瓶颈占比。
- **交互入口**：内置本地 WebUI（`python -m kernprobe ui`）与标准输入输出 MCP 服务端（`python -m kernprobe mcp`）。

## 安装与测试

需要 Python 3.11+：

```bash
pip install -e .
python -m unittest discover -s tests
```

若二进制或模型不在系统 `PATH` 下，可按需设置 `KERNPROBE_DATA_DIR`、`KERNPROBE_MODELS_DIR`、`LLAMA_BIN_DIR`。

## 常用命令

```bash
python -m kernprobe roofline --profile inferpeak.json --trace ops.json --backend cuda
python -m kernprobe receipt --model model.gguf --run run.json --run-key fused --metadata metadata.json --out candidate.json
python -m kernprobe receipt-diff --base baseline.json --target candidate.json --context 4 --fail-on-mismatch
python -m kernprobe quality-diff --base base-logits.json --target candidate-logits.json --out quality.json --md quality.md
```

## 算子差分验证

`verify-ops` 使用可复现的合成张量，无需模型文件。线性算子默认通过 ComfyUI-FusionRT 扩展调用原生实现。运行前，确保 Python 能导入 ComfyUI 和编译后的 `fusionrt_comfy`。注意力算子需要导出 `fusionrt_ops_attention_*_v1` 接口的动态库，或 fusionrt 的 `fusionrt_attention_bench` 测试库。构建参数见[英文说明](README.md#operator-differential-verification)。

```bash
python -m kernprobe verify-ops linear --device cuda --out linear.json
python -m kernprobe verify-ops attention --device cuda --library path/to/fusionrt_attention_bench.dll --out attention.json
```

- **线性算子**：覆盖 `Q4_K`、`Q4_KA`、`Q5_KA`、`Q6_K`、`NVFP4` 和 FP16/BF16 激活。FP32 参考使用独立解码的权重，以及算子内部量化前的激活。
- **注意力算子**：覆盖头维度 64 和 128、FP16/BF16、原生精度和 `int8_qk` 模式，默认序列长度为 73、513、4097。FP32 参考不量化 Q/K，也不屏蔽任何键。可用 `--kv-len` 测试交叉注意力，用 `--layout blhd` 测试非连续输入。
- **报告**：`--out` 写入 JSON 文件，`--json` 将 JSON 写入标准输出，并将摘要写入标准错误。报告包含 `rel_l2`、`max_abs`、`cosine`、`snr_db`、精度阈值和误差最大元素的坐标。退出码 `0` 表示全部通过，`1` 表示用例失败或报错，`2` 表示命令或配置有误。

`verify-ops` 要求内置目标和自定义目标的输出设备、数据类型与输入一致。完成数值比较的用例会报告实际输出设备和数据类型。

## WebUI 与安全说明

`python -m kernprobe ui` 默认仅监听本地回环地址（`127.0.0.1`）。如确需远程访问，请配置访问令牌 `KERNPROBE_UI_AUTH_TOKEN`、TLS 证书与私钥（`--tls-cert`、`--tls-key`），以及在通过外部域名访问时设置 `KERNPROBE_UI_ALLOWED_HOST`：

```bash
python -m kernprobe ui --host 0.0.0.0 --tls-cert server-chain.pem --tls-key server-key.pem --no-open
```

请确保 `KERNPROBE_DATA_DIR` 与 `KERNPROBE_MODELS_DIR` 目录仅对受信任的本地账户可写。

## License

MIT（见 [LICENSE](LICENSE)）
