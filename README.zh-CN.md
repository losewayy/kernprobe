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

## WebUI 与安全说明

`python -m kernprobe ui` 默认仅监听本地回环地址（`127.0.0.1`）。如确需远程访问，请配置访问令牌 `KERNPROBE_UI_AUTH_TOKEN`、TLS 证书与私钥（`--tls-cert`、`--tls-key`），以及在通过外部域名访问时设置 `KERNPROBE_UI_ALLOWED_HOST`：

```bash
python -m kernprobe ui --host 0.0.0.0 --tls-cert server-chain.pem --tls-key server-key.pem --no-open
```

请确保 `KERNPROBE_DATA_DIR` 与 `KERNPROBE_MODELS_DIR` 目录仅对受信任的本地账户可写。

## License

MIT（见 [LICENSE](LICENSE)）
