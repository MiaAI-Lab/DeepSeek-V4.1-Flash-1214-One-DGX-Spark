# DeepSeek-V4.1-Flash-1214 · One NVIDIA DGX Spark FE

English: this fork adds a CUDA model-load acceleration patch and latency-based Hugging Face / ModelScope checkpoint download selection. Installation steps are in Chinese below.

---

## 安装（适用于 `main` 分支）

### 1. 前置条件

- 一台 NVIDIA DGX Spark FE，驱动正常：`nvidia-smi -L`
- Ubuntu headless 模式：禁用桌面 / Xorg / GDM，使用 `multi-user.target`
- 已安装并运行 [`spark-attic`](https://github.com/bertholomus/spark-attic)，且 `kho=off` 在 `/proc/cmdline`
- Docker 与 NVIDIA Container Toolkit；当前用户可直接运行 `docker info`
- 首次拉取约需 `500 GiB` 可用空间：EXL3 权重约 `109 GiB`，Engram 原始分片与打包分片各约 `189 GiB`
- 下载 CLI：运行 `./scripts/prepare-tp1.sh --install-cli`，在隔离 venv 中安装 `hf` 与 `modelscope` 并软链到 `~/.local/bin`；确保 `export PATH="$HOME/.local/bin:$PATH"` 生效
- 脚本自动检测已安装的下载命令：`MODEL_SOURCE=auto` 只从已安装的源里按探测时延选更快的；显式指定 `hf` / `modelscope` 时同样会校验命令是否存在
- Engram 分片优先复用本地完整副本：`MODEL_DIR/engram-src`、`MODEL_DIR`、`~/Downloads/llm/DeepSeek-V4.1-Flash-1214`，都齐全才不下载；也可显式设 `ENGRAM_SOURCE_DIR`

主机准备：

```bash
sudo systemctl set-default multi-user.target
sudo reboot

echo "vm.watermark_boost_factor=0" | sudo tee /etc/sysctl.d/90-watermark-boost.conf
sudo sysctl --system
echo 1 | sudo tee /proc/sys/vm/compact_memory
```

### 2. 获取配方

`main` 分支已包含模型加载加速 patch 和自动选源支持，无需切换分支：

```bash
git clone https://github.com/edisonchan/DeepSeek-V4.1-Flash-1214-One-DGX-Spark.git
cd DeepSeek-V4.1-Flash-1214-One-DGX-Spark
```

### 3. 可选：自动选源冒烟测试

```bash
./scripts/prepare-tp1.sh --smoke-download
```

该命令只探测 Hugging Face / ModelScope 时延，并从更快的源下载一个小文件；不会构建镜像，也不会启动服务。

模型默认下载到 `~/Downloads/llm/DeepSeek-V4.1-Flash-1214-One-DGX-Spark/`，下载前会打印实际路径。首次运行会把该路径写入仓库根目录的 `.env`（已被 gitignore），下次启动自动读取，无需重复指定：

```bash
MODEL_DOWNLOAD_DIR=/your/path ./start.sh   # 自定义下载目录
MODEL_DIR=/your/path ./start.sh            # 直接指定完整模型目录（最高优先级）
```

默认 `MODEL_SOURCE=auto`。可覆盖：

```bash
MODEL_SOURCE=hf ./start.sh
MODEL_SOURCE=modelscope ./start.sh
MODELSCOPE_REPO=<owner>/<repo> ./start.sh
```

### 4. 首次启动

```bash
./start.sh
```

`start.sh` 会自动调用 `scripts/prepare-tp1.sh`：构建镜像、应用 `zig/patches-upstream/` 中的 patch、准备权重、打包 Engram 分片、生成 Triton AOT 资源。首次启动耗时较长。

### 4.1 免 cache 直读（不构建资产、不打包 Engram）

```bash
./start-nocache.sh
```

该路线不运行 `scripts/prepare-tp1.sh`，不打包 Engram 分片，也不写 `rope.bin` 或任何大文件：RoPE 表与 Engram token map 由引擎在内存生成，Engram 行直接从 `ENGRAM_SOURCE_DIR` 的 FP8 源 safetensors（`model-00047-of-00048.safetensors` / `model-00048-of-00048.safetensors`）按偏移 O_DIRECT 直读。镜像内只读挂载的 `/opt/dsv41-assets`（143 个 Triton AOT cubin 与 draft 校准 JSON）由 `prepare-tp1.sh` 第 5b 步烘入。`./start-nocache.sh restart` 重启服务。

清空缓存（`./clean-cache.sh` 选 8，再 `bash ~/Downloads/clearmem.sh`）后实测：模型 `loaded in 17.9 s`（weights 14.95 s），缓存目录仅 28 KB；greedy 输出与带 cache 路径逐字符一致，4 路并发与约 9k token 长提示正常。带 cache 的 `./start.sh` 路线保持不变。

使用 DERISKED 权重：

```bash
DERISKED=1 ./start.sh
```

关闭自动下载：在 `scripts/local.sh` 设置 `AUTO_DOWNLOAD=0` 并指定 `MODEL_DIR`。

### 5. 验证

```bash
curl -s http://localhost:8888/v1/models
docker logs -f dsv41-1017-exl3-tf
```

构建日志应出现：

```text
applying /opt/tf-patches-upstream/0107-dsv41-load-acceleration.patch
```

启动日志应出现 `loaded in Xs`。清空 page cache 后，带 cache 路径模型加载约 `14 s`；免 cache 直读约 `18 s`（weights 约 15 s）；未应用 patch 时约 `242.8 s`。

### 6. 运维

```bash
./start.sh restart
./start-nocache.sh restart
./stop.sh
./clean-cache.sh
docker logs -f dsv41-1017-exl3-tf
```

API 地址：`http://<spark-address>:8888/v1`。  
默认模型名：`DeepSeek-V4.1-Flash-1214`。

### 7. 常见问题

- `MODEL_DIR does not exist`：先下载权重，或设置 `MODEL_DIR` 后重跑 `./scripts/prepare-tp1.sh`。
- `PermissionError`：把 `HF_CACHE` 设到当前用户可写目录，例如 `$HOME/.cache/dsv41-hf`。
- `PoolDoesNotFit` / OOM：停止其他内存占用；必要时用 `VISION=0 ./start.sh restart` 或降低 `POOL_TOKENS`。
- 修改 patch 或 `PREFILL_ROWS` 后：执行 `./scripts/prepare-tp1.sh --rebuild` 再重启。

---

## 致谢与协议

本 fork 严格保留上游协议与署名。项目自身代码按 Apache-2.0 授权，详见 [`LICENSE`](LICENSE)、[`NOTICE`](NOTICE) 和 [`CREDITS.md`](CREDITS.md)。

感谢上游：

- [TensorFold](https://github.com/ashhart/TensorFold) — Ash Hart 及贡献者，Apache-2.0
- [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) — DeepSeek，MIT
- [MiaAI-Lab 上游配方](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) — Apache-2.0
- [ExLlamaV3](https://github.com/turboderp-org/exllamav3) — turboderp，MIT
- [spark-attic](https://github.com/bertholomus/spark-attic) — bertholomus
- NVIDIA DGX Spark 与 PyTorch 基础镜像
