# AIRI Game Data Flywheel (Phase 2)

独立于 AIRI 运行时之外的**多游戏数据采集、闲时上帝视角自动标注、质量门禁、看板抽检与 SASH 训练数据打包**服务，专为 `Qwen/Qwen3.8-27B`（Colab QLoRA 后训练 + `ninfer` NVFP4 推理）设计。

- **不扩词表**：全部动作使用高频 ASCII 文本格式 `ACT ...` 与原生 `<think>...</think>`，完整保留 `Qwen3.8-27B` 的 131K 优化 MTP 投机解码头。
- **数据隔离**：运行时轨迹、图片、SQLite 与导出均落在 `tmp/game-data-flywheel/`，不污染 Git 仓库；抽检包导出至 `tmp/airi-vision-runs/flywheel-<batch-id>/`，直接接入现有视觉测试看板。

## 目录结构

- `config/lumine2_catalog.json`：从 `LumineResearch/Lumine2-data` 精选的 10 款回合制/叙事/重 UI RPG/AVG 子集。
- `config/whitelist_games.json`：本地无侵入白名单游戏配置（宝可梦、杀戮尖塔、魔女-终末之旅、无罪之庭、逆转裁判）。
- **通道 1 — `Lumine2-data` 精选 RPG/AVG 流式收割**：[lumine2_harvester.py](flywheel/collectors/lumine2_harvester.py)
  1. **默认 `--mode remote-range`（零整包下载）**：利用远程非压缩 TAR 支持 `Accept-Ranges: bytes` 特性，先读 512 字节 TAR 目录与事件 JSONL 片段，再通过 HTTP Range 字节流直接打开远程 MP4 仅抽取目标帧——通常只需几十 MB 流量、零大体积临时磁盘占用，并实时打印提取进度与 MB/s。
  2. **可选 `--mode full-tar --workers 8`**：绕过 Windows `hf_xet` 卡 0% 问题，使用可断点续传的多线程 Range 下载整片 TAR 解包后立即删除原包。
  2. `windows_recorder.py`：纯 Win32 非侵入前台白名单录制器（5 Hz 环形缓存 + 30 Hz 键鼠轮询）。
  3. `airi_importer.py`：回流导入 `.codex-artifacts/pokemon-brain-live/` 与已结束的 `*ledger*.jsonl`。
  4. `walkthrough_extractor.py`：对 `tmp/game-data-flywheel/inbox_videos/<genre>/<game_id>/*.mp4` 抽取稳定决策切换点与局部变化点击候选。
- `flywheel/annotator/`：
  - `idle_guard.py`：在使用 `local-ninfer` 时检查无白名单游戏运行且 GPU 空闲。
  - `segmenter.py`：划分 `instant` 步与 `think` 步。
  - `hindsight.py`：上帝视角逆向思考合成（强制去除后见之明剧透）。
  - `quality_gate.py`：语法校验、黑屏检查、死循环过滤、教师置信度门禁与可选局域网 GroundingDINO 复核。
- `flywheel/exporter/`：
  - `dashboard_export.py`：导出看板抽检批次，并将人工审阅结果（`visual-evaluation-review.json`）写回 SQLite。
  - `sash_packer.py`：按 `episode_id` 严格防泄漏切分 train/val，生成 `stage1_instant_{train,val}.jsonl` 与 `stage2_sash_{train,val}.jsonl`（上窗设 `loss: false`）。

## 快速使用

```powershell
$env:PYTHONPATH = "g:\AI\airi\services\game-data-flywheel"

# 1. 初始化目录与 SQLite
python -m flywheel init

# 2. 导入已有宝可梦实机产物
python -m flywheel import-airi

# 3. 预检 / 流式采集 Lumine2-data RPG/AVG 子集（默认 remote-range 模式，无需下完 10GB+ 整包）
python -m flywheel harvest-lumine2 --games octopath_traveler,volcano_princess --dry-run
python -m flywheel harvest-lumine2 --games octopath_traveler,volcano_princess,disco_elysium_the_final_cut --max-shards-per-game 1 --max-episodes-per-shard 2
# 如需抽更多片段可调大 --max-episodes-per-shard 5（0 为整片），或切换多线程整包模式：
# python -m flywheel harvest-lumine2 --games octopath_traveler --mode full-tar --workers 8

# 4. 启动本地游戏白名单录制（平时玩卡牌/AVG/宝可梦时开着即可）
.\services\game-data-flywheel\scripts\start-recorder.ps1

# 5. 或者将卡牌/AVG 实况录像放到 tmp\game-data-flywheel\inbox_videos\<card|avg>\<game_id>\*.mp4 后提取
python -m flywheel extract-video

# 6. 运行自动标注（远程 MiMo 或闲时本地 NInfer）
python -m flywheel annotate --provider remote-mimo --once

# 7. 导出到现有视觉评测看板人工抽检（http://127.0.0.1:4178）
python -m flywheel export-dashboard --batch-id batch-001 --limit 100
# 审阅完成后同步结论回库
python -m flywheel sync-reviews --run-dir g:\AI\airi\tmp\airi-vision-runs\flywheel-batch-001

# 8. 导出 Colab ms-swift 训练包（可选 --tar-out 直接打成单包 TAR）
python -m flywheel export-sash --out g:\AI\airi\tmp\game-data-flywheel\exports\v1 --tar-out g:\AI\airi\tmp\game-data-flywheel\exports\sash_v1.tar

# 9. 常驻后台守护进程（扫描 inbox/AIRI + 闲时标注 + http://127.0.0.1:18095/status）
.\services\game-data-flywheel\scripts\start-flywheel.ps1 -Provider remote-mimo -EnableRecorder
```

## 30 TB Google Drive + Colab 云端扩采、QLoRA 后训练与 `.ninfer` 转换

利用 Google AI Ultra 的 30 TB Google Drive 空间作为持久仓库，Google Colab 运行时只做“算力 + 临时 SSD 缓存”：

- **Drive FUSE 安全规范**：Drive 中只存放未压缩的 `.tar` 分片、SQLite `.backup()` 快照、LoRA checkpoint TAR 和 `.ninfer` 产物；海量 `.jpg` 帧与活跃 SQLite WAL 一律留在 Colab `/content/` 本地盘操作，避免 FUSE I/O 卡死。
- **Secrets**：在 Colab 左侧 **Secrets** 中配置 `HF_TOKEN`（下载 `Qwen/Qwen3.8-27B` 与加速 Hub 拉取）以及可选 `MIMO_TOKEN_PLAN_API_KEY`。切勿将密钥写入仓库或 notebook。

```powershell
# A. 在 Windows 本地一键生成待上传到 MyDrive/airi_flywheel_30tb/ 的增量压缩套件
.\services\game-data-flywheel\scripts\prepare-colab-kit.ps1

# 如需单独打包/还原本地 episode TAR 或做无 WAL 快照：
python -m flywheel pack-episodes --out g:\AI\airi\tmp\game-data-flywheel\drive_upload\bundles\local --prefix local_episodes
python -m flywheel backup-db --out g:\AI\airi\tmp\game-data-flywheel\drive_upload\db\local_flywheel_snapshot.db
python -m flywheel unpack-episodes --tar g:\AI\airi\tmp\game-data-flywheel\drive_upload\bundles\local
```

上传 `tmp\game-data-flywheel\drive_upload\` 内的 `code/`、`bundles/`、`db/`、`notebooks/` 到 Google Drive 目录 `MyDrive/airi_flywheel_30tb/` 后：

1. 用 Colab **CPU High-RAM** 运行 [`colab/01_colab_cpu_harvest_to_drive.ipynb`](colab/01_colab_cpu_harvest_to_drive.ipynb)（不消耗 GPU 配额），按游戏逐批 `remote-range` 扩采并增量回传 `.tar` 与 SQLite 快照到 Drive。
2. 用 Colab **H100 80GB / A100 80GB** 运行 [`colab/02_colab_gpu_qlora_and_ninfer.ipynb`](colab/02_colab_gpu_qlora_and_ninfer.ipynb)：
   - **Stage A（Option 1 零外部 API 离线自标注）**：在隔离虚拟环境 `/content/vllm_venv` 中使用 `vllm` 启动 **`Qwen/Qwen4-35B-A3B-FP8`** 教师模型对待标 `raw` 剧集做逆向思考标注与质量门禁，增量同步 `bundles/annotated/` 与 `db/annotated_flywheel_snapshot.db` 后自动清理教师权重。
   - **Stage B & C（Student QLoRA + `.ninfer` 转换）**：解包 `local + cloud + annotated` TAR -> 导出 SASH 两阶段数据集 -> 对 **`Qwen/Qwen3.8-27B`** 做 2 阶段 QLoRA 微调与 LoRA merge（严格保持 `vocab_size=248320` 与 131K MTP draft head 兼容）-> NVFP4+FP8 量化并调用 `convert_nvfp4.py` 生成回传至 `MyDrive/airi_flywheel_30tb/exports/ninfer/` 的 `.ninfer` 产物。
3. 如需直接微调并部署 **`Qwen/Qwen4-35B-A3B`** 到本机 Basalt 引擎，改用 Colab **H100 80GB（推荐）/ A100 80GB** 运行 [`colab/03_colab_gpu_qwen4_lora_and_basalt.ipynb`](colab/03_colab_gpu_qwen4_lora_and_basalt.ipynb)：
   - `prepare-colab-kit.ps1` 会额外打包纯 Python 转换套件 `code/basalt_converter_kit.tar`（来自 `basalt/tools/`）。
   - `colab/train_qwen4_lora.py` + `colab/run_qwen4_swift.py` 直接基于 **`Qwen/Qwen4-35B-A3B-FP8`** 单卡 80GB 运行 2 阶段 SASH LoRA（将 ~18 GiB PLE n-gram 表固定在主机 CPU RAM；在 A100 `sm_80` 自动启用 W8A16 FP8 Experts 垫片），并将 LoRA 增量零拷贝手术合并回 BF16 稠密分片（`00032..00033`），保留 `vocab_size=248320`、`model.visual.*`、`ple.*` 与 `mtp.*`。
   - `colab/export_qwen4_to_basalt.py` 调用 Basalt 原生 `convert.py` 直接量化打包为 `Qwen4-35B-A3B-AIRI-NVFP4.basalt`，原地附加 `RadixArk/Qwen4-35B-A3B-Dflash2` 投机解码器并回传至 `MyDrive/airi_flywheel_30tb/exports/basalt/`。

## 测试

```powershell
python -m unittest discover -s g:\AI\airi\services\game-data-flywheel\tests -v
```
