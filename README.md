<div align="center">
  <img src="docs/assets/banner.svg" alt="FaceAlbumManager" width="100%" />
</div>

# FaceAlbumManager

**本地优先、GPU 加速的人脸相册管理与人工复核平台。**

把散落在硬盘里的家庭照片、视频和归档素材变成可检索的「人物相册」：本地检测人脸、聚类成人物、
用人工复核修正误判，并把复核结果沉淀成可评估、可回滚的私有模型。

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-CUDA%20%7C%20CPU-005ced?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Vue 3](https://img.shields.io/badge/Vue-3-42b883?logo=vue.js&logoColor=white)](https://vuejs.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e.svg)](LICENSE)
[![Offline](https://img.shields.io/badge/network-not%20required-6b7280)](SECURITY.md)

[快速开始](#快速开始) ·
[核心能力](#核心能力) ·
[架构](#架构) ·
[命令行](docs/CLI.md) ·
[HTTP API](docs/API.md) ·
[FAQ](docs/FAQ.md)

---

## 为什么是它

大多数「人脸相册」要么把照片上传到云端，要么给出一个黑盒结果，错认了也没法纠正。
FaceAlbumManager 反过来做：

- **数据不离开本机。** 没有账号、没有遥测、没有出站请求；模型、缩略图、特征向量和数据库全部在本地。
- **人始终在回路里。** 聚类只是建议，确认、拒绝、合并、拆分、改名都由你决定，而且大多可以撤销。
- **模型可以评估。** 每次导出都是有版本的索引快照，配合 holdout、校准和对照报告判断它到底变好了没有。
- **误判看得见。** 混淆人物对会被整理成可复核的 HTML/JSON 包，改完再安全地写回数据库。

## 核心能力

### 媒体与人脸

- 多媒体库管理：启用/停用、单库扫描、库级统计。
- 增量扫描：按 `sha256` + `mtime` 跳过未变文件，重扫安全且不丢人工标注。
- 支持图片 `jpg / jpeg / png / webp / bmp / heic`，视频 `mp4 / mkv / avi / mov`（按 `frame_interval_sec` 抽帧）。
- InsightFace `buffalo_l`：SCRFD 检测 + ArcFace 512 维归一化特征；CUDA 优先，自动回退 CPU。
- 缺模型包时退回 OpenCV Haar 检测（只有人脸框，不做聚类），应用照常启动。

### 聚类与人物管理

- DBSCAN 批量聚类 + 质心增量匹配，新照片不必全量重算。
- 人物合并、拆分、改名、隐藏；人脸在不同人物之间移动。
- 复核状态：`pending` / `confirmed`，确认后进入私有模型索引。
- 媒体复核队列（`unreviewed` / `has_face` / `no_face`）与「未归属人脸」队列。

### 人工复核与模型治理

- 混淆对复核：导出 HTML/JSON 复核包 → 编辑决策文件 → dry-run → 应用。
- 私有模型门禁：就绪度、质量计划、修复队列、复核 TODO 与进度。
- 人脸索引与轻量分类器的版本快照、差异预览、独立回滚（分类器不会被人脸索引「顺带」恢复）。
- 评估流水线：确定性 holdout、阈值/间隔扫描校准、报告对比、困难负样本导出。

### 可靠的本地工程

- 分层备份：每日 + 每周保留策略，扫描/迁移/训练/破坏性操作前自动快照。
- 可撤销的成员变更（`user_operation` 审计 + undo）。
- 后台任务：进度、暂停、恢复、取消、重试。
- 启动器自动探测端口、复用健康实例、验证首页与静态资源，并写入 `data/server.json`。
- 只读诊断：`startup_doctor`、`/api/system/diagnostics`。
- 计算器外观的解锁页：输入访问码后进入应用（防窥屏，而非权限系统）。

## 快速开始

### 环境要求

| 项目 | 要求 |
| --- | --- |
| Python | 3.10 – 3.12（推荐 3.11） |
| 操作系统 | Windows 10/11、Linux、macOS |
| 内存 | 建议 8 GB 以上 |
| GPU | 可选。NVIDIA + CUDA 12 时自动启用 `CUDAExecutionProvider` |
| 磁盘 | 预留缩略图与特征缓存空间（约为媒体体积的 5%–10%） |

### Windows

```bat
git clone <your-fork-url> face-album-manager
cd face-album-manager

setup.bat        :: 创建 .venv，安装核心依赖 + InsightFace（CPU）
:: 或：setup-gpu.bat   :: NVIDIA GPU 推理

run.bat
```

`run.bat` 会先做只读端口预检，再启动服务并打开浏览器。控制台会打印首次生成的访问码。

### Linux / macOS

```bash
git clone <your-fork-url> face-album-manager
cd face-album-manager
chmod +x setup.sh run.sh
./setup.sh
./run.sh
```

### 准备模型

仓库不包含人脸模型权重。下载 InsightFace 的 `buffalo_l` 模型包并解压到：

```text
models/buffalo_l/
├── det_10g.onnx
├── w600k_r50.onnx
└── (可选) 2d106det.onnx / genderage.onnx / 1k3d68.onnx
```

只保留检测与识别两个模块时启动最快。详见 [models/README.md](models/README.md)。

### 首次使用

首次启动时媒体库为空，应用不会查找本机相册，也不会扫描任何照片目录。

1. 浏览器打开 `http://127.0.0.1:8765`，看到的是一个计算器。
2. 输入控制台打印的 6 位访问码，按 `=` 解锁（口令可在 `config/config.json` 修改）。
3. 打开「媒体库」，手动选择或输入要整理的目录，点击「添加」。要将这个库纳入批量扫描，可以勾选「启用」。
4. 在该库右侧点击「扫描」并确认。扫描完成后进入「人物」，确认、合并或重命名聚类。
5. 在「复核」里处理未归属人脸与混淆对。
6. 在「私有模型」里导出索引、评估、校准并查看就绪度。

## 安装方式对比

| 方式 | 命令 | 适合 |
| --- | --- | --- |
| 核心运行时 | `pip install -r requirements.txt` | 只浏览/扫描，不装人脸栈 |
| CPU 人脸栈 | `pip install -r requirements-face.txt` | 大多数用户 |
| GPU（Windows） | `setup-gpu.bat` | NVIDIA 显卡，追求扫描速度 |
| 开发环境 | `pip install -r requirements-dev.txt` | 跑测试、改代码 |

> `onnxruntime` 与 `onnxruntime-gpu` 不能共存。`setup-gpu.bat` 会先装 GPU 版，再用
> `--no-deps` 安装 `insightface`，避免它把 CPU 版 onnxruntime 装回来。

## 配置

配置位于 `config/config.json`，首次启动自动生成，**不纳入版本控制**。常用项：

```json
{
  "password": "",
  "frame_interval_sec": 3.0,
  "max_workers": 2,
  "auto_scan_on_startup": false,
  "clustering": {
    "dbscan_eps": 0.38,
    "min_samples": 2,
    "named_match_similarity": 0.62
  },
  "insightface": {
    "model_name": "buffalo_l",
    "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "allowed_modules": ["detection", "recognition"]
  }
}
```

访问码留空时会随机生成。启动扫描默认关闭；如果希望今后在启动时扫描，先在「媒体库」中手动添加并启用需要的库，再把 `auto_scan_on_startup` 设为 `true`。没有启用的库时，开启此项也不会扫描。

完整字段、保留策略、环境变量（`FAM_DATA_DIR`、`FAM_PASSWORD`、`FAM_PORT` 等）见
[配置文档](docs/CONFIGURATION.md)。

## 使用流程

```text
添加媒体库 ──► 扫描 ──► 检测 + 特征 ──► 聚类 ──► 人工复核 ──► 命名/合并
                                                     │
                                     私有模型索引 ◄──┘
                                          │
                          导出 ──► 评估 / 校准 / 对照 ──► 就绪度门禁
                                          │
                                    版本快照与回滚
```

| 阶段 | 你会看到 | 可以做什么 |
| --- | --- | --- |
| 扫描 | 任务进度、每文件错误 | 暂停 / 恢复 / 取消 / 重试 |
| 聚类 | 人物卡片、未归属人脸 | 合并、拆分、移动、隐藏 |
| 复核 | 待确认人脸、混淆对 | 确认、拒绝、导出复核包 |
| 命名 | 自动名 `Person_###` | 改名、标记别名组 |
| 模型 | 索引版本、分类器版本 | 导出、评估、校准、回滚 |
| 运维 | 备份、诊断、操作日志 | 快照、prune、撤销 |

## 命令行

```bash
# 查看私有模型就绪度与修复建议
face_model.bat readiness
face_model.bat quality-plan
face_model.bat repair-queue

# 导出索引 / 评估 / 校准
face_model.bat export
face_model.bat holdout --input D:\labeled --max-files 100 --per-person 2
face_model.bat evaluate --input D:\labeled --max-files 100
face_model.bat calibrate --input D:\labeled --max-files 100
face_model.bat compare-evaluations --baseline old.json --candidate new.json

# 标注文件夹训练
train_faces.bat "D:\labeled" --preflight
train_faces.bat "D:\labeled" --max-files 30

# 服务状态
status.bat
stop.bat
```

完整参数、退出码与安全语义见 [命令行文档](docs/CLI.md)。

## HTTP API

服务默认监听 `127.0.0.1:8765`，Swagger UI 位于 `/docs`。

| 分组 | 代表端点 |
| --- | --- |
| 系统 | `/api/health`、`/api/status`、`/api/system/diagnostics` |
| 媒体库 | `/api/libraries`、`/api/libraries/{id}/actions/scan` |
| 人物 | `/api/clusters`、`/api/persons/{id}`、`/api/faces/move` |
| 复核 | `/api/workbench/review-queue`、`/api/media/review` |
| 私有模型 | `/api/face-model/status`、`/api/face-model/readiness`、`/api/face-model/versions` |
| 混淆复核 | `/api/face-model/confusions/*` |
| 评估训练 | `/api/evaluation/*`、`/api/training/*` |
| 备份 | `/api/backups`、`/api/backup/database` |

完整清单见 [API 文档](docs/API.md)。

## 架构

```mermaid
flowchart LR
    B["浏览器<br/>Vue 3 + Element Plus"] -->|"/api/*"| A["FastAPI<br/>app/main.py"]
    A --> R["API 路由<br/>api/"]
    A --> S["服务层<br/>scanner · face_engine · clustering<br/>person_index · evaluation · training"]
    A --> T["TaskManager<br/>线程池任务"]
    S --> D[("SQLite<br/>data/app.db")]
    S --> C["cache/<br/>缩略图 · 人脸图 · 抽帧 · 特征"]
    S --> M["models/buffalo_l<br/>ONNX"]
    S --> X["exports/<br/>评估 · 校准 · 复核包"]
    D --> K["data/backups<br/>分层快照"]
```

单进程、单用户、无外部依赖。`app.serve` 负责端口探测、健康校验与状态落盘；
`app/main.py::create_app()` 在每个进程中只构建一次数据库、缓存与服务，并挂到 `app.state`。

更细的请求生命周期、扫描管线与并发模型见 [架构文档](docs/ARCHITECTURE.md)。

## 目录结构

```text
face-album-manager/
├── app/
│   ├── api/            # REST 路由
│   ├── core/           # 配置、路径、运行时引导
│   ├── models/         # 数据库与迁移
│   ├── services/       # 扫描、人脸、聚类、评估、训练、备份
│   ├── tasks/          # 后台任务管理
│   ├── tools/          # CLI：face_model / labeled_train / project_control / startup_doctor
│   └── ui/static/      # Vue 3 单页应用与 vendored 前端资源
├── config/             # config.example.json（真实配置被 gitignore）
├── docs/               # 架构 / API / CLI / 配置 / 数据模型 / FAQ
├── models/             # 模型放置说明（权重不入库）
├── scripts/            # smoke_test.py
├── tests/              # unittest 测试套件
├── run.bat / setup.bat / setup-gpu.bat / service.bat / status.bat / stop.bat
├── face_model.bat / train_faces.bat
├── run.sh / setup.sh
└── requirements*.txt
```

## 数据与隐私

| 路径 | 内容 | 是否入库 |
| --- | --- | --- |
| `data/app.db` | 媒体、人脸、人物、训练与操作记录 | 否 |
| `data/backups/` | SQLite 快照 | 否 |
| `data/face_model/` | 索引/分类器版本与事件日志 | 否 |
| `cache/` | 缩略图、人脸图、抽帧、特征向量 | 否 |
| `exports/` | 评估、校准、复核包 | 否 |
| `logs/` | 启动与训练日志 | 否 |
| `models/buffalo_l/` | ONNX 权重 | 否 |
| `config/config.json` | 本地配置与访问码 | 否 |

删除 `data/`、`cache/`、`exports/`、`logs/` 即回到全新状态；媒体原文件永远只读，
应用不会移动、重命名或删除你的照片。安全模型与加固建议见 [SECURITY.md](SECURITY.md)。

## 性能与规模

- 面向**数万级**媒体文件的本地相册设计：SQLite + 磁盘特征向量 + 批处理，避免把大矩阵塞进内存。
- 视频按帧采样，长视频优先调大 `frame_interval_sec`；磁盘 IO 是主要瓶颈时降低 `max_workers`。
- 重扫是增量的：未变文件直接跳过，已确认标注不会丢失。
- 进度、错误与耗时都可在任务面板和 `task_error` 表中查看。

## 路线图

- [ ] 一键模型包下载与校验（离线校验和）
- [ ] Docker / Compose 部署（含 GPU passthrough 示例）
- [ ] 照片去重、视频去重插件（`app/plugins` 已预留槽位）
- [ ] 本地 OCR 与物体检测插件
- [ ] 多语言 UI（当前为简体中文）
- [ ] 网络媒体库（WebDAV / SMB）只读挂载
- [ ] 可选的 LAN 模式与反向代理鉴权模板

## 贡献

欢迎 issue 与 PR。开始之前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。提交前至少跑通：

```bash
python -m unittest discover -s tests -t . -v
python scripts/smoke_test.py
```

## 许可证

[MIT](LICENSE)。模型权重的版权与许可归 InsightFace 项目所有，请遵守其上游条款。

## 致谢

- [InsightFace](https://github.com/deepinsight/insightface) — SCRFD 检测与 ArcFace 特征
- [ONNX Runtime](https://onnxruntime.ai/) — CPU/CUDA 推理
- [FastAPI](https://fastapi.tiangolo.com/) · [Uvicorn](https://www.uvicorn.org/)
- [Vue 3](https://vuejs.org/) · [Element Plus](https://element-plus.org/)
- [scikit-learn](https://scikit-learn.org/) — DBSCAN 与轻量分类器
- [OpenCV](https://opencv.org/) · [Pillow](https://python-pillow.org/) · [pillow-heif](https://github.com/bigcat88/pillow_heif)
