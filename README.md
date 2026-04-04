<MARKDOWN>
# MMRAG — 企业级多模态知识库问答与训练平台
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10-blue" />
  <img src="https://img.shields.io/badge/PyTorch-2.1.2-red" />
  <img src="https://img.shields.io/badge/Qwen2.5--VL-3B-green" />
  <img src="https://img.shields.io/badge/Milvus-2.4-purple" />
  <img src="https://img.shields.io/badge/License-MIT-yellow" />
</p>
## 📖 项目简介
MMRAG 是一个端到端的多模态企业知识库问答与模型训练平台。
系统支持 **PDF、图片、音频、视频、Markdown** 等多种文件格式的自动解析与入库，通过 OCR、ASR、视频关键帧抽取等技术将非结构化多模态内容统一转化为可检索知识单元，基于 **Milvus** 向量数据库构建多知识库隔离的 **RAG 检索增强问答体系**，并通过 **Qwen2.5-VL-3B-Instruct** 大模型实现基于证据的智能问答。
项目同时包含完整的 **LoRA + SFT 微调** 和 **DPO 偏好对齐** 训练闭环，以及 **baseline / SFT / DPO** 三方对比评测体系。
---
## 🏗️ 系统架构
用户工作台（/workbench）
├─ 选择知识库
├─ 选择模型（Baseline / SFT / DPO）
├─ 选择回答模式（严格知识库 / 知识库优先 / 纯大模型）
├─ 上传并入库（PDF / 图片 / 音频 / 视频 / Markdown）
└─ 问答 → 引用证据展示

后端服务层
├─ FastAPI 主服务（:6008）
├─ Qwen Baseline 推理服务（:6009）
├─ Qwen SFT 推理服务（:6010）
└─ Qwen DPO 推理服务（:6011）

数据与存储层
├─ PostgreSQL（业务数据）
├─ Milvus（向量检索）
├─ Redis（缓存 / 队列）
└─ S3 对象存储（原始文件 / 处理结果 / checkpoint）

<TEXT>
---
## ✨ 核心功能
### 多模态数据处理
- **PDF**：PyMuPDF 文本抽取 + 页图渲染 + RapidOCR
- **图片**：RapidOCR 文字识别
- **音频**：OpenAI Whisper ASR 转写
- **视频**：ffmpeg 音轨提取 + Whisper ASR + 关键帧抽取 + 关键帧 OCR
- **Markdown / TXT**：文本清洗 + chunk 切分
- 所有模态统一转化为 `chunks`，写入 PostgreSQL 和 Milvus
### RAG 检索增强问答
- **Dense Retrieval**：BGE-M3 向量检索（Milvus HNSW）
- **Lexical Retrieval**：PostgreSQL 词法匹配
- **Hybrid Fusion**：RRF 融合排序
- **Query Rewrite**：自动扩展查询变体
- **Document Focus**：根据问题自动聚焦最相关文档
- **Rerank**：规则化 source boost + 精确短语匹配 + 数字命中加权
- **引用证据**：每条回答附带可预览的来源引用
### 多策略回答引擎
- **严格知识库模式**（kb_strict）：只依据知识库证据回答，证据不足就拒答
- **知识库优先模式**（kb_preferred）：优先知识库，未命中时允许大模型通用补充
- **纯大模型模式**（llm_only）：不依赖知识库，直接由模型回答
- **精确抽取模式**：FAQ 问答块抽取、技术字段（端口/账号/密码/地址）规则化优先抽取
### 模型训练与版本治理
- **LoRA + SFT**：基于 Qwen2.5-VL-3B-Instruct 的指令微调
- **DPO**：偏好对齐训练（chosen / rejected）
- **三版本管理**：Baseline / SFT / DPO 独立部署，运行时一键切换
- **评测闭环**：检索评测（Hit@k / MRR） + 回答评测（pass_rate / citation_pass / keyword_recall） + 三方对比
### 多知识库管理
- 创建 / 删除知识库
- 每个知识库独立上传、检索、问答
- 知识库就绪状态实时展示
- 资产预览 / 重新入库 / 删除
### 企业级工作台
- 单页工作台主入口（/workbench）
- 模型选择 + 回答模式选择
- 知识库状态面板
- 对话窗口 + 引用证据区
- 资产管理表
- Dashboard / 模型中心 / 任务中心（管理员后台）
---
## 📁 项目结构
mmrag/
├── app/
│   ├── api/routes/           # FastAPI 路由
│   │   ├── assets.py
│   │   ├── health.py
│   │   ├── indexing.py
│   │   ├── kbs.py
│   │   ├── rag.py
│   │   ├── search.py
│   │   └── workbench.py
│   ├── core/
│   │   └── config.py         # 统一配置管理
│   ├── db/
│   │   ├── base.py
│   │   └── session.py
│   ├── models/               # SQLAlchemy ORM
│   │   ├── asset.py
│   │   ├── asset_page.py
│   │   ├── asset_segment.py
│   │   ├── chunk.py
│   │   ├── ingest_job.py
│   │   └── knowledge_base.py
│   ├── schemas/              # Pydantic schemas
│   ├── services/             # 核心业务逻辑
│   │   ├── answer_extractor.py
│   │   ├── answer_policy.py
│   │   ├── asr.py
│   │   ├── embedding.py
│   │   ├── health.py
│   │   ├── indexing.py
│   │   ├── ingest.py
│   │   ├── lexical_search.py
│   │   ├── media.py
│   │   ├── milvus_store.py
│   │   ├── ocr.py
│   │   ├── qwen_client.py
│   │   ├── query_rewrite.py
│   │   ├── rag.py
│   │   ├── rag_answer.py
│   │   ├── rerank.py
│   │   ├── retrieval.py
│   │   ├── runtime_config.py
│   │   ├── storage.py
│   │   └── text_chunks.py
│   │   └── processors/
│   │       ├── audio_processor.py
│   │       ├── image_processor.py
│   │       ├── pdf_processor.py
│   │       ├── text_processor.py
│   │       └── video_processor.py
│   ├── platform/             # 前端模板与静态资源
│   │   ├── routes.py
│   │   ├── static/style.css
│   │   └── templates/
│   │       ├── base.html
│   │       ├── dashboard.html
│   │       ├── models.html
│   │       ├── tasks.html
│   │       └── workbench.html
│   └── main.py
├── qwen_infer_service/       # 独立 Qwen 推理服务
│   ├── app.py                # Baseline 推理
│   └── app_lora.py           # SFT / DPO LoRA 推理
├── training/
│   ├── sft/
│   │   └── train_qwen_vl_lora.py
│   └── dpo/
│       └── train_qwen_dpo.py
├── scripts/
│   ├── infra_check.py
│   ├── init_db.py
│   ├── init_milvus.py
│   ├── reindex_chunks.py
│   ├── migrate_multikb.py
│   ├── migrate_asset_index_status.py
│   ├── bootstrap_bucket.py
│   ├── build_sft_grounded_seed.py
│   ├── build_sft_multimodal_seed.py
│   ├── merge_sft_seed_mix.py
│   ├── check_sft_seed_mix.py
│   ├── build_dpo_seed.py
│   ├── check_dpo_seed.py
│   ├── eval_retrieval.py
│   ├── eval_rag.py
│   ├── eval_rag_with_endpoint.py
│   ├── compare_rag_reports.py
│   └── compare_rag_three_way.py
├── data/
│   ├── sft/                  # SFT 训练数据
│   ├── dpo/                  # DPO 训练数据
│   └── eval/                 # 评测数据
├── outputs/
│   ├── sft/                  # SFT adapter 输出
│   └── dpo/                  # DPO adapter 输出
├── reports/
│   ├── sft/                  # 训练日志
│   ├── dpo/
│   └── eval/                 # 评测报告
├── configs/
│   └── runtime.json          # 运行时模型配置
├── .env                      # 环境变量（不入库）
├── .env.example
├── .gitignore
└── README.md

<TEXT>
---
## 🚀 快速开始
### 环境要求
- Python 3.10
- CUDA 11.8+ / RTX 4090 24GB
- PostgreSQL 16
- Redis 7
- Milvus 2.4
- S3 兼容对象存储
- ffmpeg
### 1. 克隆项目
```bash
git clone https://github.com/lurk111/mmrag.git
cd mmrag
2. 创建环境
主服务环境（mmrag）
<BASH>
conda create -n mmrag python=3.10 -y
conda activate mmrag
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118
pip install fastapi uvicorn[standard] pydantic-settings python-dotenv python-multipart \
  sqlalchemy alembic psycopg[binary] redis pymilvus boto3 botocore httpx \
  transformers==4.44.2 accelerate==0.33.0 sentencepiece huggingface_hub==0.24.6 \
  numpy==1.26.4 opencv-python-headless==4.10.0.84 pillow pymupdf \
  rapidocr-onnxruntime openai-whisper jinja2 aiofiles gradio
推理服务环境（qwenserve）
<BASH>
conda create -n qwenserve python=3.10 -y
conda activate qwenserve
pip install torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2 --index-url https://download.pytorch.org/whl/cu118
pip install fastapi uvicorn pydantic httpx \
  transformers==4.51.3 huggingface_hub==0.30.2 accelerate==0.34.2 \
  sentencepiece peft==0.14.0 modelscope
3. 配置 .env
<BASH>
cp .env.example .env
# 编辑 .env 填入 PostgreSQL / Redis / Milvus / S3 配置
4. 初始化数据库
<BASH>
conda activate mmrag
python -m scripts.init_db
python -m scripts.migrate_multikb
python -m scripts.migrate_asset_index_status
5. 初始化 Milvus
<BASH>
python -m scripts.init_milvus --drop-old
6. 下载模型
Embedding 模型（BGE-M3）
<BASH>
# 通过 HF 镜像或 ModelScope 下载到本地
# 路径配置在 .env: EMBEDDING_MODEL_PATH
Qwen2.5-VL-3B-Instruct
<BASH>
conda activate qwenserve
python -c "
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen2.5-VL-3B-Instruct',
    local_dir='/path/to/models/Qwen__Qwen2.5-VL-3B-Instruct')
"
7. 启动服务
主服务
<BASH>
conda activate mmrag
uvicorn app.main:app --host 0.0.0.0 --port 6008 --reload
Baseline 推理
<BASH>
conda activate qwenserve
export QWEN_MODEL_PATH=/path/to/models/Qwen__Qwen2.5-VL-3B-Instruct
uvicorn qwen_infer_service.app:app --host 0.0.0.0 --port 6009
SFT 推理
<BASH>
export QWEN_MODEL_PATH=/path/to/models/Qwen__Qwen2.5-VL-3B-Instruct
export QWEN_ADAPTER_PATH=/path/to/outputs/sft/qwen2.5-vl-3b-lora-sft-v1
uvicorn qwen_infer_service.app_lora:app --host 0.0.0.0 --port 6010
DPO 推理
<BASH>
export QWEN_MODEL_PATH=/path/to/models/Qwen__Qwen2.5-VL-3B-Instruct
export QWEN_ADAPTER_PATH=/path/to/outputs/dpo/qwen2.5-vl-3b-lora-dpo-v1
uvicorn qwen_infer_service.app_lora:app --host 0.0.0.0 --port 6011
8. 访问
工作台：http://localhost:6008/workbench
Dashboard：http://localhost:6008/platform
API 文档：http://localhost:6008/docs
📊 评测结果
检索评测
指标	得分
Hit@1	1.0
Hit@3	1.0
Hit@5	1.0
MRR	1.0
RAG 问答评测（三方对比）
模型版本	pass_rate	citation_pass_rate	avg_keyword_recall
Baseline	0.333	0.833	0.500
SFT	1.000	1.000	1.000
DPO	1.000	1.000	1.000
🔧 训练
SFT 训练
<BASH>
conda activate qwenserve
python training/sft/train_qwen_vl_lora.py \
  --model-path /path/to/Qwen2.5-VL-3B-Instruct \
  --train-file data/sft/train_sft_seed_mix.jsonl \
  --eval-file data/sft/val_sft_seed_mix.jsonl \
  --output-dir outputs/sft/qwen2.5-vl-3b-lora-sft-v1 \
  --max-steps 30 --epochs 3 --learning-rate 5e-5 --grad-accum 2
DPO 训练
<BASH>
python training/dpo/train_qwen_dpo.py \
  --model-path /path/to/Qwen2.5-VL-3B-Instruct \
  --sft-adapter-path outputs/sft/qwen2.5-vl-3b-lora-sft-v1 \
  --train-file data/dpo/train_dpo.jsonl \
  --eval-file data/dpo/val_dpo.jsonl \
  --output-dir outputs/dpo/qwen2.5-vl-3b-lora-dpo-v1 \
  --max-steps 20 --learning-rate 3e-6 --beta 0.1
🌿 分支策略
分支	说明
stage/1-infra-setup	基础设施搭建
stage/2-backend-skeleton	后端骨架
stage/3a-pdf-image-pipeline	PDF / 图片处理
stage/3b-audio-video-pipeline	音频 / 视频处理
stage/4a-milvus-indexing-retrieval	Milvus 检索
stage/4b-rag-orchestration	RAG 编排
stage/4c-qwen-rag-answering	Qwen 问答接入
stage/5a-rag2-retrieval-tuning	检索优化
stage/5b-hybrid-retrieval	Hybrid 检索
stage/6a-eval-benchmark	评测基线
stage/6b-sft-grounded-seed	SFT 数据构建
stage/6b2-multimodal-sft-seed	多模态 SFT 数据
stage/6c2-lora-sft-smoke	SFT 训练
stage/6d2-dpo-smoke	DPO 训练
stage/7e1-multikb-backend	多知识库后端
stage/7f1-workbench-core	工作台核心
main	稳定主分支
📝 License
MIT License

🙏 致谢
Qwen2.5-VL
BGE-M3
Milvus
OpenAI Whisper
RapidOCR
FastAPI
PyMuPDF
