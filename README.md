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

- **用户工作台（/workbench）**
  - 选择知识库 
  - 选择模型（Baseline / SFT / DPO）
  - 选择回答模式（严格知识库 / 知识库优先 / 纯大模型）
  - 上传并入库（PDF / 图片 / 音频 / 视频 / Markdown）
  - 问答 → 引用证据展示

- **后端服务层**
  - FastAPI 主服务（:6008）
  - Qwen Baseline 推理服务（:6009）
  - Qwen SFT 推理服务（:6010）
  - Qwen DPO 推理服务（:6011）

- **数据与存储层**
  - PostgreSQL（业务数据）
  - Milvus（向量检索）
  - Redis（缓存 / 队列）
  - S3 对象存储（原始文件 / 处理结果 / checkpoint）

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

```text
mmrag/
├── app/
│   ├── api/routes/           # FastAPI 路由
│   ├── core/                 # 统一配置管理
│   ├── db/                   # 数据库会话
│   ├── models/               # SQLAlchemy ORM
│   ├── schemas/              # Pydantic schemas
│   ├── services/             # 核心业务逻辑 (OCR, ASR, RAG, 等)
│   │   └── processors/       # 多模态解析器
│   └── platform/             # 前端模板与静态资源
│       ├── static/style.css
│       └── templates/        # Jinja2 页面
├── qwen_infer_service/       # 独立 Qwen 推理服务
├── training/
│   ├── sft/                  # SFT 训练脚本
│   └── dpo/                  # DPO 训练脚本
├── scripts/                  # 数据库初始化、评测、测试脚本
├── data/                     # SFT/DPO/Eval 数据集
├── outputs/                  # LoRA Adapter 权重输出
├── reports/                  # 训练与评测日志
├── configs/                  # 运行时配置
├── .env                      # 环境变量
└── README.md
