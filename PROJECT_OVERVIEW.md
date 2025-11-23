# Deep Research System - 项目概览

## 📋 项目简介

这是一个基于多模态多智能体的深度文献研究系统，使用PaddlePaddle框架实现。系统能够从PDF文档中提取知识、构建知识库，并通过三个协同工作的智能体完成复杂的研究任务。

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────────┐
│                     用户层 (Gradio)                      │
└───────────────────┬─────────────────────────────────────┘
                    │
┌───────────────────┴─────────────────────────────────────┐
│              Deep Research System                        │
│  ┌──────────────────────────────────────────────────┐  │
│  │           Planning Agent (规划智能体)             │  │
│  │   - 问题分解为DAG                                │  │
│  │   - ERNIE-4.5-21B-A3B-Thinking                  │  │
│  └─────────────────┬────────────────────────────────┘  │
│                    │                                     │
│  ┌─────────────────┴────────────────────────────────┐  │
│  │           Search Agent (搜索智能体)              │  │
│  │   - 混合检索 (向量 + 图谱)                       │  │
│  │   - 多模态RAG                                    │  │
│  │   - ERNIE-4.5-VL-28B-A3B                        │  │
│  └─────────────────┬────────────────────────────────┘  │
│                    │                                     │
│  ┌─────────────────┴────────────────────────────────┐  │
│  │         Generation Agent (生成智能体)            │  │
│  │   - 答案生成                                     │  │
│  │   - 报告整合                                     │  │
│  │   - ERNIE-4.5-VL-28B-A3B                        │  │
│  └──────────────────────────────────────────────────┘  │
└───────────────────┬─────────────────────────────────────┘
                    │
┌───────────────────┴─────────────────────────────────────┐
│                    知识库层                              │
│  ┌────────────────┐    ┌──────────────────────────┐   │
│  │  向量存储      │    │    知识图谱               │   │
│  │  - bge-m3     │    │    - NetworkX            │   │
│  │  - Faiss      │    │    - 实体/关系管理        │   │
│  └────────────────┘    └──────────────────────────┘   │
│  ┌──────────────────────────────────────────────────┐  │
│  │              文档处理器                           │  │
│  │  - PaddleOCR                                     │  │
│  │  - PDF解析 (PyMuPDF + pdfplumber)              │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## 📂 目录结构

```
localdocresearcher/
├── agents/                          # 智能体模块
│   ├── __init__.py
│   ├── planning_agent.py           # Planning Agent
│   ├── search_agent.py             # Search Agent
│   └── generation_agent.py         # Generation Agent
│
├── knowledge_base/                  # 知识库模块
│   ├── __init__.py
│   ├── vector_store.py             # 向量存储（Faiss）
│   ├── knowledge_graph.py          # 知识图谱（NetworkX）
│   └── document_processor.py       # 文档处理（OCR + PDF）
│
├── models/                          # 模型封装
│   ├── __init__.py
│   └── ernie_model.py              # ERNIE模型接口
│
├── utils/                           # 工具模块
│   ├── __init__.py
│   ├── config.py                   # 配置管理
│   └── logger.py                   # 日志管理
│
├── data/                            # 数据目录
│   ├── documents/                  # PDF文档
│   ├── vector_db/                  # 向量数据库
│   └── knowledge_graph/            # 知识图谱
│
├── logs/                            # 日志目录
│
├── deep_research_system.py         # 核心系统
├── app.py                          # Gradio Web应用
├── start.py                        # 启动脚本
├── example_usage.py                # 使用示例
│
├── config.yaml                     # 配置文件
├── requirements.txt                # 依赖列表
├── README.md                       # 说明文档
├── quick_start.md                  # 快速开始指南
├── PROJECT_OVERVIEW.md             # 项目概览（本文件）
└── .gitignore                      # Git忽略文件
```

## 🔑 核心组件说明

### 1. Planning Agent (规划智能体)

**文件**: `agents/planning_agent.py`

**功能**:
- 接收用户的复杂研究问题
- 使用深度推理模型分解问题为DAG结构
- 每个DAG节点代表一个原子问题
- 边代表问题间的依赖关系

**核心方法**:
```python
def decompose_question(question: str) -> nx.DiGraph
def get_execution_order(dag: nx.DiGraph) -> List[str]
def visualize_dag(dag: nx.DiGraph) -> str
```

**使用模型**: ERNIE-4.5-21B-A3B-Thinking (128K context)

### 2. Search Agent (搜索智能体)

**文件**: `agents/search_agent.py`

**功能**:
- 执行混合检索（向量检索 + 知识图谱查询）
- 多模态内容提取（图表、公式）
- 上下文工程优化
- 结合前置问题答案优化检索

**核心方法**:
```python
def search(question: str, context: Dict, previous_answers: List) -> Dict
def _hybrid_search(query: str) -> List[Dict]
def _extract_multimodal_content(results: List) -> Dict
def _build_context(...) -> str
```

**使用模型**: ERNIE-4.5-VL-28B-A3B (多模态)

### 3. Generation Agent (生成智能体)

**文件**: `agents/generation_agent.py`

**功能**:
- 基于上下文回答子问题
- 整合所有答案生成最终报告
- 报告格式化（Markdown/HTML）
- 文本摘要

**核心方法**:
```python
def answer_question(question: str, context: str, previous_answers: List) -> str
def generate_report(original_question: str, dag: nx.DiGraph, all_answers: Dict) -> str
def summarize(text: str, max_length: int) -> str
```

**使用模型**: ERNIE-4.5-VL-28B-A3B

### 4. Vector Store (向量存储)

**文件**: `knowledge_base/vector_store.py`

**功能**:
- 基于bge-m3模型的文本嵌入
- Faiss向量索引（支持IVFFlat, HNSW等）
- 高效相似度搜索
- 支持十亿级向量检索

**核心方法**:
```python
def encode_texts(texts: List[str]) -> np.ndarray
def add_documents(documents: List[Dict]) -> None
def search(query: str, top_k: int) -> List[Dict]
def save_index() -> None
```

**技术栈**:
- 嵌入模型: bge-m3 (8192 token max)
- 向量库: Faiss
- 相似度: 余弦相似度/内积

### 5. Knowledge Graph (知识图谱)

**文件**: `knowledge_base/knowledge_graph.py`

**功能**:
- 基于NetworkX的知识图谱构建
- 实体和关系管理
- 子图查询和路径发现
- 实体类型管理

**核心方法**:
```python
def add_entity(entity_id: str, entity_type: str, attributes: Dict) -> None
def add_relation(source_id: str, target_id: str, relation_type: str) -> None
def get_neighbors(entity_id: str) -> List[Dict]
def search_entities(keyword: str) -> List[Dict]
def get_subgraph(entity_ids: List[str], depth: int) -> nx.DiGraph
```

**实体类型**:
- title, research_background, classification_tags
- key_contributions, methodology, datasets
- results, metrics, formulas, algorithm
- figure, table, limitations

### 6. Document Processor (文档处理器)

**文件**: `knowledge_base/document_processor.py`

**功能**:
- PDF文档解析
- OCR文字识别
- 表格提取
- 图片提取
- 公式识别
- 文本分块

**核心方法**:
```python
def process_pdf(pdf_path: str) -> Dict[str, Any]
def chunk_text(text: str) -> List[Dict]
def extract_entities(text: str, entity_types: List) -> Dict[str, List]
```

**技术栈**:
- OCR: PaddleOCR
- PDF解析: PyMuPDF (fitz) + pdfplumber

### 7. Deep Research System (核心系统)

**文件**: `deep_research_system.py`

**功能**:
- 协调三个智能体的工作
- 管理知识库构建流程
- 提供统一的研究接口

**核心方法**:
```python
def build_knowledge_base(pdf_directory: str) -> Dict[str, Any]
def research(question: str) -> Dict[str, Any]
def query_knowledge_base(query: str, top_k: int) -> Dict[str, Any]
def get_statistics() -> Dict[str, Any]
```

**工作流程**:
1. Planning Agent分解问题 → DAG
2. 按拓扑顺序遍历DAG节点
3. 对每个节点：
   - Search Agent检索相关信息
   - Generation Agent生成答案
   - 答案加入上下文供后续使用
4. Generation Agent整合所有答案生成最终报告

## 🚀 核心功能

### 1. 知识库构建

从PDF文档构建包含向量索引和知识图谱的综合知识库：

```python
system = DeepResearchSystem()
stats = system.build_knowledge_base("./data/documents")
```

### 2. 深度研究

自动分解复杂问题并生成研究报告：

```python
result = system.research("总结一下2025年关于大模型MoE架构的最新进展")
print(result['report'])
```

### 3. 知识库查询

直接查询知识库内容：

```python
result = system.query_knowledge_base("Transformer", top_k=5)
```

### 4. Web界面

通过Gradio提供的友好界面：

```bash
python app.py
```

## 🔧 技术特点

### 1. 多智能体协同

- **Planning**: 问题分解和规划
- **Search**: 信息检索和整合
- **Generation**: 答案生成和报告撰写

### 2. 混合检索

- **向量检索**: 基于语义相似度
- **知识图谱**: 基于结构化关系
- **多模态**: 文本、图表、公式

### 3. 上下文工程

- 动态上下文构建
- 前置答案融合
- 多源信息整合

### 4. DAG问题分解

- 有向无环图结构
- 依赖关系管理
- 拓扑排序执行

### 5. 可扩展性

- 模块化设计
- 配置驱动
- 易于定制

## 📊 性能特点

- **向量检索**: 支持十亿级向量，毫秒级响应
- **知识图谱**: 高效的图遍历和查询
- **OCR识别**: GPU加速，支持中英文
- **模型推理**: vLLM高性能部署
- **上下文窗口**: 最大128K tokens

## 🎯 适用场景

1. **学术研究**: 快速了解某个领域的研究现状
2. **文献综述**: 自动生成文献综述报告
3. **技术调研**: 深入分析特定技术的发展历程
4. **知识问答**: 基于文档库的智能问答
5. **信息提取**: 从大量文档中提取结构化信息

## 🔮 扩展方向

1. **支持更多文档格式**: Word, Excel, HTML等
2. **增强多模态能力**: 视频、音频处理
3. **实时更新**: 自动爬取最新文献
4. **协同编辑**: 多用户协作研究
5. **可视化增强**: 知识图谱可视化、思维导图
6. **多语言支持**: 跨语言文献研究

## 📝 代码统计

- **总文件数**: 20+
- **代码行数**: 3000+
- **核心模块**: 7个
- **智能体**: 3个
- **支持的实体类型**: 13种

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

## 📄 许可证

MIT License

