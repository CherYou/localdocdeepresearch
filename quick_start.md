# 快速开始指南

## 1. 环境准备

### 1.1 安装依赖

```bash
# 安装PaddlePaddle（根据你的CUDA版本选择）
# CPU版本
pip install paddlepaddle

# GPU版本 (CUDA 11.7)
pip install paddlepaddle-gpu

# 安装其他依赖
pip install -r requirements.txt
```

### 1.2 准备数据

将PDF文档放入 `data/documents` 目录：

```bash
mkdir -p data/documents
# 复制你的PDF文件到这个目录
```

## 2. 配置系统

### 2.1 检查配置文件

编辑 `config.yaml` 文件，根据需要修改配置：

```yaml
# 模型配置
models:
  planning_agent:
    model_name: "ERNIE-4.5-21B-A3B-Thinking"
  
# 知识库配置
knowledge_base:
  vector_db_path: "./data/vector_db"
  knowledge_graph_path: "./data/knowledge_graph"
```

### 2.2 配置模型API

如果使用vLLM本地部署，需要先启动模型服务：

```bash
# 启动vLLM服务（示例）
vllm serve ERNIE-4.5-VL-28B-A3B \
    --tensor-parallel-size 1 \
    --max-model-len 32768 \
    --gpu-memory-utilization 0.9
```

或者使用百度千帆API（需要配置API密钥）。

## 3. 构建知识库

### 方法1：使用Python脚本

```python
from deep_research_system import DeepResearchSystem

# 初始化系统
system = DeepResearchSystem()

# 构建知识库
stats = system.build_knowledge_base("./data/documents")
print(f"成功处理 {stats['total_pdfs']} 个PDF文件")
```

### 方法2：使用启动脚本

```bash
python -c "from start import build_kb; build_kb('./data/documents')"
```

### 方法3：使用Web界面

```bash
python app.py
```

然后在浏览器中打开 `http://localhost:7860`，进入"知识库构建"标签页。

## 4. 执行研究

### 4.1 使用Web界面（推荐）

1. 启动应用：
```bash
python app.py
```

2. 在浏览器中打开 `http://localhost:7860`

3. 进入"深度研究"标签页

4. 输入研究问题，例如：
   - "总结一下2025年关于大模型MoE架构的最新进展"
   - "Transformer架构的核心创新是什么？"

5. 点击"开始研究"，等待系统生成报告

### 4.2 使用Python API

```python
from deep_research_system import DeepResearchSystem

# 初始化系统
system = DeepResearchSystem()

# 提出研究问题
question = "总结一下2025年关于大模型MoE架构的最新进展"

# 执行研究
result = system.research(question)

# 查看结果
print("问题分解:")
print(result['dag_visualization'])

print("\n研究报告:")
print(result['report'])
```

## 5. 查询知识库

### 5.1 使用Web界面

进入"知识库查询"标签页，输入查询内容。

### 5.2 使用Python API

```python
from deep_research_system import DeepResearchSystem

system = DeepResearchSystem()

# 查询知识库
result = system.query_knowledge_base("Transformer", top_k=5)

# 查看向量检索结果
for doc in result['vector_results']:
    print(doc['text'][:200])

# 查看知识图谱结果
for entity in result['graph_results']:
    print(entity['entity_id'])
```

## 6. 系统架构说明

### 6.1 三个智能体

1. **Planning Agent** (`agents/planning_agent.py`)
   - 功能：将复杂问题分解为DAG结构
   - 模型：ERNIE-4.5-21B-A3B-Thinking

2. **Search Agent** (`agents/search_agent.py`)
   - 功能：混合检索（向量库 + 知识图谱）
   - 模型：ERNIE-4.5-VL-28B-A3B

3. **Generation Agent** (`agents/generation_agent.py`)
   - 功能：生成答案和研究报告
   - 模型：ERNIE-4.5-VL-28B-A3B

### 6.2 知识库组件

1. **向量存储** (`knowledge_base/vector_store.py`)
   - 嵌入模型：bge-m3
   - 索引：Faiss

2. **知识图谱** (`knowledge_base/knowledge_graph.py`)
   - 图结构：NetworkX
   - 功能：实体和关系管理

3. **文档处理器** (`knowledge_base/document_processor.py`)
   - OCR：PaddleOCR
   - PDF解析：PyMuPDF + pdfplumber

## 7. 常见问题

### Q1: 模型加载失败？

A: 检查模型路径配置，确保vLLM服务已启动。

### Q2: PDF处理很慢？

A: 可以启用GPU加速（配置 `ocr.use_gpu: true`）。

### Q3: 内存不足？

A: 减少批处理大小，或者使用较小的模型。

### Q4: 如何使用自己的模型？

A: 修改 `config.yaml` 中的模型配置，或者修改 `models/ernie_model.py` 以支持其他模型。

## 8. 下一步

- 查看 `example_usage.py` 了解更多使用示例
- 阅读 `README.md` 了解完整的系统架构
- 查看各个模块的文档字符串了解详细API

## 9. 联系与支持

如有问题，请查看项目文档或提交Issue。

