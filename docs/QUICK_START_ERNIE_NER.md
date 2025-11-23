# ERNIE-4.5 实体提取快速开始

## 🚀 5分钟快速上手

### 步骤1: 安装依赖

```bash
# 基础依赖（必需）
pip install paddlepaddle-gpu paddleocr loguru pyyaml

# 规则方法（默认，无需额外安装）

# ERNIE API模式（可选）
pip install openai

# 本地vLLM模式（可选，需要GPU）
pip install vllm transformers
```

### 步骤2: 配置选择

#### 方式A: 规则方法（推荐新手）

**优点**：无需配置，开箱即用

```python
from knowledge_base.document_processor import DocumentProcessor

config = {
    'chunk_size': 512,
    'chunk_overlap': 50,
    'ocr': {'use_gpu': True, 'lang': 'ch'},
    'ner': {
        'mode': 'rules'  # 规则方法
    }
}

processor = DocumentProcessor(config)
```

#### 方式B: ERNIE API（推荐云端使用）

**优点**：高准确率，无需本地资源

1. 获取API密钥：访问 [百度智能云](https://cloud.baidu.com/)

2. 配置：

```python
config = {
    'chunk_size': 512,
    'chunk_overlap': 50,
    'ocr': {'use_gpu': True, 'lang': 'ch'},
    'ner': {
        'mode': 'ernie_api',
        'api_key': 'your_api_key',  # 替换为你的API密钥
        'base_url': 'https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat',
        'model_name': 'ernie-4.5-8k-latest'
    }
}
```

#### 方式C: 本地vLLM（推荐大批量处理）

**优点**：最快速度，数据安全

```python
config = {
    'chunk_size': 512,
    'chunk_overlap': 50,
    'ocr': {'use_gpu': True, 'lang': 'ch'},
    'ner': {
        'mode': 'ernie_local',
        'local_model_path': '/path/to/model',  # 模型路径
        'tensor_parallel_size': 2  # GPU数量
    }
}
```

### 步骤3: 提取实体

```python
# 准备文本
text = """
标题：基于Transformer的图像识别
方法：采用ViT算法
数据集：ImageNet、COCO
结果：准确率95.3%
"""

# 定义要提取的实体类型
entity_types = [
    'title',        # 标题
    'methodology',  # 方法
    'datasets',     # 数据集
    'results'       # 结果
]

# 提取实体
entities = processor.extract_entities(text, entity_types)

# 查看结果
print(entities)
```

**输出示例**：

```python
{
    'title': ['基于Transformer的图像识别'],
    'methodology': ['ViT算法'],
    'datasets': ['ImageNet', 'COCO'],
    'results': ['准确率95.3%']
}
```

### 步骤4: 处理PDF文档

```python
# 处理PDF
result = processor.process_pdf("paper.pdf")

# 提取实体
entities = processor.extract_entities(
    result['text'],
    entity_types=['title', 'methodology', 'results']
)

print(f"提取了 {sum(len(v) for v in entities.values())} 个实体")
```

## 🎯 完整示例

### 示例1: 快速提取（规则方法）

```python
from knowledge_base.document_processor import DocumentProcessor

# 最简配置
config = {
    'chunk_size': 512,
    'chunk_overlap': 50,
    'ocr': {'use_gpu': False, 'lang': 'ch'},
    'ner': {'mode': 'rules'}
}

processor = DocumentProcessor(config)

text = "标题：深度学习研究\n方法：CNN算法"
entities = processor.extract_entities(text, ['title', 'methodology'])

print(entities)
# {'title': ['深度学习研究'], 'methodology': ['CNN算法']}
```

### 示例2: 高精度提取（ERNIE API）

```python
config = {
    'chunk_size': 512,
    'chunk_overlap': 50,
    'ocr': {'use_gpu': True, 'lang': 'ch'},
    'ner': {
        'mode': 'ernie_api',
        'api_key': 'your_key_here',
        'base_url': 'https://aip.baidubce.com/...',
        'model_name': 'ernie-4.5-8k-latest'
    }
}

processor = DocumentProcessor(config)
entities = processor.extract_entities(text, ['title', 'methodology'])
```

### 示例3: 批量处理（本地vLLM）

```python
config = {
    'chunk_size': 512,
    'chunk_overlap': 50,
    'ocr': {'use_gpu': True, 'lang': 'ch'},
    'ner': {
        'mode': 'ernie_local',
        'local_model_path': '/models/Qwen3-32B',
        'tensor_parallel_size': 2
    }
}

processor = DocumentProcessor(config)

# 批量处理多个文件
for pdf_file in pdf_files:
    result = processor.process_pdf(pdf_file)
    entities = processor.extract_entities(result['text'], entity_types)
    # 保存结果...
```

## 🧪 运行演示

```bash
cd examples
python entity_extraction_demo.py
```

选择运行模式：
- 输入 `1` - 规则方法演示
- 输入 `2` - ERNIE API演示
- 输入 `3` - 本地vLLM演示
- 输入 `4` - PDF处理演示

## 📋 支持的实体类型

| 实体类型 | 英文标识 | 说明 |
|---------|---------|------|
| 标题 | title | 论文或文档标题 |
| 研究背景 | research_background | 研究背景和动机 |
| 分类标签 | classification_tags | 主题分类 |
| 关键贡献 | key_contributions | 主要贡献点 |
| 方法 | methodology | 研究方法 |
| 数据集 | datasets | 使用的数据集 |
| 结果 | results | 实验结果 |
| 指标 | metrics | 评估指标 |
| 公式 | formulas | 数学公式 |
| 算法 | algorithm | 算法名称 |
| 图表 | figure | 图表引用 |
| 表格 | table | 表格引用 |
| 局限性 | limitations | 研究局限性 |

## ⚙️ 常用配置

### 配置文件方式（推荐）

编辑 `config.yaml`：

```yaml
document_processing:
  chunk_size: 512
  chunk_overlap: 50
  
  ocr:
    use_gpu: true
    lang: "ch"
  
  ner:
    mode: "rules"  # 修改为 ernie_api 或 ernie_local
    
    # ERNIE API配置
    api_key: "your_api_key"
    base_url: "https://aip.baidubce.com/..."
    model_name: "ernie-4.5-8k-latest"
    
    # vLLM配置
    local_model_path: "/path/to/model"
    tensor_parallel_size: 1
```

使用配置文件：

```python
from utils.config import Config

config = Config("config.yaml")
processor = DocumentProcessor(config.document_processing)
```

## ❓ 常见问题

### Q1: 如何选择模式？

- **规则方法**：学习、测试、快速原型
- **ERNIE API**：准确率要求高、处理量小
- **本地vLLM**：大批量处理、数据安全要求高

### Q2: ERNIE API如何收费？

访问[百度智能云定价](https://cloud.baidu.com/doc/WENXINWORKSHOP/s/pricing)查看最新价格

### Q3: 本地模型需要什么配置？

- **最低配置**：16GB GPU内存
- **推荐配置**：24GB+ GPU内存，多GPU并行
- **存储**：30-50GB模型文件空间

### Q4: 提取结果不准确怎么办？

1. 规则方法 → 切换到ERNIE模式
2. 调整提示词（修改 `_call_ernie_api` 方法）
3. 使用更大的模型
4. 提供更多上下文

### Q5: 如何处理长文本？

系统自动分段处理：
- 规则方法：无限长度
- ERNIE API：自动分段（每段4000字符）
- 本地vLLM：自动分段（根据模型上下文长度）

## 📚 下一步

- 阅读[完整文档](./ERNIE_NER_UPDATE.md)了解更多细节
- 查看[使用指南](./entity_extraction_guide.md)学习高级用法
- 参考[示例代码](../examples/entity_extraction_demo.py)

## 💬 获取帮助

遇到问题？
- 查看[项目README](../README.md)
- 提交[GitHub Issue](https://github.com/your-repo/issues)
- 查看示例代码

## 🎉 开始使用

现在你已经准备好使用ERNIE-4.5进行实体提取了！

```python
from knowledge_base.document_processor import DocumentProcessor

config = {'ner': {'mode': 'rules'}}  # 从最简单的开始
processor = DocumentProcessor(config)

text = "你的文本..."
entities = processor.extract_entities(text, ['title', 'methodology'])

print(entities)  # 看到结果！
```

Happy Coding! 🚀

