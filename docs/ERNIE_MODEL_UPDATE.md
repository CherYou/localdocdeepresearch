# ERNIE Model 更新说明

## 📋 更新概述

`models/ernie_model.py` 已更新，现在使用标准的 OpenAI client 格式进行调用，使代码更加简洁和标准化。

## 🔄 主要变更

### 1. 使用 OpenAI Client

**原方式**（使用 requests）：
```python
response = requests.post(
    f"{self.api_base}/chat/completions",
    headers=headers,
    json=payload,
    timeout=300,
)
result = response.json()
content = result["choices"][0]["message"]["content"]
```

**新方式**（使用 OpenAI client）：
```python
response = self.client.chat.completions.create(
    model=self.model_name,
    messages=messages,
    max_tokens=max_tokens,
    temperature=temperature,
)
content = response.choices[0].message.content
```

### 2. 删除的方法

以下方法已被删除（功能已迁移到 `document_processor.py`）：
- ❌ `extract_entities()` - 实体提取（现在在 DocumentProcessor 中）
- ❌ `extract_relations()` - 关系提取（现在在知识图谱模块中）

### 3. 保留的方法

- ✅ `generate()` - 文本生成
- ✅ `chat()` - 多轮对话
- ✅ `generate_with_vision()` - 多模态生成（待实现）

## 🚀 使用方法

### 基础初始化

```python
from models.ernie_model import ERNIEModel

# 初始化模型（本地vLLM）
model = ERNIEModel(
    model_name="ERNIE-4.5-21B",
    api_base="http://localhost:8000/v1",
    api_key="EMPTY",  # 本地vLLM使用EMPTY
    max_tokens=4096,
    temperature=0.7
)

# 初始化模型（远程API）
model = ERNIEModel(
    model_name="ernie-4.5-8k-latest",
    api_base="https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat",
    api_key="your_api_key_here",
    max_tokens=2048,
    temperature=0.7
)
```

### 示例1: 简单文本生成

```python
# 生成文本
response = model.generate(
    prompt="请解释什么是Transformer架构",
    system_prompt="你是一个AI助手",
    max_tokens=1024,
    temperature=0.7
)

print(response)
```

### 示例2: 多轮对话

```python
# 构建对话历史
messages = [
    {"role": "system", "content": "你是一个专业的学术助手"},
    {"role": "user", "content": "什么是深度学习？"},
    {"role": "assistant", "content": "深度学习是机器学习的一个分支..."},
    {"role": "user", "content": "它有哪些应用？"}
]

# 获取回复
response = model.chat(
    messages=messages,
    max_tokens=2048,
    temperature=0.7
)

print(response)
```

### 示例3: 带停止符的生成

```python
# 使用停止符控制生成
response = model.generate(
    prompt="列举5个深度学习框架：",
    stop=["\n6.", "总结"],  # 遇到这些词停止
    max_tokens=500
)

print(response)
```

### 示例4: 在智能体中使用

```python
from agents.planning_agent import PlanningAgent
from models.ernie_model import ERNIEModel

# 初始化模型
model = ERNIEModel(
    model_name="ERNIE-4.5-21B",
    api_base="http://localhost:8000/v1",
    api_key="EMPTY"
)

# 创建智能体
agent = PlanningAgent(config={
    'model': model,
    'max_depth': 5
})

# 使用智能体
result = agent.decompose_question("分析深度学习的发展历程")
print(result)
```

## 🔧 配置说明

### config.yaml 配置

```yaml
models:
  # Planning Agent
  planning_agent:
    model_name: "ERNIE-4.5-21B"
    api_base: "http://localhost:8000/v1"
    api_key: "EMPTY"
    max_tokens: 131072
    temperature: 0.7
    
  # Search Agent  
  search_agent:
    model_name: "ERNIE-4.5-VL-28B"
    api_base: "http://localhost:8001/v1"
    api_key: "EMPTY"
    max_tokens: 32768
    temperature: 0.5
    
  # Generation Agent
  generation_agent:
    model_name: "ERNIE-4.5-VL-28B"
    api_base: "http://localhost:8001/v1"
    api_key: "EMPTY"
    max_tokens: 32768
    temperature: 0.7
```

### 从配置文件加载

```python
from utils.config import Config
from models.ernie_model import ERNIEModel

config = Config("config.yaml")

# 加载Planning Agent模型
model_config = config.models['planning_agent']
model = ERNIEModel(
    model_name=model_config['model_name'],
    api_base=model_config['api_base'],
    api_key=model_config.get('api_key', 'EMPTY'),
    max_tokens=model_config.get('max_tokens', 32768),
    temperature=model_config.get('temperature', 0.7)
)
```

## 📊 优势

### 1. 标准化
- ✅ 使用行业标准的 OpenAI API 格式
- ✅ 与多个模型提供商兼容
- ✅ 代码更简洁清晰

### 2. 兼容性
支持多种后端：
- **vLLM**：本地高性能推理
- **ERNIE API**：百度云服务
- **其他兼容 OpenAI API 的服务**

### 3. 易用性
- 减少了手动构建请求的复杂性
- 自动处理认证和错误
- 更好的类型提示

## 🔍 完整示例

```python
"""
ERNIE Model 使用示例
"""

from models.ernie_model import ERNIEModel
from loguru import logger

def main():
    # 1. 初始化模型
    logger.info("初始化ERNIE模型...")
    model = ERNIEModel(
        model_name="ERNIE-4.5-21B",
        api_base="http://localhost:8000/v1",
        api_key="EMPTY",
        max_tokens=4096,
        temperature=0.7
    )
    
    # 2. 简单生成
    logger.info("测试文本生成...")
    response = model.generate(
        prompt="什么是大语言模型？请简要介绍。",
        system_prompt="你是一个AI专家"
    )
    print(f"\n生成结果:\n{response}\n")
    
    # 3. 多轮对话
    logger.info("测试多轮对话...")
    messages = [
        {"role": "system", "content": "你是一个有帮助的助手"},
        {"role": "user", "content": "什么是Transformer？"},
    ]
    
    response1 = model.chat(messages)
    print(f"\n第一轮回复:\n{response1}\n")
    
    # 继续对话
    messages.append({"role": "assistant", "content": response1})
    messages.append({"role": "user", "content": "它的主要优势是什么？"})
    
    response2 = model.chat(messages)
    print(f"\n第二轮回复:\n{response2}\n")
    
    # 4. 使用停止符
    logger.info("测试停止符...")
    response = model.generate(
        prompt="列举3个深度学习框架：\n1.",
        stop=["\n4.", "\n\n"],
        max_tokens=200
    )
    print(f"\n带停止符的生成:\n{response}\n")
    
    logger.info("所有测试完成！")

if __name__ == "__main__":
    main()
```

## 🐛 错误处理

模型调用失败时会自动返回模拟响应：

```python
try:
    response = model.generate("测试提示")
except Exception as e:
    logger.error(f"生成失败: {e}")
    # 会自动返回模拟响应，不会崩溃
```

## 🔄 迁移指南

### 从旧版本迁移

如果你的代码使用了已删除的方法：

**extract_entities**:
```python
# 旧代码
entities = model.extract_entities(text)

# 新代码
from knowledge_base.document_processor import DocumentProcessor
processor = DocumentProcessor(config)
entities = processor.extract_entities(text, entity_types)
```

**extract_relations**:
```python
# 旧代码
relations = model.extract_relations(text, entities)

# 新代码
# 使用知识图谱模块处理关系提取
from knowledge_base.knowledge_graph import KnowledgeGraph
kg = KnowledgeGraph(config)
# 通过知识图谱API添加关系
```

## 📚 相关文档

- [ERNIE-4.5 实体提取](./ERNIE_NER_UPDATE.md)
- [项目概览](../PROJECT_OVERVIEW.md)
- [配置文件说明](../config.yaml)

## ✅ 测试

运行测试确保模型正常工作：

```bash
python -c "
from models.ernie_model import ERNIEModel

model = ERNIEModel(
    model_name='test',
    api_base='http://localhost:8000/v1'
)

response = model.generate('Hello')
print(f'Response: {response}')
"
```

## 🔮 未来计划

- [ ] 实现 `generate_with_vision()` 多模态功能
- [ ] 添加流式输出支持
- [ ] 支持函数调用（Function Calling）
- [ ] 添加缓存机制
- [ ] 性能监控和日志增强

---

**更新日期**: 2025-11-22
**版本**: v2.0.0

