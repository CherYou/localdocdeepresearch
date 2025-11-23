# ERNIE 多模态（Vision）API 使用指南

## 📋 概述

ERNIE 模型现已支持完整的多模态功能，可以处理文本+图像输入。本指南介绍如何使用多模态API。

## 🚀 快速开始

### 基础使用

```python
from models.ernie_model import ERNIEModel

# 初始化模型
model = ERNIEModel(
    model_name="ernie-4.5-8k-preview",
    api_base="https://aistudio.baidu.com/llm/lmapi/v3",
    api_key="your_api_key"
)

# 分析图像
response = model.generate_with_vision(
    text="Please describe this image.",
    image_path="./image.jpg"
)

print(response)
```

## 🔧 核心功能

### 1. 基础多模态生成

```python
# 使用图像路径
response = model.generate_with_vision(
    text="What do you see in this image?",
    image_path="./photo.jpg",
    max_tokens=1024,
    temperature=0.7
)

# 使用图像二进制数据
with open("photo.jpg", "rb") as f:
    image_data = f.read()

response = model.generate_with_vision(
    text="Describe this image",
    image_data=image_data
)
```

### 2. 流式输出

```python
# 实时流式生成
for chunk in model.generate_with_vision_stream(
    text="Describe this image in detail",
    image_path="./image.jpg"
):
    print(chunk, end="", flush=True)
```

### 3. 纯文本流式输出

```python
# 普通文本也支持流式输出
messages = [
    {"role": "user", "content": "Tell me a story"}
]

for chunk in model.chat_stream(messages):
    print(chunk, end="", flush=True)
```

## 📚 完整API参考

### generate_with_vision()

```python
def generate_with_vision(
    text: str,
    image_path: str = None,
    image_data: bytes = None,
    max_tokens: int = None,
    temperature: float = None,
    stream: bool = False,
) -> str
```

**参数**:
- `text` (str): 文本提示/问题
- `image_path` (str, 可选): 图像文件路径
- `image_data` (bytes, 可选): 图像二进制数据
- `max_tokens` (int, 可选): 最大生成token数
- `temperature` (float, 可选): 温度参数 (0.0-1.0)
- `stream` (bool, 可选): 是否使用流式输出

**返回**: 生成的文本描述

**注意**: `image_path` 和 `image_data` 必须提供其中一个

### generate_with_vision_stream()

```python
def generate_with_vision_stream(
    text: str,
    image_path: str = None,
    image_data: bytes = None,
    max_tokens: int = None,
    temperature: float = None,
) -> Generator[str, None, None]
```

**参数**: 与 `generate_with_vision()` 相同（不含stream参数）

**返回**: 生成器，逐个yield文本片段

### chat_stream()

```python
def chat_stream(
    messages: List[Dict[str, str]],
    max_tokens: int = None,
    temperature: float = None,
    stop: List[str] = None,
) -> Generator[str, None, None]
```

**参数**:
- `messages` (List[Dict]): 消息列表
- `max_tokens` (int, 可选): 最大生成token数
- `temperature` (float, 可选): 温度参数
- `stop` (List[str], 可选): 停止符列表

**返回**: 生成器，逐个yield文本片段

## 💡 使用示例

### 示例1: 图像描述

```python
model = ERNIEModel(
    model_name="ernie-4.5-8k-preview",
    api_base="https://aistudio.baidu.com/llm/lmapi/v3",
    api_key="your_api_key"
)

# 描述图像
response = model.generate_with_vision(
    text="Describe what you see in this image with as much detail as possible.",
    image_path="./landscape.jpg",
    max_tokens=500
)

print(response)
```

### 示例2: 图像问答

```python
# 多个问题
questions = [
    "What is the main subject?",
    "What colors are present?",
    "What is the setting or context?",
]

for question in questions:
    answer = model.generate_with_vision(
        text=question,
        image_path="./photo.jpg"
    )
    print(f"Q: {question}")
    print(f"A: {answer}\n")
```

### 示例3: 流式输出

```python
print("Image Analysis (Streaming):")
print("-" * 60)

for chunk in model.generate_with_vision_stream(
    text="Analyze this image and provide detailed observations.",
    image_path="./image.jpg"
):
    print(chunk, end="", flush=True)

print("\n" + "-" * 60)
```

### 示例4: 使用二进制数据

```python
# 从URL下载图像
import requests

image_url = "https://example.com/image.jpg"
image_data = requests.get(image_url).content

# 分析
response = model.generate_with_vision(
    text="What is this image about?",
    image_data=image_data
)
```

### 示例5: 本地vLLM多模态模型

```python
# 使用本地部署的多模态模型
model = ERNIEModel(
    model_name="Qwen-VL-Chat",  # 或其他多模态模型
    api_base="http://localhost:8000/v1",
    api_key="EMPTY"
)

response = model.generate_with_vision(
    text="Describe this image",
    image_path="./image.jpg"
)
```

## 🔍 高级用法

### 批量处理图像

```python
import os

image_dir = "./images"
image_files = [f for f in os.listdir(image_dir) if f.endswith(('.jpg', '.png'))]

results = []
for image_file in image_files:
    response = model.generate_with_vision(
        text="Provide a brief description of this image.",
        image_path=os.path.join(image_dir, image_file),
        max_tokens=100
    )
    results.append({
        'file': image_file,
        'description': response
    })

# 保存结果
import json
with open('image_descriptions.json', 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
```

### 图像对比分析

```python
# 分别分析两张图像
desc1 = model.generate_with_vision(
    text="Describe this image",
    image_path="./image1.jpg"
)

desc2 = model.generate_with_vision(
    text="Describe this image",
    image_path="./image2.jpg"
)

# 让模型比较两个描述
comparison = model.generate(
    prompt=f"Compare these two image descriptions:\n\nImage 1: {desc1}\n\nImage 2: {desc2}"
)

print(comparison)
```

### 与知识图谱结合

```python
from knowledge_base.knowledge_graph import KnowledgeGraph

# 从图像提取实体
response = model.generate_with_vision(
    text="List all objects and entities visible in this image.",
    image_path="./scene.jpg"
)

# 解析并添加到知识图谱
kg = KnowledgeGraph(config)
# 处理response并添加实体和关系...
```

## ⚙️ 配置说明

### AI Studio API

```python
import os

model = ERNIEModel(
    model_name="ernie-4.5-8k-preview",  # 多模态模型
    api_base="https://aistudio.baidu.com/llm/lmapi/v3",
    api_key=os.environ.get("AI_STUDIO_API_KEY"),  # 从环境变量读取
    max_tokens=2048,
    temperature=0.7
)
```

### 本地vLLM

```python
model = ERNIEModel(
    model_name="Qwen-VL-Chat",  # 支持视觉的模型
    api_base="http://localhost:8000/v1",
    api_key="EMPTY",
    max_tokens=4096,
    temperature=0.7
)
```

### 配置文件方式

在 `config.yaml` 中：

```yaml
models:
  vision_agent:
    model_name: "ernie-4.5-8k-preview"
    api_base: "https://aistudio.baidu.com/llm/lmapi/v3"
    api_key: "${AI_STUDIO_API_KEY}"  # 环境变量
    max_tokens: 2048
    temperature: 0.7
```

使用配置：

```python
from utils.config import Config
from models.ernie_model import ERNIEModel

config = Config("config.yaml")
model_config = config.models['vision_agent']

model = ERNIEModel(**model_config)
```

## 🐛 错误处理

### 常见错误

```python
try:
    response = model.generate_with_vision(
        text="Describe this image",
        image_path="./image.jpg"
    )
except FileNotFoundError:
    print("图像文件不存在")
except ValueError as e:
    print(f"参数错误: {e}")
except Exception as e:
    print(f"生成失败: {e}")
```

### 超时处理

```python
import signal

def timeout_handler(signum, frame):
    raise TimeoutError("请求超时")

# 设置超时
signal.signal(signal.SIGALRM, timeout_handler)
signal.alarm(30)  # 30秒超时

try:
    response = model.generate_with_vision(
        text="Analyze this complex image",
        image_path="./large_image.jpg"
    )
finally:
    signal.alarm(0)  # 取消超时
```

## 📊 性能优化

### 1. 图像压缩

```python
from PIL import Image
import io

def compress_image(image_path, max_size=1024):
    """压缩图像以加快传输"""
    img = Image.open(image_path)
    
    # 调整大小
    img.thumbnail((max_size, max_size), Image.LANCZOS)
    
    # 转换为JPEG并压缩
    buffer = io.BytesIO()
    img.save(buffer, format='JPEG', quality=85)
    
    return buffer.getvalue()

# 使用压缩后的图像
image_data = compress_image("./large_image.png")
response = model.generate_with_vision(
    text="Describe this image",
    image_data=image_data
)
```

### 2. 批量处理优化

```python
from concurrent.futures import ThreadPoolExecutor

def process_image(image_path):
    return model.generate_with_vision(
        text="Brief description",
        image_path=image_path,
        max_tokens=100
    )

# 并行处理多个图像
with ThreadPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(process_image, image_paths))
```

### 3. 缓存结果

```python
import hashlib
import json

def get_image_hash(image_path):
    """计算图像的hash"""
    with open(image_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def get_cached_or_generate(image_path, text, cache_file='cache.json'):
    """使用缓存避免重复调用"""
    # 加载缓存
    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file, 'r') as f:
            cache = json.load(f)
    
    # 生成缓存key
    image_hash = get_image_hash(image_path)
    cache_key = f"{image_hash}_{text}"
    
    # 检查缓存
    if cache_key in cache:
        return cache[cache_key]
    
    # 生成并缓存
    response = model.generate_with_vision(text=text, image_path=image_path)
    cache[cache_key] = response
    
    with open(cache_file, 'w') as f:
        json.dump(cache, f)
    
    return response
```

## 🧪 测试

运行测试脚本：

```bash
cd examples
python ernie_vision_demo.py
```

## 📝 最佳实践

1. **图像质量**: 使用清晰、适当大小的图像（建议 < 5MB）
2. **提示词**: 提供清晰、具体的问题或指令
3. **温度参数**: 描述任务使用低温度(0.3-0.5)，创意任务使用高温度(0.7-0.9)
4. **错误处理**: 始终包含异常处理
5. **资源管理**: 处理大量图像时注意内存使用

## 🔗 相关链接

- [ERNIE Model 更新说明](./ERNIE_MODEL_UPDATE.md)
- [API 文档](../README.md)
- [示例代码](../examples/ernie_vision_demo.py)

## 🆘 常见问题

**Q: 支持哪些图像格式？**
A: JPEG, PNG, GIF, WebP 等常见格式

**Q: 图像大小限制？**
A: 建议 < 5MB，会自动进行base64编码

**Q: 如何获取API密钥？**
A: 访问 [AI Studio](https://aistudio.baidu.com/account/accessToken)

**Q: 本地模型推荐？**
A: Qwen-VL, LLaVA, CogVLM 等支持多模态的模型

---

更新日期: 2025-11-22

