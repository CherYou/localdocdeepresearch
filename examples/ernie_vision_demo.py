"""
ERNIE 多模态功能演示
演示如何使用 ERNIE 模型进行文本+图像的多模态生成
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.ernie_model import ERNIEModel
from loguru import logger
import os


def demo_vision_basic():
    """演示基础多模态生成"""
    print("\n" + "="*60)
    print("示例1: 基础多模态生成")
    print("="*60 + "\n")
    
    # 初始化模型（ERNIE-4.5-VL）
    model = ERNIEModel(
        model_name="ernie-4.5-8k-preview",  # 多模态模型
        api_base="https://aistudio.baidu.com/llm/lmapi/v3",
        api_key=os.environ.get("AI_STUDIO_API_KEY", "your_api_key"),
        max_tokens=2048,
        temperature=0.7
    )
    
    # 准备图像路径
    image_path = "./test_image.jpg"  # 请替换为实际图像路径
    
    if not Path(image_path).exists():
        print(f"⚠️  图像文件不存在: {image_path}")
        print("请提供一个有效的图像路径来测试")
        return
    
    # 生成描述
    print(f"正在分析图像: {image_path}")
    response = model.generate_with_vision(
        text="Please describe what you see in this image in detail.",
        image_path=image_path
    )
    
    print(f"\n图像描述:\n{response}\n")


def demo_vision_stream():
    """演示多模态流式生成"""
    print("\n" + "="*60)
    print("示例2: 多模态流式生成")
    print("="*60 + "\n")
    
    model = ERNIEModel(
        model_name="ernie-4.5-8k-preview",
        api_base="https://aistudio.baidu.com/llm/lmapi/v3",
        api_key=os.environ.get("AI_STUDIO_API_KEY", "your_api_key"),
    )
    
    image_path = "./test_image.jpg"
    
    if not Path(image_path).exists():
        print(f"⚠️  图像文件不存在: {image_path}")
        return
    
    print(f"正在分析图像（流式输出）: {image_path}")
    print("\n图像描述（实时）:")
    print("-" * 60)
    
    # 流式生成
    for chunk in model.generate_with_vision_stream(
        text="Describe this image and identify key elements.",
        image_path=image_path
    ):
        print(chunk, end="", flush=True)
    
    print("\n" + "-" * 60 + "\n")


def demo_vision_with_data():
    """演示使用图像二进制数据"""
    print("\n" + "="*60)
    print("示例3: 使用图像二进制数据")
    print("="*60 + "\n")
    
    model = ERNIEModel(
        model_name="ernie-4.5-8k-preview",
        api_base="https://aistudio.baidu.com/llm/lmapi/v3",
        api_key=os.environ.get("AI_STUDIO_API_KEY", "your_api_key"),
    )
    
    image_path = "./test_image.jpg"
    
    if not Path(image_path).exists():
        print(f"⚠️  图像文件不存在: {image_path}")
        return
    
    # 读取图像数据
    with open(image_path, "rb") as f:
        image_data = f.read()
    
    print(f"图像大小: {len(image_data)} bytes")
    
    # 使用二进制数据生成
    response = model.generate_with_vision(
        text="What is the main subject of this image?",
        image_data=image_data
    )
    
    print(f"\n分析结果:\n{response}\n")


def demo_vision_question_answering():
    """演示基于图像的问答"""
    print("\n" + "="*60)
    print("示例4: 基于图像的问答")
    print("="*60 + "\n")
    
    model = ERNIEModel(
        model_name="ernie-4.5-8k-preview",
        api_base="https://aistudio.baidu.com/llm/lmapi/v3",
        api_key=os.environ.get("AI_STUDIO_API_KEY", "your_api_key"),
    )
    
    image_path = "./test_image.jpg"
    
    if not Path(image_path).exists():
        print(f"⚠️  图像文件不存在: {image_path}")
        return
    
    # 多个问题
    questions = [
        "What objects can you see in this image?",
        "What colors are prominent?",
        "What might be the context or setting?",
    ]
    
    print(f"图像: {image_path}\n")
    
    for i, question in enumerate(questions, 1):
        print(f"问题 {i}: {question}")
        response = model.generate_with_vision(
            text=question,
            image_path=image_path,
            max_tokens=200
        )
        print(f"回答: {response}\n")


def demo_vision_local_vllm():
    """演示使用本地vLLM多模态模型"""
    print("\n" + "="*60)
    print("示例5: 本地vLLM多模态模型")
    print("="*60 + "\n")
    
    # 本地vLLM多模态模型
    model = ERNIEModel(
        model_name="Qwen-VL",  # 或其他支持视觉的模型
        api_base="http://localhost:8000/v1",
        api_key="EMPTY",
        max_tokens=2048
    )
    
    image_path = "./test_image.jpg"
    
    if not Path(image_path).exists():
        print(f"⚠️  图像文件不存在: {image_path}")
        return
    
    print("使用本地vLLM模型分析图像...")
    
    try:
        response = model.generate_with_vision(
            text="Describe this image in detail.",
            image_path=image_path
        )
        print(f"\n分析结果:\n{response}\n")
    except Exception as e:
        print(f"⚠️  本地模型调用失败: {e}")
        print("请确保本地vLLM服务正在运行")


def demo_text_stream():
    """演示文本流式生成"""
    print("\n" + "="*60)
    print("示例6: 文本流式生成（对比）")
    print("="*60 + "\n")
    
    model = ERNIEModel(
        model_name="ernie-4.5-8k-preview",
        api_base="https://aistudio.baidu.com/llm/lmapi/v3",
        api_key=os.environ.get("AI_STUDIO_API_KEY", "your_api_key"),
    )
    
    messages = [
        {"role": "user", "content": "Write a short poem about AI."}
    ]
    
    print("生成诗歌（流式输出）:")
    print("-" * 60)
    
    for chunk in model.chat_stream(messages):
        print(chunk, end="", flush=True)
    
    print("\n" + "-" * 60 + "\n")


def main():
    """主函数"""
    print("\n" + "="*60)
    print("ERNIE 多模态功能演示")
    print("="*60)
    
    print("\n⚠️  注意事项:")
    print("1. 需要设置环境变量 AI_STUDIO_API_KEY")
    print("2. 需要提供测试图像文件 (test_image.jpg)")
    print("3. 或者使用本地vLLM多模态模型\n")
    
    print("选择要运行的示例:")
    print("1. 基础多模态生成")
    print("2. 多模态流式生成")
    print("3. 使用图像二进制数据")
    print("4. 基于图像的问答")
    print("5. 本地vLLM多模态模型")
    print("6. 文本流式生成（对比）")
    print("7. 运行所有示例")
    print()
    
    choice = input("请输入选项 (1-7, 直接回车默认6): ").strip() or "6"
    
    demos = {
        "1": demo_vision_basic,
        "2": demo_vision_stream,
        "3": demo_vision_with_data,
        "4": demo_vision_question_answering,
        "5": demo_vision_local_vllm,
        "6": demo_text_stream,
    }
    
    if choice == "7":
        # 运行所有示例
        for demo_func in demos.values():
            try:
                demo_func()
            except Exception as e:
                logger.error(f"示例运行错误: {e}")
    elif choice in demos:
        try:
            demos[choice]()
        except Exception as e:
            logger.error(f"示例运行错误: {e}")
    else:
        print("无效的选项")
    
    print("\n" + "="*60)
    print("示例运行完成！")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()

