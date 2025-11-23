"""
ERNIE Model 使用示例
演示如何使用新的 OpenAI client 格式调用 ERNIE 模型
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.ernie_model import ERNIEModel
from loguru import logger


def demo_basic_generation():
    """演示基础文本生成"""
    print("\n" + "="*60)
    print("示例1: 基础文本生成")
    print("="*60 + "\n")
    
    # 初始化模型
    model = ERNIEModel(
        model_name="ERNIE-4.5-21B",
        api_base="http://localhost:8000/v1",
        api_key="EMPTY",
        max_tokens=1024,
        temperature=0.7
    )
    
    # 生成文本
    prompt = "Please explain what is a Transformer architecture in deep learning."
    print(f"Prompt: {prompt}\n")
    
    response = model.generate(
        prompt=prompt,
        system_prompt="You are an AI expert assistant."
    )
    
    print(f"Response:\n{response}\n")


def demo_chat():
    """演示多轮对话"""
    print("\n" + "="*60)
    print("示例2: 多轮对话")
    print("="*60 + "\n")
    
    model = ERNIEModel(
        model_name="ERNIE-4.5-21B",
        api_base="http://localhost:8000/v1",
        api_key="EMPTY"
    )
    
    # 构建对话历史
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": "What is deep learning?"},
    ]
    
    print("User: What is deep learning?")
    response1 = model.chat(messages)
    print(f"Assistant: {response1}\n")
    
    # 继续对话
    messages.append({"role": "assistant", "content": response1})
    messages.append({"role": "user", "content": "What are its main applications?"})
    
    print("User: What are its main applications?")
    response2 = model.chat(messages)
    print(f"Assistant: {response2}\n")


def demo_with_parameters():
    """演示使用不同参数"""
    print("\n" + "="*60)
    print("示例3: 使用不同参数")
    print("="*60 + "\n")
    
    model = ERNIEModel(
        model_name="ERNIE-4.5-21B",
        api_base="http://localhost:8000/v1",
        api_key="EMPTY"
    )
    
    prompt = "List 5 popular deep learning frameworks:"
    
    # 低温度（更确定性）
    print("Temperature=0.1 (更确定):")
    response1 = model.generate(prompt, temperature=0.1, max_tokens=200)
    print(f"{response1}\n")
    
    # 高温度（更随机）
    print("Temperature=1.0 (更随机):")
    response2 = model.generate(prompt, temperature=1.0, max_tokens=200)
    print(f"{response2}\n")


def demo_with_stop():
    """演示使用停止符"""
    print("\n" + "="*60)
    print("示例4: 使用停止符")
    print("="*60 + "\n")
    
    model = ERNIEModel(
        model_name="ERNIE-4.5-21B",
        api_base="http://localhost:8000/v1",
        api_key="EMPTY"
    )
    
    prompt = """List deep learning frameworks:
1. PyTorch
2. TensorFlow
3."""
    
    print(f"Prompt:\n{prompt}\n")
    print("Stop tokens: ['\\n6.', 'Summary']")
    
    response = model.generate(
        prompt=prompt,
        stop=["\n6.", "Summary"],
        max_tokens=300
    )
    
    print(f"\nResponse:\n{response}\n")


def demo_error_handling():
    """演示错误处理"""
    print("\n" + "="*60)
    print("示例5: 错误处理（模拟响应）")
    print("="*60 + "\n")
    
    # 使用无效的API地址（会触发错误并返回模拟响应）
    model = ERNIEModel(
        model_name="test-model",
        api_base="http://invalid-url:9999/v1",
        api_key="EMPTY"
    )
    
    print("使用无效的API地址，会自动返回模拟响应...")
    response = model.generate("Test prompt")
    print(f"\nResponse:\n{response}\n")


def demo_with_config():
    """演示从配置文件加载"""
    print("\n" + "="*60)
    print("示例6: 从配置文件加载")
    print("="*60 + "\n")
    
    try:
        from utils.config import Config
        
        # 加载配置
        config = Config("config.yaml")
        model_config = config.models.get('planning_agent', {})
        
        if not model_config:
            print("配置文件中未找到 planning_agent 配置，使用默认配置")
            model_config = {
                'model_name': 'ERNIE-4.5-21B',
                'api_base': 'http://localhost:8000/v1',
                'api_key': 'EMPTY',
                'max_tokens': 4096,
                'temperature': 0.7
            }
        
        # 初始化模型
        model = ERNIEModel(
            model_name=model_config.get('model_name', 'ERNIE-4.5-21B'),
            api_base=model_config.get('api_base', 'http://localhost:8000/v1'),
            api_key=model_config.get('api_key', 'EMPTY'),
            max_tokens=model_config.get('max_tokens', 4096),
            temperature=model_config.get('temperature', 0.7)
        )
        
        print("从配置文件加载的模型配置:")
        print(f"  Model: {model.model_name}")
        print(f"  API Base: {model.api_base}")
        print(f"  Max Tokens: {model.max_tokens}")
        print(f"  Temperature: {model.temperature}\n")
        
        # 测试生成
        response = model.generate(
            "What is artificial intelligence?",
            max_tokens=100
        )
        print(f"Test Response:\n{response}\n")
        
    except Exception as e:
        logger.error(f"配置加载失败: {e}")
        print("请确保 config.yaml 文件存在且格式正确\n")


def main():
    """主函数"""
    print("\n" + "="*60)
    print("ERNIE Model 使用示例 - OpenAI Client 格式")
    print("="*60)
    
    print("\n选择要运行的示例:")
    print("1. 基础文本生成")
    print("2. 多轮对话")
    print("3. 使用不同参数")
    print("4. 使用停止符")
    print("5. 错误处理")
    print("6. 从配置文件加载")
    print("7. 运行所有示例")
    print()
    
    choice = input("请输入选项 (1-7, 直接回车默认5-错误处理): ").strip() or "5"
    
    demos = {
        "1": demo_basic_generation,
        "2": demo_chat,
        "3": demo_with_parameters,
        "4": demo_with_stop,
        "5": demo_error_handling,
        "6": demo_with_config,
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

