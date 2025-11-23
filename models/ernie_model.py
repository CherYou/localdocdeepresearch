"""ERNIE模型封装"""

from typing import Dict, Any, List, Optional, Generator
from loguru import logger
from openai import OpenAI
import json
import base64
from pathlib import Path


class ERNIEModel:
    """ERNIE模型接口封装，使用OpenAI格式的client调用"""
    
    def __init__(
        self,
        model_name: str,
        api_base: str = "http://localhost:8000/v1",
        api_key: str = "EMPTY",
        max_tokens: int = 32768,
        temperature: float = 0.7,
    ):
        """初始化ERNIE模型
        
        Args:
            model_name: 模型名称
            api_base: API基础URL
            api_key: API密钥，默认为"EMPTY"（用于本地vLLM）
            max_tokens: 最大生成token数
            temperature: 温度参数
        """
        self.model_name = model_name
        self.api_base = api_base
        self.api_key = api_key if api_key else "EMPTY"
        self.max_tokens = max_tokens
        self.temperature = temperature
        
        # 初始化OpenAI client
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.api_base
        )
        
        logger.info(f"初始化ERNIE模型: {model_name}, API地址: {api_base}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: str = None,
        max_tokens: int = None,
        temperature: float = None,
        stop: List[str] = None,
    ) -> str:
        """生成文本
        
        Args:
            prompt: 输入提示
            system_prompt: 系统提示
            max_tokens: 最大生成token数
            temperature: 温度参数
            stop: 停止符列表
            
        Returns:
            生成的文本
        """
        messages = []
        
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        
        messages.append({
            "role": "user",
            "content": prompt
        })
        
        return self.chat(
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            stop=stop
        )
    
    def chat(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = None,
        temperature: float = None,
        stop: List[str] = None,
    ) -> str:
        """多轮对话
        
        Args:
            messages: 消息列表
            max_tokens: 最大生成token数
            temperature: 温度参数
            stop: 停止符列表
            
        Returns:
            模型回复
        """
        max_tokens = max_tokens or self.max_tokens
        temperature = temperature or self.temperature
        
        try:
            # 使用OpenAI client调用
            kwargs = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
            
            if stop:
                kwargs["stop"] = stop
            
            response = self.client.chat.completions.create(**kwargs)
            
            # 提取生成的文本
            return response.choices[0].message.content
        
        except Exception as e:
            logger.error(f"API调用失败: {e}")
            # 返回模拟响应（用于开发测试）
            return self._mock_response(messages)
    
    def _mock_response(self, messages: List[Dict[str, str]]) -> str:
        """模拟响应（用于开发测试）"""
        logger.warning("使用模拟响应")
        last_message = messages[-1]["content"] if messages else ""
        return f"[模拟响应] 收到您的请求: {last_message[:100]}..."
    
    def chat_stream(
        self,
        messages: List[Dict[str, str]],
        max_tokens: int = None,
        temperature: float = None,
        stop: List[str] = None,
    ) -> Generator[str, None, None]:
        """多轮对话（流式输出）
        
        Args:
            messages: 消息列表
            max_tokens: 最大生成token数
            temperature: 温度参数
            stop: 停止符列表
            
        Yields:
            生成的文本片段
        """
        max_tokens = max_tokens or self.max_tokens
        temperature = temperature or self.temperature
        
        try:
            # 使用OpenAI client调用（流式）
            kwargs = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": True
            }
            
            if stop:
                kwargs["stop"] = stop
            
            completion = self.client.chat.completions.create(**kwargs)
            
            # 逐个yield文本片段
            for chunk in completion:
                if len(chunk.choices) > 0 and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        
        except Exception as e:
            logger.error(f"流式对话失败: {e}")
            yield f"[错误] {str(e)}"
    
    def _encode_image(self, image_path: str = None, image_data: bytes = None) -> str:
        """编码图像为base64字符串
        
        Args:
            image_path: 图像路径
            image_data: 图像二进制数据
            
        Returns:
            base64编码的图像字符串
        """
        if image_data:
            # 如果提供了图像数据，直接编码
            return base64.b64encode(image_data).decode("utf-8")
        elif image_path:
            # 如果提供了图像路径，读取并编码
            image_path = Path(image_path)
            if not image_path.exists():
                raise FileNotFoundError(f"图像文件不存在: {image_path}")
            
            with open(image_path, "rb") as image_file:
                return base64.b64encode(image_file.read()).decode("utf-8")
        else:
            raise ValueError("必须提供 image_path 或 image_data")
    
    def generate_with_vision(
        self,
        text: str,
        image_path: str = None,
        image_data: bytes = None,
        max_tokens: int = None,
        temperature: float = None,
        stream: bool = False,
    ) -> str:
        """多模态生成（文本+图像）
        
        Args:
            text: 文本输入
            image_path: 图像路径
            image_data: 图像数据（二进制）
            max_tokens: 最大生成token数
            temperature: 温度参数
            stream: 是否使用流式输出
            
        Returns:
            生成的文本
        """
        if not image_path and not image_data:
            raise ValueError("必须提供 image_path 或 image_data")
        
        try:
            # 编码图像
            base64_image = self._encode_image(image_path, image_data)
            
            # 构建消息
            content = []
            
            # 添加图像
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"
                }
            })
            
            # 添加文本（如果有）
            if text:
                content.append({
                    "type": "text",
                    "text": text
                })
            
            messages = [
                {
                    "role": "user",
                    "content": content
                }
            ]
            
            # 调用API
            max_tokens = max_tokens or self.max_tokens
            temperature = temperature or self.temperature
            
            kwargs = {
                "model": self.model_name,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "stream": stream
            }
            
            if stream:
                # 流式输出
                return self._stream_response(kwargs)
            else:
                # 非流式输出
                response = self.client.chat.completions.create(**kwargs)
                return response.choices[0].message.content
        
        except Exception as e:
            logger.error(f"多模态生成失败: {e}")
            return f"[错误] 多模态生成失败: {str(e)}"
    
    def _stream_response(self, kwargs: dict) -> str:
        """处理流式响应
        
        Args:
            kwargs: API调用参数
            
        Returns:
            完整的响应文本
        """
        try:
            completion = self.client.chat.completions.create(**kwargs)
            
            full_response = ""
            for chunk in completion:
                if len(chunk.choices) > 0 and chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_response += content
                    # 可以在这里添加实时打印
                    # print(content, end="", flush=True)
            
            return full_response
        
        except Exception as e:
            logger.error(f"流式响应处理失败: {e}")
            return ""
    
    def generate_with_vision_stream(
        self,
        text: str,
        image_path: str = None,
        image_data: bytes = None,
        max_tokens: int = None,
        temperature: float = None,
    ) -> Generator[str, None, None]:
        """多模态生成（流式输出）
        
        Args:
            text: 文本输入
            image_path: 图像路径
            image_data: 图像数据（二进制）
            max_tokens: 最大生成token数
            temperature: 温度参数
            
        Yields:
            生成的文本片段
        """
        if not image_path and not image_data:
            raise ValueError("必须提供 image_path 或 image_data")
        
        try:
            # 编码图像
            base64_image = self._encode_image(image_path, image_data)
            
            # 构建消息
            content = []
            
            # 添加图像
            content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{base64_image}"
                }
            })
            
            # 添加文本（如果有）
            if text:
                content.append({
                    "type": "text",
                    "text": text
                })
            
            messages = [
                {
                    "role": "user",
                    "content": content
                }
            ]
            
            # 调用API（流式）
            max_tokens = max_tokens or self.max_tokens
            temperature = temperature or self.temperature
            
            completion = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                stream=True
            )
            
            # 逐个yield文本片段
            for chunk in completion:
                if len(chunk.choices) > 0 and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        
        except Exception as e:
            logger.error(f"多模态流式生成失败: {e}")
            yield f"[错误] {str(e)}"

