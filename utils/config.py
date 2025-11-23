"""配置管理模块"""

import yaml
from pathlib import Path
from typing import Any, Dict


class Config:
    """配置管理类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """初始化配置
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = Path(config_path)
        self._config = self._load_config()
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        if not self.config_path.exists():
            raise FileNotFoundError(f"配置文件不存在: {self.config_path}")
        
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置项
        
        Args:
            key: 配置键，支持点号分隔的嵌套键，如 'models.planning_agent.model_name'
            default: 默认值
            
        Returns:
            配置值
        """
        keys = key.split('.')
        value = self._config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """设置配置项
        
        Args:
            key: 配置键
            value: 配置值
        """
        keys = key.split('.')
        config = self._config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: str = None) -> None:
        """保存配置到文件
        
        Args:
            path: 保存路径，默认为原配置文件路径
        """
        save_path = Path(path) if path else self.config_path
        
        with open(save_path, 'w', encoding='utf-8') as f:
            yaml.dump(self._config, f, allow_unicode=True, default_flow_style=False)
    
    @property
    def models(self) -> Dict[str, Any]:
        """获取模型配置"""
        return self._config.get('models', {})
    
    @property
    def knowledge_base(self) -> Dict[str, Any]:
        """获取知识库配置"""
        return self._config.get('knowledge_base', {})
    
    @property
    def document_processing(self) -> Dict[str, Any]:
        """获取文档处理配置"""
        return self._config.get('document_processing', {})
    
    @property
    def deep_research(self) -> Dict[str, Any]:
        """获取深度研究系统配置"""
        return self._config.get('deep_research', {})
    
    @property
    def vllm(self) -> Dict[str, Any]:
        """获取vLLM配置"""
        return self._config.get('vllm', {})
    
    @property
    def gradio(self) -> Dict[str, Any]:
        """获取Gradio配置"""
        return self._config.get('gradio', {})
    
    @property
    def logging(self) -> Dict[str, Any]:
        """获取日志配置"""
        return self._config.get('logging', {})


# 全局配置实例
config = Config()

