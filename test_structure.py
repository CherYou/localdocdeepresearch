"""测试项目结构和基本导入"""

import sys
import os
from pathlib import Path

# 设置UTF-8编码（Windows兼容）
if sys.platform == 'win32':
    os.environ['PYTHONIOENCODING'] = 'utf-8'

def test_imports():
    """测试模块导入"""
    print("=" * 60)
    print("测试模块导入")
    print("=" * 60)
    
    try:
        # 测试工具模块
        print("\n[测试] utils 模块...")
        from utils.config import Config
        from utils.logger import setup_logger
        print("  - Config: OK")
        print("  - setup_logger: OK")
        
        # 测试模型模块
        print("\n[测试] models 模块...")
        from models.ernie_model import ERNIEModel
        print("  - ERNIEModel: OK")
        
        # 测试知识库模块
        print("\n[测试] knowledge_base 模块...")
        from knowledge_base.vector_store import VectorStore
        from knowledge_base.knowledge_graph import KnowledgeGraph
        from knowledge_base.document_processor import DocumentProcessor
        print("  - VectorStore: OK")
        print("  - KnowledgeGraph: OK")
        print("  - DocumentProcessor: OK")
        
        # 测试智能体模块
        print("\n[测试] agents 模块...")
        from agents.planning_agent import PlanningAgent
        from agents.search_agent import SearchAgent
        from agents.generation_agent import GenerationAgent
        print("  - PlanningAgent: OK")
        print("  - SearchAgent: OK")
        print("  - GenerationAgent: OK")
        
        # 测试核心系统
        print("\n[测试] 核心系统...")
        from deep_research_system import DeepResearchSystem
        print("  - DeepResearchSystem: OK")
        
        print("\n" + "=" * 60)
        print("[成功] 所有模块导入成功！")
        print("=" * 60)
        
        return True
        
    except ImportError as e:
        print(f"\n[错误] 导入失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_config():
    """测试配置文件"""
    print("\n" + "=" * 60)
    print("测试配置文件")
    print("=" * 60)
    
    try:
        from utils.config import Config
        
        config_path = Path("config.yaml")
        if not config_path.exists():
            print("[错误] 配置文件不存在")
            return False
        
        config = Config("config.yaml")
        
        print("\n[成功] 配置文件加载成功")
        print(f"  - 模型配置: {list(config.models.keys())}")
        print(f"  - 知识库路径: {config.knowledge_base.get('vector_db_path')}")
        print(f"  - 日志级别: {config.logging.get('level')}")
        
        return True
        
    except Exception as e:
        print(f"\n[错误] 配置测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_directories():
    """测试目录结构"""
    print("\n" + "=" * 60)
    print("测试目录结构")
    print("=" * 60)
    
    required_dirs = [
        "agents",
        "knowledge_base",
        "models",
        "utils",
        "data",
        "data/documents",
        "data/vector_db",
        "data/knowledge_graph",
        "logs",
    ]
    
    all_exist = True
    for dir_path in required_dirs:
        path = Path(dir_path)
        if path.exists():
            print(f"  [OK] {dir_path}")
        else:
            print(f"  [MISS] {dir_path}")
            all_exist = False
    
    if all_exist:
        print("\n[成功] 所有必需目录都存在")
    else:
        print("\n[警告] 部分目录缺失")
    
    return all_exist


def test_files():
    """测试文件结构"""
    print("\n" + "=" * 60)
    print("测试文件结构")
    print("=" * 60)
    
    required_files = [
        "config.yaml",
        "requirements.txt",
        "README.md",
        "deep_research_system.py",
        "app.py",
        "agents/__init__.py",
        "agents/planning_agent.py",
        "agents/search_agent.py",
        "agents/generation_agent.py",
        "knowledge_base/__init__.py",
        "knowledge_base/vector_store.py",
        "knowledge_base/knowledge_graph.py",
        "knowledge_base/document_processor.py",
        "models/__init__.py",
        "models/ernie_model.py",
        "utils/__init__.py",
        "utils/config.py",
        "utils/logger.py",
    ]
    
    all_exist = True
    for file_path in required_files:
        path = Path(file_path)
        if path.exists():
            size = path.stat().st_size
            print(f"  [OK] {file_path} ({size} bytes)")
        else:
            print(f"  [MISS] {file_path}")
            all_exist = False
    
    if all_exist:
        print("\n[成功] 所有必需文件都存在")
    else:
        print("\n[警告] 部分文件缺失")
    
    return all_exist


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("Deep Research System - 结构测试")
    print("=" * 60)
    
    results = []
    
    # 测试目录
    results.append(("目录结构", test_directories()))
    
    # 测试文件
    results.append(("文件结构", test_files()))
    
    # 测试配置
    results.append(("配置文件", test_config()))
    
    # 测试导入
    results.append(("模块导入", test_imports()))
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    for name, result in results:
        status = "[通过]" if result else "[失败]"
        print(f"{name}: {status}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n所有测试通过！项目结构完整。")
        print("\n下一步:")
        print("  1. 准备PDF文档放入 data/documents/ 目录")
        print("  2. 运行 python start.py 查看系统状态")
        print("  3. 运行 python app.py 启动Web界面")
    else:
        print("\n部分测试失败，请检查项目结构。")
    
    print("=" * 60)


if __name__ == "__main__":
    main()

