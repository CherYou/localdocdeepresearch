"""启动脚本 - 简化的系统启动"""

import sys
from pathlib import Path
from loguru import logger

# 添加项目根目录到Python路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from utils.config import Config
from deep_research_system import DeepResearchSystem


def main():
    """主函数"""
    print("=" * 60)
    print("🔬 Deep Research System - 启动中...")
    print("=" * 60)
    
    try:
        # 检查配置文件
        config_path = project_root / "config.yaml"
        if not config_path.exists():
            print(f"❌ 配置文件不存在: {config_path}")
            print("请先创建配置文件！")
            return
        
        # 初始化系统
        print("\n📦 初始化系统组件...")
        system = DeepResearchSystem(str(config_path))
        
        # 显示统计信息
        print("\n📊 当前知识库统计:")
        stats = system.get_statistics()
        print(f"  - 向量库文档数: {stats['vector_store']['total_documents']}")
        print(f"  - 知识图谱节点数: {stats['knowledge_graph']['total_nodes']}")
        print(f"  - 知识图谱边数: {stats['knowledge_graph']['total_edges']}")
        
        # 提示用户
        print("\n" + "=" * 60)
        print("✅ 系统初始化完成！")
        print("=" * 60)
        
        print("\n📝 使用方法:")
        print("  1. 构建知识库:")
        print("     python -c \"from start import build_kb; build_kb('./data/documents')\"")
        print("\n  2. 启动Web界面:")
        print("     python app.py")
        print("\n  3. 直接使用API:")
        print("     from deep_research_system import DeepResearchSystem")
        print("     system = DeepResearchSystem()")
        print("     result = system.research('your question')")
        print("=" * 60)
        
    except Exception as e:
        print(f"\n❌ 初始化失败: {e}")
        import traceback
        traceback.print_exc()


def build_kb(pdf_directory: str = "./data/documents"):
    """构建知识库的快捷函数
    
    Args:
        pdf_directory: PDF文档目录
    """
    print(f"\n📚 开始构建知识库: {pdf_directory}")
    
    try:
        system = DeepResearchSystem()
        stats = system.build_knowledge_base(pdf_directory)
        
        print("\n✅ 知识库构建完成！")
        print(f"  - 处理PDF数量: {stats['total_pdfs']}")
        print(f"  - 文档块数量: {stats['total_chunks']}")
        print(f"  - 实体数量: {stats['total_entities']}")
        print(f"  - 关系数量: {stats['total_relations']}")
        
    except Exception as e:
        print(f"\n❌ 构建失败: {e}")
        import traceback
        traceback.print_exc()


def test_research(question: str = "什么是Transformer架构？"):
    """测试研究功能
    
    Args:
        question: 测试问题
    """
    print(f"\n🔬 测试研究功能: {question}")
    
    try:
        system = DeepResearchSystem()
        result = system.research(question)
        
        print("\n" + "=" * 60)
        print("📊 问题分解:")
        print("=" * 60)
        print(result['dag_visualization'])
        
        print("\n" + "=" * 60)
        print("📝 研究报告:")
        print("=" * 60)
        print(result['report'])
        
    except Exception as e:
        print(f"\n❌ 研究失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

