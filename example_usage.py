"""使用示例"""

from deep_research_system import DeepResearchSystem


def example_build_knowledge_base():
    """示例：构建知识库"""
    print("=" * 60)
    print("示例 1: 构建知识库")
    print("=" * 60)
    
    # 初始化系统
    system = DeepResearchSystem()
    
    # 从PDF目录构建知识库
    pdf_directory = "./data/documents"
    stats = system.build_knowledge_base(pdf_directory)
    
    print(f"\n构建完成！")
    print(f"处理了 {stats['total_pdfs']} 个PDF文件")
    print(f"生成了 {stats['total_chunks']} 个文档块")


def example_conduct_research():
    """示例：执行研究"""
    print("\n" + "=" * 60)
    print("示例 2: 执行深度研究")
    print("=" * 60)
    
    # 初始化系统
    system = DeepResearchSystem()
    
    # 提出研究问题
    question = "总结一下2025年关于大模型MoE架构的最新进展"
    
    print(f"\n研究问题: {question}")
    print("\n正在研究中...")
    
    # 执行研究
    result = system.research(question)
    
    # 显示问题分解
    print("\n" + "=" * 60)
    print("问题分解 (DAG):")
    print("=" * 60)
    print(result['dag_visualization'])
    
    # 显示子问题和答案
    print("\n" + "=" * 60)
    print("子问题及答案:")
    print("=" * 60)
    for node_id, qa in result['sub_questions'].items():
        print(f"\n[{node_id}] {qa['question']}")
        print(f"答案: {qa['answer'][:200]}...")
    
    # 显示最终报告
    print("\n" + "=" * 60)
    print("最终研究报告:")
    print("=" * 60)
    print(result['report'])


def example_query_knowledge_base():
    """示例：查询知识库"""
    print("\n" + "=" * 60)
    print("示例 3: 查询知识库")
    print("=" * 60)
    
    # 初始化系统
    system = DeepResearchSystem()
    
    # 查询
    query = "Transformer"
    result = system.query_knowledge_base(query, top_k=3)
    
    print(f"\n查询: {query}")
    
    # 显示向量检索结果
    print("\n向量检索结果:")
    for i, doc in enumerate(result['vector_results'], 1):
        print(f"\n{i}. [相关度: {doc['score']:.2f}]")
        print(f"   {doc['text'][:150]}...")
    
    # 显示知识图谱结果
    print("\n知识图谱结果:")
    for i, entity in enumerate(result['graph_results'], 1):
        print(f"{i}. {entity['entity_id']}")


def example_with_custom_config():
    """示例：使用自定义配置"""
    print("\n" + "=" * 60)
    print("示例 4: 使用自定义配置")
    print("=" * 60)
    
    # 可以修改config.yaml文件，或者使用自定义配置路径
    system = DeepResearchSystem(config_path="config.yaml")
    
    # 获取统计信息
    stats = system.get_statistics()
    
    print("\n系统统计:")
    print(f"向量库: {stats['vector_store']}")
    print(f"知识图谱: {stats['knowledge_graph']}")


def main():
    """运行所有示例"""
    print("\n🔬 Deep Research System - 使用示例\n")
    
    # 取消注释想要运行的示例
    
    # example_build_knowledge_base()
    # example_conduct_research()
    # example_query_knowledge_base()
    example_with_custom_config()
    
    print("\n" + "=" * 60)
    print("示例运行完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()

