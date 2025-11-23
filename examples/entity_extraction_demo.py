"""
命名实体识别示例
演示如何使用ERNIE-4.5模型进行实体提取
支持三种模式：
1. rules - 规则方法（默认，无需额外配置）
2. ernie_api - 远程ERNIE API（需要配置API密钥）
3. ernie_local - 本地vLLM模型（需要安装vLLM和模型文件）
"""

from pathlib import Path
import sys

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from knowledge_base.document_processor import DocumentProcessor


def demo_entity_extraction_rules():
    """演示实体提取功能 - 规则方法"""
    print("\n" + "="*60)
    print("模式1: 规则方法（基于正则表达式）")
    print("="*60 + "\n")
    
    # 配置 - 使用规则方法
    config = {
        'chunk_size': 512,
        'chunk_overlap': 50,
        'ocr': {
            'use_gpu': True,
            'lang': 'ch'
        },
        'ner': {
            'mode': 'rules'  # 规则方法
        }
    }
    
    # 初始化文档处理器
    print("正在初始化文档处理器（规则方法）...")
    processor = DocumentProcessor(config)
    print("初始化完成！\n")
    
    # 示例文本
    sample_text = """
    标题：基于深度学习的图像识别方法研究
    
    研究背景：随着计算机视觉技术的发展，图像识别已成为人工智能领域的重要研究方向。
    近年来，深度学习方法在图像识别任务中取得了显著成果。
    
    主要贡献：本文提出了一种新的基于Transformer的图像识别架构，在ImageNet数据集上
    达到了95.3%的准确率，相比传统CNN方法提升了3.2个百分点。
    
    方法：采用了ViT（Vision Transformer）算法，结合自注意力机制和多尺度特征融合。
    
    数据集：在ImageNet、COCO和CIFAR-10数据集上进行了实验验证。
    
    实验结果：在ImageNet数据集上，准确率达到95.3%，F1-score为0.94，超越了ResNet-152
    等经典模型的性能。
    
    指标：Accuracy: 95.3%, Precision: 0.95, Recall: 0.93, mAP: 0.91
    
    局限性：本方法在小样本场景下性能有待提升，计算资源需求较高。
    """
    
    # 定义要提取的实体类型
    entity_types = [
        'title',                # 标题
        'research_background',  # 研究背景
        'key_contributions',    # 关键贡献
        'methodology',          # 方法
        'datasets',             # 数据集
        'results',              # 结果
        'metrics',              # 指标
        'algorithm',            # 算法
        'limitations'           # 局限性
    ]
    
    print("=" * 60)
    print("开始提取实体...")
    print("=" * 60)
    
    # 提取实体
    entities = processor.extract_entities(sample_text, entity_types)
    
    # 显示结果
    print("\n提取结果：\n")
    for entity_type, entity_list in entities.items():
        chinese_name = processor.entity_type_mapping.get(entity_type, entity_type)
        print(f"【{chinese_name}】({entity_type})")
        if entity_list:
            for idx, entity in enumerate(entity_list, 1):
                print(f"  {idx}. {entity}")
        else:
            print("  (未找到)")
        print()
    
    # 统计信息
    total_entities = sum(len(v) for v in entities.values())
    print("=" * 60)
    print(f"总共提取了 {total_entities} 个实体")
    print("=" * 60)


def demo_entity_extraction_ernie_api():
    """演示实体提取功能 - ERNIE API"""
    print("\n" + "="*60)
    print("模式2: ERNIE API（远程调用）")
    print("="*60 + "\n")
    
    # 配置 - 使用ERNIE API
    config = {
        'chunk_size': 512,
        'chunk_overlap': 50,
        'ocr': {
            'use_gpu': True,
            'lang': 'ch'
        },
        'ner': {
            'mode': 'ernie_api',
            'api_key': 'your_api_key_here',  # 请替换为实际API密钥
            'base_url': 'https://aip.baidubce.com/rpc/2.0/ai_custom/v1/wenxinworkshop/chat',
            'model_name': 'ernie-4.5-8k-latest'
        }
    }
    
    # 初始化文档处理器
    print("正在初始化文档处理器（ERNIE API）...")
    processor = DocumentProcessor(config)
    print("初始化完成！\n")
    
    # 示例文本（简短版，节省API调用）
    sample_text = """
    标题：基于Transformer的图像识别方法
    方法：采用了ViT算法
    数据集：ImageNet、COCO
    结果：准确率达到95.3%
    """
    
    # 定义要提取的实体类型
    entity_types = ['title', 'methodology', 'datasets', 'results']
    
    print("=" * 60)
    print("开始提取实体（使用ERNIE API）...")
    print("=" * 60)
    
    # 提取实体
    entities = processor.extract_entities(sample_text, entity_types)
    
    # 显示结果
    print("\n提取结果：\n")
    for entity_type, entity_list in entities.items():
        chinese_name = processor.entity_type_mapping.get(entity_type, entity_type)
        print(f"【{chinese_name}】({entity_type})")
        if entity_list:
            for idx, entity in enumerate(entity_list, 1):
                print(f"  {idx}. {entity}")
        else:
            print("  (未找到)")
        print()
    
    # 统计信息
    total_entities = sum(len(v) for v in entities.values())
    print("=" * 60)
    print(f"总共提取了 {total_entities} 个实体")
    print("=" * 60)


def demo_entity_extraction_ernie_local():
    """演示实体提取功能 - 本地vLLM"""
    print("\n" + "="*60)
    print("模式3: 本地vLLM模型（高性能）")
    print("="*60 + "\n")
    
    # 配置 - 使用本地vLLM
    config = {
        'chunk_size': 512,
        'chunk_overlap': 50,
        'ocr': {
            'use_gpu': True,
            'lang': 'ch'
        },
        'ner': {
            'mode': 'ernie_local',
            'local_model_path': '/share/project/models/Qwen/Qwen3-32B',  # 请替换为实际模型路径
            'tensor_parallel_size': 2  # 使用2个GPU
        }
    }
    
    # 初始化文档处理器
    print("正在初始化文档处理器（本地vLLM）...")
    print("注意：首次加载模型可能需要较长时间...")
    processor = DocumentProcessor(config)
    print("初始化完成！\n")
    
    # 示例文本
    sample_text = """
    标题：大规模语言模型的高效推理方法研究
    研究背景：随着大语言模型参数规模不断增长，推理效率成为制约其应用的关键因素。
    方法：提出了基于vLLM的分布式推理框架，采用PagedAttention机制优化显存管理。
    数据集：在WikiText-103和C4数据集上进行了测试。
    结果：相比传统方法，推理吞吐量提升2.3倍，延迟降低40%。
    """
    
    # 定义要提取的实体类型
    entity_types = ['title', 'research_background', 'methodology', 'datasets', 'results']
    
    print("=" * 60)
    print("开始提取实体（使用本地vLLM）...")
    print("=" * 60)
    
    # 提取实体
    entities = processor.extract_entities(sample_text, entity_types)
    
    # 显示结果
    print("\n提取结果：\n")
    for entity_type, entity_list in entities.items():
        chinese_name = processor.entity_type_mapping.get(entity_type, entity_type)
        print(f"【{chinese_name}】({entity_type})")
        if entity_list:
            for idx, entity in enumerate(entity_list, 1):
                print(f"  {idx}. {entity}")
        else:
            print("  (未找到)")
        print()
    
    # 统计信息
    total_entities = sum(len(v) for v in entities.values())
    print("=" * 60)
    print(f"总共提取了 {total_entities} 个实体")
    print("=" * 60)


def demo_pdf_processing():
    """演示PDF文档处理和实体提取"""
    
    # 配置
    config = {
        'chunk_size': 512,
        'chunk_overlap': 50,
        'ocr': {
            'use_gpu': True,
            'lang': 'ch'
        }
    }
    
    # 初始化文档处理器
    print("正在初始化文档处理器...")
    processor = DocumentProcessor(config)
    print("初始化完成！\n")
    
    # PDF文件路径（请替换为实际路径）
    pdf_path = "./data/documents/sample.pdf"
    
    if not Path(pdf_path).exists():
        print(f"警告：PDF文件不存在: {pdf_path}")
        print("请将PDF文件放到指定路径，或修改 pdf_path 变量")
        return
    
    print(f"正在处理PDF文件: {pdf_path}")
    
    # 处理PDF
    result = processor.process_pdf(pdf_path)
    
    # 提取实体
    print("\n正在从PDF文本中提取实体...")
    entity_types = [
        'title', 'research_background', 'key_contributions',
        'methodology', 'datasets', 'results', 'metrics',
        'algorithm', 'limitations'
    ]
    
    entities = processor.extract_entities(result['text'], entity_types)
    
    # 显示结果
    print("\n" + "=" * 60)
    print("PDF处理结果")
    print("=" * 60)
    print(f"文件路径: {result['file_path']}")
    print(f"页数: {result['metadata']['page_count']}")
    print(f"文本长度: {len(result['text'])} 字符")
    print(f"表格数量: {len(result['tables'])}")
    print(f"图片数量: {len(result['images'])}")
    print(f"公式数量: {len(result['formulas'])}")
    
    print("\n提取的实体：\n")
    for entity_type, entity_list in entities.items():
        chinese_name = processor.entity_type_mapping.get(entity_type, entity_type)
        print(f"【{chinese_name}】: {len(entity_list)} 个")
        if entity_list:
            # 只显示前3个
            for entity in entity_list[:3]:
                print(f"  - {entity}")
            if len(entity_list) > 3:
                print(f"  ... 还有 {len(entity_list) - 3} 个")
        print()


if __name__ == "__main__":
    print("=" * 60)
    print("命名实体识别演示 - 基于ERNIE-4.5模型")
    print("=" * 60)
    print()
    
    # 选择演示模式
    print("请选择演示模式：")
    print("1. 规则方法提取（默认，无需额外配置）")
    print("2. ERNIE API提取（需要API密钥）")
    print("3. 本地vLLM提取（需要安装vLLM和模型）")
    print("4. PDF文档处理演示")
    print()
    
    choice = input("请输入选项 (1-4，直接回车默认选1): ").strip() or "1"
    print()
    
    if choice == "1":
        demo_entity_extraction_rules()
    elif choice == "2":
        demo_entity_extraction_ernie_api()
    elif choice == "3":
        demo_entity_extraction_ernie_local()
    elif choice == "4":
        demo_pdf_processing()
    else:
        print("无效的选项，使用默认选项1")
        demo_entity_extraction_rules()

