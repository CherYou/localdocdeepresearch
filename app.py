"""Gradio Web应用"""

import gradio as gr
from pathlib import Path
from loguru import logger
import json

from deep_research_system import DeepResearchSystem
from utils.config import Config


# 初始化系统
config = Config("/home/aistudio/work/config.yaml")
system = DeepResearchSystem()


def build_knowledge_base(pdf_directory: str) -> str:
    """构建知识库
    
    Args:
        pdf_directory: PDF文档目录
        
    Returns:
        构建结果
    """
    try:
        stats = system.build_knowledge_base(pdf_directory)
        
        result = f"""✅ 知识库构建成功！

📊 统计信息：
- 处理PDF数量: {stats['total_pdfs']}
- 文档块数量: {stats['total_chunks']}
- 实体数量: {stats['total_entities']}
- 关系数量: {stats['total_relations']}

📚 向量库统计:
- 总文档数: {stats['vector_store_stats']['total_documents']}
- 向量维度: {stats['vector_store_stats']['embedding_dim']}
- 索引类型: {stats['vector_store_stats']['index_type']}

🕸️ 知识图谱统计:
- 节点数: {stats['knowledge_graph_stats']['total_nodes']}
- 边数: {stats['knowledge_graph_stats']['total_edges']}
"""
        
        return result
    
    except Exception as e:
        logger.error(f"知识库构建失败: {e}")
        return f"❌ 知识库构建失败: {str(e)}"


def conduct_research(question: str, progress=gr.Progress()):
    """执行深度研究（流式输出）
    
    Args:
        question: 研究问题
        progress: 进度条
        
    Yields:
        (DAG可视化, 报告) 的实时更新
    """
    try:
        if not question.strip():
            warning = "请输入研究问题"
            yield warning, warning
            return
        
        progress(0.0, desc="初始化系统...")
        dag_output = "🔄 正在连接深度研究系统...\n"
        report_output = "⌛ 正在准备研究报告...\n"
        yield dag_output, report_output
        
        total_steps = None
        completed_steps = 0
        
        for event in system.research_stream(question):
            if not isinstance(event, dict):
                # 忽略异常格式的事件，继续下一次循环
                continue
            
            event_type = event.get('type', 'unknown')
            
            if event_type == 'system_start':
                progress(0.05, desc="系统已启动")
            
            elif event_type == 'dag_created':
                dag_output = event.get('dag_visualization', dag_output)
                total_steps = event.get('total_steps') or total_steps
                progress(0.15, desc="问题分解完成")
            
            elif event_type == 'step_start':
                step_num = event.get('step_num', completed_steps + 1)
                total_steps = event.get('total_steps') or total_steps
                question_text = event.get('question', '子问题')
                dag_output += f"\n▶ 第 {step_num} 步: {question_text}\n"
            
            elif event_type == 'search_complete':
                num_docs = event.get('num_docs', 0)
                dag_output += f"   🔍 检索完成，参考文档 {num_docs} 条\n"
            
            elif event_type == 'answer_generated':
                answer = event.get('answer', '生成中...')
                dag_output += f"   ✅ 答案: {answer}\n"
                completed_steps = event.get('step_num', completed_steps)
                
                if total_steps:
                    # 0.15 -> 0.85 区间分配给处理过程
                    progress_ratio = 0.15 + 0.7 * (completed_steps / total_steps)
                    progress(progress_ratio, desc="处理中...")
            
            elif event_type == 'all_complete':
                progress(0.9, desc="生成最终报告...")
            
            elif event_type == 'report_generated':
                report_output = event.get('report', report_output)
                progress(1.0, desc="完成！")
            
            elif event_type == 'error':
                error_msg = f"❌ 研究失败: {event.get('error', '未知错误')}"
                yield error_msg, error_msg
                return
            
            yield dag_output, report_output
        
        if not report_output.strip():
            report_output = "⚠️ 未生成报告，请稍后重试"
            yield dag_output, report_output
    
    except Exception as e:
        logger.error(f"研究失败: {e}")
        error_msg = f"❌ 研究失败: {str(e)}"
        yield error_msg, error_msg


def query_knowledge_base(query: str, top_k: int = 5) -> str:
    """查询知识库
    
    Args:
        query: 查询文本
        top_k: 返回结果数量
        
    Returns:
        查询结果
    """
    try:
        if not query.strip():
            return "请输入查询内容"
        
        result = system.query_knowledge_base(query, top_k=top_k)
        
        output = f"🔍 查询: {query}\n\n"
        
        # 向量检索结果
        output += "=== 向量检索结果 ===\n\n"
        for i, doc in enumerate(result['vector_results'], 1):
            text = doc.get('text', '')[:200]
            score = doc.get('score', 0.0)
            output += f"{i}. [相关度: {score:.2f}]\n{text}...\n\n"
        
        # 知识图谱结果
        output += "\n=== 知识图谱结果 ===\n\n"
        for i, entity in enumerate(result['graph_results'], 1):
            entity_id = entity.get('entity_id', '')
            entity_type = entity.get('attributes', {}).get('entity_type', 'unknown')
            output += f"{i}. {entity_id} (类型: {entity_type})\n"
        
        return output
    
    except Exception as e:
        logger.error(f"查询失败: {e}")
        return f"❌ 查询失败: {str(e)}"


def get_system_stats() -> str:
    """获取系统统计信息
    
    Returns:
        统计信息
    """
    try:
        stats = system.get_statistics()
        
        output = f"""📊 系统统计信息

📚 向量库:
- 文档总数: {stats['vector_store']['total_documents']}
- 向量维度: {stats['vector_store']['embedding_dim']}
- 索引类型: {stats['vector_store']['index_type']}
- 索引大小: {stats['vector_store']['index_size']}

🕸️ 知识图谱:
- 节点数: {stats['knowledge_graph']['total_nodes']}
- 边数: {stats['knowledge_graph']['total_edges']}
- 是否连通: {'是' if stats['knowledge_graph']['is_connected'] else '否'}
"""
        
        return output
    
    except Exception as e:
        logger.error(f"获取统计信息失败: {e}")
        return f"❌ 获取统计信息失败: {str(e)}"


# 创建Gradio界面
with gr.Blocks(
    title="Deep Research System",
    theme=gr.themes.Soft()
) as app:
    
    gr.Markdown("""
    # 🔬 Deep Research System
    
    基于多模态多智能体的深度文献研究系统
    
    ## 系统架构
    - **Planning Agent**: 问题分解（DAG结构）
    - **Search Agent**: 混合检索（向量库 + 知识图谱）
    - **Generation Agent**: 报告生成
    """)
    
    with gr.Tabs():
        
        # Tab 1: 知识库构建
        with gr.Tab("📚 知识库构建"):
            gr.Markdown("### 从PDF文档构建知识库")
            
            with gr.Row():
                pdf_dir_input = gr.Textbox(
                    label="PDF文档目录",
                    placeholder="./data/documents",
                    value="./data/documents"
                )
            
            build_btn = gr.Button("🚀 开始构建", variant="primary")
            build_output = gr.Textbox(
                label="构建结果",
                lines=15,
                interactive=False
            )
            
            build_btn.click(
                fn=build_knowledge_base,
                inputs=[pdf_dir_input],
                outputs=[build_output]
            )
        
        # Tab 2: 深度研究
        with gr.Tab("🔬 深度研究"):
            gr.Markdown("### 提出复杂研究问题，系统将自动分解并生成研究报告")
            
            question_input = gr.Textbox(
                label="研究问题",
                placeholder="例如：总结一下2025年关于大模型MoE架构的最新进展",
                lines=3
            )
            
            research_btn = gr.Button("🔍 开始研究", variant="primary")
            
            with gr.Row():
                with gr.Column(scale=1):
                    dag_output = gr.Textbox(
                        label="问题分解（DAG结构）",
                        lines=20,
                        interactive=False
                    )
                
                with gr.Column(scale=2):
                    report_output = gr.Textbox(
                        label="研究报告",
                        lines=20,
                        interactive=False
                    )
            
            research_btn.click(
                fn=conduct_research,
                inputs=[question_input],
                outputs=[dag_output, report_output],
                queue=True
            )
            
            # 示例问题
            gr.Examples(
                examples=[
                    "总结一下2025年关于大模型MoE架构的最新进展",
                    "Transformer架构的核心创新是什么？",
                    "深度学习中的注意力机制有哪些应用？",
                ],
                inputs=[question_input]
            )
        
        # Tab 3: 知识库查询
        with gr.Tab("🔍 知识库查询"):
            gr.Markdown("### 直接查询知识库内容")
            
            with gr.Row():
                query_input = gr.Textbox(
                    label="查询内容",
                    placeholder="输入查询关键词",
                    scale=3
                )
                top_k_input = gr.Slider(
                    minimum=1,
                    maximum=20,
                    value=5,
                    step=1,
                    label="返回结果数",
                    scale=1
                )
            
            query_btn = gr.Button("🔍 查询", variant="primary")
            query_output = gr.Textbox(
                label="查询结果",
                lines=15,
                interactive=False
            )
            
            query_btn.click(
                fn=query_knowledge_base,
                inputs=[query_input, top_k_input],
                outputs=[query_output]
            )
        
        # Tab 4: 系统状态
        with gr.Tab("📊 系统状态"):
            gr.Markdown("### 查看系统统计信息")
            
            stats_btn = gr.Button("🔄 刷新统计", variant="primary")
            stats_output = gr.Textbox(
                label="统计信息",
                lines=15,
                interactive=False
            )
            
            stats_btn.click(
                fn=get_system_stats,
                inputs=[],
                outputs=[stats_output]
            )
            
            # 页面加载时自动获取统计
            app.load(
                fn=get_system_stats,
                inputs=[],
                outputs=[stats_output]
            )
    
    gr.Markdown("""
    ---
    
    ### 📖 使用说明
    
    1. **知识库构建**: 首先上传PDF文档到指定目录，然后点击"开始构建"按钮
    2. **深度研究**: 输入复杂的研究问题，系统将自动分解并生成详细报告
    3. **知识库查询**: 直接查询知识库中的相关内容
    4. **系统状态**: 查看知识库的统计信息
    
    ### ⚙️ 技术栈
    
    - 深度学习框架: PaddlePaddle
    - 向量检索: Faiss + bge-m3
    - 知识图谱: NetworkX
    - 大模型: ERNIE-4.5系列
    - 部署: vLLM
    """)


# 启用队列，避免长时间任务导致超时（兼容不同Gradio版本）
try:
    app.queue(concurrency_count=2, max_size=20)
except TypeError:
    logger.warning("当前Gradio版本不支持concurrency_count参数，已使用默认队列设置")
    app.queue()


if __name__ == "__main__":
    # 获取Gradio配置
    gradio_config = config.gradio
    
    # 启动应用
    app.launch(
        server_name=gradio_config.get('server_name', '0.0.0.0'),
        server_port=gradio_config.get('server_port', 7860),
        share=gradio_config.get('share', False),
        
    )

