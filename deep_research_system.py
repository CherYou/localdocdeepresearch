"""Deep Research System - 多智能体协同研究系统"""

import networkx as nx
from typing import Dict, Any, Optional
from pathlib import Path
from loguru import logger

from utils.config import Config
from utils.logger import setup_logger
from knowledge_base import VectorStore, KnowledgeGraph, DocumentProcessor
from agents import PlanningAgent, SearchAgent, GenerationAgent


class DeepResearchSystem:
    """Deep Research System - 基于多模态多智能体的深度研究系统"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """初始化Deep Research System
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        self.config = Config(config_path)
        
        # 初始化日志
        log_config = self.config.logging
        setup_logger(
            log_file=log_config.get('log_file'),
            level=log_config.get('level', 'INFO'),
        )
        
        logger.info("初始化Deep Research System")
        
        # 初始化知识库组件
        kb_config = self.config.knowledge_base
        self.vector_store = VectorStore(kb_config)
        self.knowledge_graph = KnowledgeGraph({
            **kb_config,
            'entity_types': self.config.document_processing.get('entity_types', [])
        })
        self.document_processor = DocumentProcessor(self.config.document_processing)
        
        # 初始化智能体
        self.planning_agent = PlanningAgent(self.config._config)
        self.search_agent = SearchAgent(
            self.config._config,
            self.vector_store,
            self.knowledge_graph
        )
        self.generation_agent = GenerationAgent(self.config._config)
        
        logger.info("Deep Research System初始化完成")
    
    def build_knowledge_base(self, pdf_directory: str) -> Dict[str, Any]:
        """从文档构建知识库（支持PDF和Markdown）
        
        Args:
            pdf_directory: 文档目录
            
        Returns:
            构建统计信息
        """
        logger.info(f"开始构建知识库: {pdf_directory}")
        
        pdf_dir = Path(pdf_directory)
        if not pdf_dir.exists():
            raise FileNotFoundError(f"目录不存在: {pdf_directory}")
        
        # 支持的文件扩展名
        extensions = ['.pdf', '.md']
        found_files = []
    
        # 递归遍历目录查找文件
        for item in pdf_dir.rglob('*'):
            if item.is_file() and item.suffix.lower() in extensions:
                found_files.append(item)
                logger.debug(f"找到文件: {item}")
        
        logger.info(f"找到 {len(found_files)} 个文件")
        
        all_documents = []
        total_entities = 0
        total_relations = 0
        
        # 可选：限制处理数量（测试时使用）
        # files_to_process = found_files[:10]  # 只处理前10个
        files_to_process = found_files  # 处理全部
        
        for file in files_to_process:
            try:
                logger.info(f"处理文件: {file.name}")
                
                # 1. 处理文件
                if file.suffix.lower() == '.pdf':
                    # 处理PDF文件
                    doc_data = self.document_processor.process_pdf(str(file))
                    text = doc_data['text']
                elif file.suffix.lower() == '.md':
                    # 处理Markdown文件
                    with open(file, 'r', encoding='utf-8') as f:
                        text = f.read()
                    doc_data = {'text': text}
                else:
                    logger.warning(f"不支持的文件类型: {file.suffix}")
                    continue
                
                # 2. 文本分块
                chunks = self.document_processor.chunk_text(text)
                
                # 3. 添加到向量库
                for chunk in chunks:
                    chunk['metadata'] = {
                        'file_name': file.name,
                        'file_path': str(file)
                    }
                    all_documents.append(chunk)
                
                # 4. 提取实体并添加到知识图谱
                entity_types = self.config.document_processing.get('entity_types', [])
                entities = self.document_processor.extract_entities(text, entity_types)
                
                for entity_type, entity_list in entities.items():
                    for entity in entity_list:
                        entity_id = f"{file.stem}_{entity_type}_{entity}"
                        self.knowledge_graph.add_entity(
                            entity_id=entity_id,
                            entity_type=entity_type,
                            attributes={
                                'name': entity,
                                'source_file': file.name,
                            }
                        )
                        total_entities += 1
                
                # 5. 提取关系
                relations = self.knowledge_graph.extract_relations(text, entities)
                for source, relation, target in relations:
                    source_id = f"{file.stem}_{source}"
                    target_id = f"{file.stem}_{target}"
                    
                    # 确保实体存在
                    if source_id in self.knowledge_graph.graph and target_id in self.knowledge_graph.graph:
                        self.knowledge_graph.add_relation(
                            source_id=source_id,
                            target_id=target_id,
                            relation_type=relation,
                        )
                        total_relations += 1
                
                logger.info(f"完成处理: {file.name}")
            
            except Exception as e:
                logger.error(f"处理文件失败 {file.name}: {e}")
                import traceback
                logger.error(traceback.format_exc())
                continue
        
        # 批量添加文档到向量库
        if all_documents:
            self.vector_store.add_documents(all_documents)
        
        # 保存知识库
        self.vector_store.save_index()
        self.knowledge_graph.save_graph()
        
        stats = {
            'total_pdfs': len(found_files),
            'total_chunks': len(all_documents),
            'total_entities': total_entities,
            'total_relations': total_relations,
            'vector_store_stats': self.vector_store.get_stats(),
            'knowledge_graph_stats': self.knowledge_graph.get_stats(),
        }
        
        logger.info(f"知识库构建完成: {stats}")
        
        return stats
    
    def research(self, question: str) -> Dict[str, Any]:
        """执行深度研究任务
        
        Args:
            question: 研究问题
            
        Returns:
            研究结果，包含报告和过程信息
        """
        logger.info(f"开始深度研究: {question}")
        
        # 1. Planning Agent: 问题分解
        logger.info("阶段 1/3: 问题分解")
        dag = self.planning_agent.decompose_question(question)
        dag_visualization = self.planning_agent.visualize_dag(dag)
        
        # 2. 按拓扑顺序处理每个子问题
        logger.info("阶段 2/3: 信息检索与答案生成")
        execution_order = self.planning_agent.get_execution_order(dag)
        all_answers = {}
        previous_answers = []
        
        for node_id in execution_order:
            node_data = dag.nodes[node_id]
            sub_question = node_data['question']
            
            logger.info(f"处理子问题 [{node_id}]: {sub_question}")
            
            # 跳过根节点（在最后处理）
            if node_id == "root":
                continue
            
            # Search Agent: 检索相关信息
            search_result = self.search_agent.search(
                question=sub_question,
                previous_answers=previous_answers
            )
            
            # Generation Agent: 生成答案
            answer = self.generation_agent.answer_question(
                question=sub_question,
                context=search_result['context'],
                previous_answers=previous_answers
            )
            
            # 保存答案
            all_answers[node_id] = answer
            previous_answers.append(answer)
            
            # 更新DAG节点状态
            dag.nodes[node_id]['status'] = 'completed'
            dag.nodes[node_id]['answer'] = answer
        
        # 3. Generation Agent: 生成最终报告
        logger.info("阶段 3/3: 生成研究报告")
        final_report = self.generation_agent.generate_report(
            original_question=question,
            dag=dag,
            all_answers=all_answers
        )
        
        result = {
            'question': question,
            'dag': dag,
            'dag_visualization': dag_visualization,
            'sub_questions': {
                node_id: {
                    'question': dag.nodes[node_id]['question'],
                    'answer': all_answers.get(node_id, ''),
                }
                for node_id in execution_order if node_id != 'root'
            },
            'report': final_report,
        }
        
        logger.info("深度研究完成")
        
        return result
    
    def research_stream(self, question: str):
        """执行深度研究任务（流式输出）
        
        Args:
            question: 研究问题
            
        Yields:
            事件字典，包含研究过程的中间结果
        """
        logger.info(f"开始深度研究（流式）: {question}")
        
        # 立即发送启动事件
        yield {
            'type': 'system_start',
            'message': '系统已启动，开始问题分解...'
        }
        
        try:
            # 1. Planning Agent: 问题分解
            logger.info("阶段 1/3: 问题分解")
            dag = self.planning_agent.decompose_question(question)
            dag_visualization = self.planning_agent.visualize_dag(dag)
            
            # 获取执行顺序
            execution_order = self.planning_agent.get_execution_order(dag)
            total_steps = len([n for n in execution_order if n != 'root'])
            
            # 发送DAG创建事件
            yield {
                'type': 'dag_created',
                'dag_visualization': dag_visualization,
                'total_steps': total_steps
            }
            
            # 2. 按拓扑顺序处理每个子问题
            logger.info("阶段 2/3: 信息检索与答案生成")
            all_answers = {}
            previous_answers = []
            step_num = 0
            
            for node_id in execution_order:
                node_data = dag.nodes[node_id]
                sub_question = node_data['question']
                
                # 跳过根节点
                if node_id == "root":
                    continue
                
                step_num += 1
                logger.info(f"处理子问题 [{node_id}]: {sub_question}")
                
                # 发送步骤开始事件
                yield {
                    'type': 'step_start',
                    'step_num': step_num,
                    'total_steps': total_steps,
                    'node_id': node_id,
                    'question': sub_question
                }
                
                # Search Agent: 检索相关信息
                try:
                    search_result = self.search_agent.search(
                        question=sub_question,
                        previous_answers=previous_answers
                    )
                    
                    # 发送检索完成事件
                    yield {
                        'type': 'search_complete',
                        'step_num': step_num,
                        'num_docs': len(search_result.get('relevant_documents', []))
                    }
                except Exception as e:
                    logger.error(f"检索失败: {e}")
                    yield {
                        'type': 'search_complete',
                        'step_num': step_num,
                        'num_docs': 0
                    }
                    search_result = {'context': ''}
                
                # Generation Agent: 生成答案
                try:
                    answer = self.generation_agent.answer_question(
                        question=sub_question,
                        context=search_result.get('context', ''),
                        previous_answers=previous_answers
                    )
                except Exception as e:
                    logger.error(f"答案生成失败: {e}")
                    answer = f"[生成失败: {str(e)}]"
                
                # 发送答案生成事件
                yield {
                    'type': 'answer_generated',
                    'step_num': step_num,
                    'answer': answer
                }
                
                # 保存答案
                all_answers[node_id] = answer
                previous_answers.append(answer)
                
                # 更新DAG节点状态
                dag.nodes[node_id]['status'] = 'completed'
                dag.nodes[node_id]['answer'] = answer
                
                # 发送步骤完成事件
                yield {
                    'type': 'step_complete',
                    'step_num': step_num
                }
            
            # 发送所有子问题完成事件
            yield {
                'type': 'all_complete'
            }
            
            # 3. Generation Agent: 生成最终报告
            logger.info("阶段 3/3: 生成研究报告")
            final_report = self.generation_agent.generate_report(
                original_question=question,
                dag=dag,
                all_answers=all_answers
            )
            
            # 发送报告生成完成事件
            yield {
                'type': 'report_generated',
                'report': final_report
            }
            
            logger.info("深度研究完成")
            
        except Exception as e:
            logger.error(f"深度研究失败: {e}")
            yield {
                'type': 'error',
                'error': str(e)
            }
    
    def query_knowledge_base(self, query: str, top_k: int = 5) -> Dict[str, Any]:
        """查询知识库
        
        Args:
            query: 查询文本
            top_k: 返回结果数量
            
        Returns:
            查询结果
        """
        # 向量检索
        vector_results = self.vector_store.search(query, top_k=top_k)
        
        # 图谱检索
        graph_results = self.knowledge_graph.search_entities(query)
        
        return {
            'query': query,
            'vector_results': vector_results,
            'graph_results': graph_results[:top_k],
        }
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取系统统计信息
        
        Returns:
            统计信息
        """
        return {
            'vector_store': self.vector_store.get_stats(),
            'knowledge_graph': self.knowledge_graph.get_stats(),
        }
    
    def clear_knowledge_base(self) -> None:
        """清空知识库"""
        logger.warning("清空知识库")
        self.vector_store.clear()
        self.knowledge_graph.clear()

