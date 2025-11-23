"""搜索智能体 - Search Agent"""

from typing import Dict, Any, List, Tuple
from loguru import logger
import os

from models.ernie_model import ERNIEModel
from knowledge_base.vector_store import VectorStore
from knowledge_base.knowledge_graph import KnowledgeGraph


class SearchAgent:
    """搜索智能体，负责混合检索和多模态RAG"""
    
    def __init__(
        self,
        config: Dict[str, Any],
        vector_store: VectorStore,
        knowledge_graph: KnowledgeGraph
    ):
        """初始化Search Agent
        
        Args:
            config: 配置字典
            vector_store: 向量存储实例
            knowledge_graph: 知识图谱实例
        """
        self.config = config
        self.vector_store = vector_store
        self.knowledge_graph = knowledge_graph
        
        # 初始化ERNIE模型（多模态）
        model_config = config.get('models', {}).get('search_agent', {})
        self.model = ERNIEModel(
            model_name=model_config.get('model_name', 'ERNIE-4.5-VL-28B-A3B'),
            max_tokens=model_config.get('max_tokens', 32768),
            temperature=model_config.get('temperature', 0.5),
        )
        
        # 检索策略
        deep_research_config = config.get('deep_research', {})
        self.retrieval_strategy = deep_research_config.get('retrieval_strategy', 'hybrid')
        
        # 检索参数
        kb_config = config.get('knowledge_base', {})
        self.top_k = kb_config.get('top_k', 10)
        
        logger.info("Search Agent初始化完成")
    
    def search(
        self,
        question: str,
        context: Dict[str, Any] = None,
        previous_answers: List[str] = None
    ) -> Dict[str, Any]:
        """执行搜索任务
        
        Args:
            question: 问题
            context: 上下文信息
            previous_answers: 前置问题的答案列表
            
        Returns:
            搜索结果，包含检索到的文档、图表等
        """
        logger.info(f"开始搜索: {question}")
        
        # 1. 查询优化
        optimized_query = self._optimize_query(question, previous_answers)
        
        # 2. 执行混合检索
        if self.retrieval_strategy == 'vector':
            retrieval_results = self._vector_search(optimized_query)
        elif self.retrieval_strategy == 'graph':
            retrieval_results = self._graph_search(optimized_query)
        else:  # hybrid
            retrieval_results = self._hybrid_search(optimized_query)
        
        # 3. 提取多模态内容
        multimodal_content = self._extract_multimodal_content(retrieval_results)
        
        # 4. 构建优化的上下文
        optimized_context = self._build_context(
            question=question,
            retrieval_results=retrieval_results,
            multimodal_content=multimodal_content,
            previous_answers=previous_answers
        )
        
        logger.info(f"搜索完成，检索到 {len(retrieval_results)} 条相关文档")
        
        return {
            'question': question,
            'optimized_query': optimized_query,
            'retrieval_results': retrieval_results,
            'multimodal_content': multimodal_content,
            'context': optimized_context,
        }
    
    def _optimize_query(
        self,
        question: str,
        previous_answers: List[str] = None
    ) -> str:
        """优化查询语句
        
        Args:
            question: 原始问题
            previous_answers: 前置答案
            
        Returns:
            优化后的查询
        """
        # 如果有前置答案，结合前置答案优化查询
        if previous_answers:
            context_summary = "\n".join([f"- {ans[:100]}..." for ans in previous_answers[-3:]])
            
            prompt = f"""基于以下上下文信息，优化查询语句以便更好地检索相关文档。

上下文：
{context_summary}

原始问题：{question}

请生成一个优化的查询语句（简洁、包含关键词）："""
            
            optimized = self.model.generate(prompt, temperature=0.3)
            return optimized.strip()
        
        return question
    
    def _vector_search(self, query: str) -> List[Dict[str, Any]]:
        """向量检索
        
        Args:
            query: 查询文本
            
        Returns:
            检索结果
        """
        results = self.vector_store.search(query, top_k=self.top_k)
        
        for result in results:
            result['source'] = 'vector_db'
        
        return results
    
    def _graph_search(self, query: str) -> List[Dict[str, Any]]:
        """知识图谱检索
        
        Args:
            query: 查询文本
            
        Returns:
            检索结果
        """
        # 搜索相关实体
        entities = self.knowledge_graph.search_entities(query)
        
        results = []
        for entity in entities[:self.top_k]:
            entity_id = entity['entity_id']
            
            # 获取实体的邻居节点
            neighbors = self.knowledge_graph.get_neighbors(entity_id, direction='both')
            
            # 构建子图描述
            subgraph_desc = f"实体: {entity_id}\n"
            subgraph_desc += f"类型: {entity.get('attributes', {}).get('entity_type', 'unknown')}\n"
            subgraph_desc += f"相关实体: {', '.join([n['entity_id'] for n in neighbors[:5]])}\n"
            
            results.append({
                'text': subgraph_desc,
                'entity_id': entity_id,
                'entity': entity,
                'neighbors': neighbors,
                'source': 'knowledge_graph',
                'score': 1.0,
            })
        
        return results
    
    def _hybrid_search(self, query: str) -> List[Dict[str, Any]]:
        """混合检索（向量+图谱）
        
        Args:
            query: 查询文本
            
        Returns:
            检索结果
        """
        # 向量检索
        vector_results = self._vector_search(query)
        
        # 图谱检索
        graph_results = self._graph_search(query)
        
        # 合并结果（这里采用简单的拼接，实际可以做重排序）
        all_results = vector_results + graph_results
        
        # 去重（基于文本相似度）
        unique_results = []
        seen_texts = set()
        
        for result in all_results:
            text = result.get('text', '')
            # 简单的去重策略
            text_key = text[:100]
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                unique_results.append(result)
        
        # 限制返回数量
        return unique_results[:self.top_k]
    
    def _extract_multimodal_content(
        self,
        retrieval_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """提取多模态内容（图表等）
        
        Args:
            retrieval_results: 检索结果
            
        Returns:
            多模态内容
        """
        figures = []
        tables = []
        formulas = []
        
        for result in retrieval_results:
            text = result.get('text', '')
            
            # 检测文本中是否提及图表
            if any(keyword in text for keyword in ['图', '图片', '图表', 'Figure', 'Fig.']):
                # TODO: 定位到原始PDF中的图片
                figures.append({
                    'description': text[:200],
                    'source': result.get('source'),
                })
            
            if any(keyword in text for keyword in ['表', '表格', 'Table']):
                tables.append({
                    'description': text[:200],
                    'source': result.get('source'),
                })
            
            # 提取公式
            if result.get('formulas'):
                formulas.extend(result.get('formulas', []))
        
        return {
            'figures': figures,
            'tables': tables,
            'formulas': formulas,
        }
    
    def _build_context(
        self,
        question: str,
        retrieval_results: List[Dict[str, Any]],
        multimodal_content: Dict[str, Any],
        previous_answers: List[str] = None
    ) -> str:
        """构建优化的上下文
        
        Args:
            question: 问题
            retrieval_results: 检索结果
            multimodal_content: 多模态内容
            previous_answers: 前置答案
            
        Returns:
            上下文文本
        """
        context_parts = []
        
        # 1. 前置问题的答案
        if previous_answers:
            context_parts.append("=== 背景信息 ===")
            for i, ans in enumerate(previous_answers[-3:], 1):
                context_parts.append(f"{i}. {ans}")
            context_parts.append("")
        
        # 2. 检索到的文档
        context_parts.append("=== 相关文档 ===")
        for i, result in enumerate(retrieval_results[:5], 1):
            text = result.get('text', '')
            source = result.get('source', 'unknown')
            score = result.get('score', 0.0)
            
            context_parts.append(f"\n[文档 {i}] (来源: {source}, 相关度: {score:.2f})")
            context_parts.append(text[:500])  # 限制长度
        
        # 3. 多模态内容
        if multimodal_content['figures']:
            context_parts.append("\n=== 相关图表 ===")
            for i, fig in enumerate(multimodal_content['figures'][:3], 1):
                context_parts.append(f"{i}. {fig['description']}")
        
        if multimodal_content['tables']:
            context_parts.append("\n=== 相关表格 ===")
            for i, table in enumerate(multimodal_content['tables'][:3], 1):
                context_parts.append(f"{i}. {table['description']}")
        
        if multimodal_content['formulas']:
            context_parts.append("\n=== 相关公式 ===")
            for i, formula in enumerate(multimodal_content['formulas'][:5], 1):
                context_parts.append(f"{i}. {formula}")
        
        return "\n".join(context_parts)
    
    def analyze_image(self, image_path: str, question: str) -> str:
        """分析图像内容（多模态理解）
        
        Args:
            image_path: 图像路径
            question: 关于图像的问题
            
        Returns:
            图像分析结果
        """
        if not os.path.exists(image_path):
            logger.error(f"图像文件不存在: {image_path}")
            return ""
        
        prompt = f"请分析这张图片，并回答以下问题：{question}"
        
        result = self.model.generate_with_vision(
            text=prompt,
            image_path=image_path,
        )
        
        return result

