"""规划智能体 - Planning Agent"""

import networkx as nx
from typing import Dict, Any, List
from loguru import logger
import json
import re

from models.ernie_model import ERNIEModel


class PlanningAgent:
    """规划智能体，负责将复杂问题分解为DAG结构"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化Planning Agent
        
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 初始化ERNIE模型
        model_config = config.get('models', {}).get('planning_agent', {})
        self.model = ERNIEModel(
            model_name=model_config.get('model_name', 'ERNIE-4.5-21B-A3B-Thinking'),
            max_tokens=model_config.get('max_tokens', 131072),
            temperature=model_config.get('temperature', 0.7),
        )
        
        # DAG参数
        deep_research_config = config.get('deep_research', {})
        self.max_dag_depth = deep_research_config.get('max_dag_depth', 5)
        self.max_sub_questions = deep_research_config.get('max_sub_questions', 5)
        
        logger.info("Planning Agent初始化完成")
    
    def decompose_question(self, question: str) -> nx.DiGraph:
        """将复杂问题分解为DAG结构
        
        Args:
            question: 用户提出的复杂问题
            
        Returns:
            问题分解的DAG图
        """
        logger.info(f"开始问题分解: {question}")
        
        # 构建提示词
        system_prompt = """你是一个专业的研究规划助手。你的任务是将复杂的研究问题分解为一系列相互关联的子问题，形成一个有向无环图（DAG）结构。

要求：
1. 将问题分解为3-5个核心子问题
2. 每个子问题应该是原子性的、可独立回答的
3. 子问题之间应该有清晰的逻辑依赖关系
4. 按照先基础后深入的顺序组织子问题

请以JSON格式返回，格式如下：
{
  "nodes": [
    {"id": "q1", "question": "子问题1", "level": 0},
    {"id": "q2", "question": "子问题2", "level": 1},
    ...
  ],
  "edges": [
    {"from": "q1", "to": "q2"},  // 表示q2依赖q1
    ...
  ]
}
"""
        
        user_prompt = f"""请将以下研究问题分解为DAG结构：

问题：{question}

请给出详细的问题分解方案。"""
        
        # 调用模型
        response = self.model.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7,
        )
        
        # 解析响应
        dag = self._parse_dag_response(response, question)
        
        # 验证和优化DAG
        dag = self._validate_dag(dag)
        
        logger.info(f"问题分解完成，共 {dag.number_of_nodes()} 个子问题")
        
        return dag
    
    def _parse_dag_response(self, response: str, original_question: str) -> nx.DiGraph:
        """解析模型返回的DAG结构
        
        Args:
            response: 模型响应
            original_question: 原始问题
            
        Returns:
            DAG图
        """
        # 尝试提取JSON
        json_pattern = r'\{[\s\S]*\}'
        match = re.search(json_pattern, response)
        
        if match:
            try:
                dag_data = json.loads(match.group())
                return self._build_dag_from_json(dag_data, original_question)
            except json.JSONDecodeError as e:
                logger.error(f"JSON解析失败: {e}")
        
        # 如果解析失败，创建默认DAG
        logger.warning("使用默认问题分解")
        return self._create_default_dag(original_question)
    
    def _build_dag_from_json(
        self,
        dag_data: Dict[str, Any],
        original_question: str
    ) -> nx.DiGraph:
        """从JSON数据构建DAG
        
        Args:
            dag_data: DAG数据
            original_question: 原始问题
            
        Returns:
            DAG图
        """
        dag = nx.DiGraph()
        
        # 添加根节点（原始问题）
        dag.add_node(
            "root",
            question=original_question,
            level=0,
            status="pending",
            answer=""
        )
        
        # 添加子问题节点
        nodes = dag_data.get('nodes', [])
        for node in nodes:
            node_id = node.get('id')
            question = node.get('question')
            level = node.get('level', 1)
            
            if node_id and question:
                dag.add_node(
                    node_id,
                    question=question,
                    level=level,
                    status="pending",
                    answer=""
                )
        
        # 添加边（依赖关系）
        edges = dag_data.get('edges', [])
        for edge in edges:
            from_node = edge.get('from')
            to_node = edge.get('to')
            
            if from_node in dag and to_node in dag:
                dag.add_edge(from_node, to_node)
        
        # 确保所有子问题都连接到根节点
        for node in dag.nodes():
            if node != "root" and dag.in_degree(node) == 0:
                dag.add_edge("root", node)
        
        return dag
    
    def _create_default_dag(self, question: str) -> nx.DiGraph:
        """创建默认的问题分解DAG
        
        Args:
            question: 原始问题
            
        Returns:
            DAG图
        """
        dag = nx.DiGraph()
        
        # 根节点
        dag.add_node(
            "root",
            question=question,
            level=0,
            status="pending",
            answer=""
        )
        
        # 默认分解为3个基础子问题
        sub_questions = [
            f"关于'{question}'的背景知识是什么？",
            f"'{question}'涉及哪些核心概念和技术？",
            f"'{question}'的最新研究进展有哪些？",
        ]
        
        for i, sub_q in enumerate(sub_questions):
            node_id = f"q{i+1}"
            dag.add_node(
                node_id,
                question=sub_q,
                level=1,
                status="pending",
                answer=""
            )
            dag.add_edge("root", node_id)
        
        return dag
    
    def _validate_dag(self, dag: nx.DiGraph) -> nx.DiGraph:
        """验证和优化DAG结构
        
        Args:
            dag: 输入DAG
            
        Returns:
            验证后的DAG
        """
        # 检查是否为DAG
        if not nx.is_directed_acyclic_graph(dag):
            logger.warning("检测到环路，移除环路边")
            # 移除导致环路的边
            try:
                cycles = list(nx.simple_cycles(dag))
                for cycle in cycles:
                    if len(cycle) >= 2:
                        dag.remove_edge(cycle[-1], cycle[0])
            except:
                pass
        
        # 限制深度
        if dag.number_of_nodes() > 0:
            for node in list(dag.nodes()):
                try:
                    depth = nx.shortest_path_length(dag, "root", node)
                    if depth > self.max_dag_depth:
                        logger.warning(f"节点 {node} 深度超限，移除")
                        dag.remove_node(node)
                except nx.NetworkXNoPath:
                    # 无法到达的节点，移除
                    if node != "root":
                        dag.remove_node(node)
        
        # 限制子问题数量
        if dag.number_of_nodes() > self.max_sub_questions + 1:  # +1 for root
            logger.warning(f"子问题数量超限，保留前 {self.max_sub_questions} 个")
            # 保留level最小的节点
            nodes_by_level = sorted(
                [(n, dag.nodes[n].get('level', 999)) for n in dag.nodes() if n != "root"],
                key=lambda x: x[1]
            )
            nodes_to_keep = ["root"] + [n for n, _ in nodes_by_level[:self.max_sub_questions]]
            nodes_to_remove = [n for n in dag.nodes() if n not in nodes_to_keep]
            for node in nodes_to_remove:
                dag.remove_node(node)
        
        return dag
    
    def get_execution_order(self, dag: nx.DiGraph) -> List[str]:
        """获取DAG的拓扑排序执行顺序
        
        Args:
            dag: 问题DAG
            
        Returns:
            节点ID列表（执行顺序）
        """
        try:
            return list(nx.topological_sort(dag))
        except nx.NetworkXError:
            logger.error("DAG包含环路，无法进行拓扑排序")
            return list(dag.nodes())
    
    def visualize_dag(self, dag: nx.DiGraph, output_path: str = None) -> str:
        """可视化DAG结构
        
        Args:
            dag: 问题DAG
            output_path: 输出文件路径
            
        Returns:
            可视化描述文本
        """
        # 生成文本描述
        description = "问题分解结构（DAG）：\n\n"
        
        execution_order = self.get_execution_order(dag)
        
        for i, node_id in enumerate(execution_order):
            node_data = dag.nodes[node_id]
            question = node_data.get('question', '')
            level = node_data.get('level', 0)
            
            indent = "  " * level
            description += f"{i+1}. {indent}[{node_id}] {question}\n"
            
            # 显示依赖
            predecessors = list(dag.predecessors(node_id))
            if predecessors:
                description += f"{indent}   依赖: {', '.join(predecessors)}\n"
        
        # TODO: 如果需要，可以使用matplotlib或graphviz生成图形
        
        return description

