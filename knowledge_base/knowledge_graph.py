"""知识图谱模块"""

import networkx as nx
import pickle
from pathlib import Path
from typing import List, Dict, Any, Set, Tuple
from loguru import logger
import json


class KnowledgeGraph:
    """知识图谱类，基于NetworkX构建和查询知识网络"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化知识图谱
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.kg_path = Path(config.get('knowledge_graph_path', './data/knowledge_graph'))
        self.kg_path.mkdir(parents=True, exist_ok=True)
        
        # 创建有向图
        self.graph = nx.DiGraph()
        
        # 实体类型
        self.entity_types = config.get('entity_types', [
            'title', 'research_background', 'classification_tags', 'key_contributions',
            'methodology', 'datasets', 'results', 'metrics',
            'formulas', 'algorithm', 'figure', 'table', 'limitations'
        ])
        
        # 尝试加载已有图谱
        self._load_graph()
        
        logger.info("知识图谱初始化完成")
    
    def add_entity(
        self,
        entity_id: str,
        entity_type: str,
        attributes: Dict[str, Any] = None
    ) -> None:
        """添加实体
        
        Args:
            entity_id: 实体ID
            entity_type: 实体类型
            attributes: 实体属性
        """
        if entity_type not in self.entity_types:
            logger.warning(f"未知的实体类型: {entity_type}")
        
        attrs = attributes or {}
        attrs['entity_type'] = entity_type
        
        self.graph.add_node(entity_id, **attrs)
    
    def add_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        attributes: Dict[str, Any] = None
    ) -> None:
        """添加关系
        
        Args:
            source_id: 源实体ID
            target_id: 目标实体ID
            relation_type: 关系类型
            attributes: 关系属性
        """
        if source_id not in self.graph:
            logger.warning(f"源实体不存在: {source_id}")
            return
        
        if target_id not in self.graph:
            logger.warning(f"目标实体不存在: {target_id}")
            return
        
        attrs = attributes or {}
        attrs['relation_type'] = relation_type
        
        self.graph.add_edge(source_id, target_id, **attrs)
    
    def get_entity(self, entity_id: str) -> Dict[str, Any]:
        """获取实体信息
        
        Args:
            entity_id: 实体ID
            
        Returns:
            实体属性字典
        """
        if entity_id not in self.graph:
            return {}
        
        return dict(self.graph.nodes[entity_id])
    
    def get_neighbors(
        self,
        entity_id: str,
        relation_type: str = None,
        direction: str = 'both'
    ) -> List[Dict[str, Any]]:
        """获取邻居节点
        
        Args:
            entity_id: 实体ID
            relation_type: 关系类型过滤
            direction: 方向 ('in', 'out', 'both')
            
        Returns:
            邻居节点列表
        """
        if entity_id not in self.graph:
            return []
        
        neighbors = []
        
        # 出边（outgoing）
        if direction in ['out', 'both']:
            for target in self.graph.successors(entity_id):
                edge_data = self.graph[entity_id][target]
                
                if relation_type and edge_data.get('relation_type') != relation_type:
                    continue
                
                neighbors.append({
                    'entity_id': target,
                    'direction': 'out',
                    'relation': edge_data.get('relation_type'),
                    'attributes': dict(self.graph.nodes[target])
                })
        
        # 入边（incoming）
        if direction in ['in', 'both']:
            for source in self.graph.predecessors(entity_id):
                edge_data = self.graph[source][entity_id]
                
                if relation_type and edge_data.get('relation_type') != relation_type:
                    continue
                
                neighbors.append({
                    'entity_id': source,
                    'direction': 'in',
                    'relation': edge_data.get('relation_type'),
                    'attributes': dict(self.graph.nodes[source])
                })
        
        return neighbors
    
    def find_path(
        self,
        source_id: str,
        target_id: str,
        max_length: int = 5
    ) -> List[List[str]]:
        """查找两个实体之间的路径
        
        Args:
            source_id: 源实体ID
            target_id: 目标实体ID
            max_length: 最大路径长度
            
        Returns:
            路径列表
        """
        if source_id not in self.graph or target_id not in self.graph:
            return []
        
        try:
            # 查找所有简单路径
            paths = list(nx.all_simple_paths(
                self.graph,
                source_id,
                target_id,
                cutoff=max_length
            ))
            return paths
        except nx.NetworkXNoPath:
            return []
    
    def get_subgraph(
        self,
        entity_ids: List[str],
        depth: int = 1
    ) -> nx.DiGraph:
        """获取以指定实体为中心的子图
        
        Args:
            entity_ids: 实体ID列表
            depth: 扩展深度
            
        Returns:
            子图
        """
        # 收集所有相关节点
        nodes = set(entity_ids)
        
        for _ in range(depth):
            new_nodes = set()
            for node in nodes:
                if node in self.graph:
                    # 添加邻居
                    new_nodes.update(self.graph.successors(node))
                    new_nodes.update(self.graph.predecessors(node))
            nodes.update(new_nodes)
        
        # 创建子图
        return self.graph.subgraph(nodes).copy()
    
    def query_by_type(self, entity_type: str) -> List[str]:
        """根据类型查询实体
        
        Args:
            entity_type: 实体类型
            
        Returns:
            实体ID列表
        """
        entities = []
        for node, attrs in self.graph.nodes(data=True):
            if attrs.get('entity_type') == entity_type:
                entities.append(node)
        
        return entities
    
    def query_by_attribute(
        self,
        attribute_name: str,
        attribute_value: Any
    ) -> List[str]:
        """根据属性查询实体
        
        Args:
            attribute_name: 属性名
            attribute_value: 属性值
            
        Returns:
            实体ID列表
        """
        entities = []
        for node, attrs in self.graph.nodes(data=True):
            if attrs.get(attribute_name) == attribute_value:
                entities.append(node)
        
        return entities
    
    def search_entities(self, keyword: str) -> List[Dict[str, Any]]:
        """关键词搜索实体
        
        Args:
            keyword: 关键词
            
        Returns:
            匹配的实体列表
        """
        results = []
        keyword_lower = keyword.lower()
        
        for node, attrs in self.graph.nodes(data=True):
            # 在节点ID和属性中搜索
            if keyword_lower in node.lower():
                results.append({
                    'entity_id': node,
                    'match_field': 'entity_id',
                    'attributes': attrs
                })
                continue
            
            # 在属性值中搜索
            for key, value in attrs.items():
                if isinstance(value, str) and keyword_lower in value.lower():
                    results.append({
                        'entity_id': node,
                        'match_field': key,
                        'attributes': attrs
                    })
                    break
        
        return results
    
    def extract_relations(
        self,
        text: str,
        entities: Dict[str, List[str]]
    ) -> List[Tuple[str, str, str]]:
        """从文本中抽取实体关系（简化版本）
        
        Args:
            text: 文本
            entities: 实体字典
            
        Returns:
            关系三元组列表 (source, relation, target)
        """
        # TODO: 集成ERNIE模型进行关系抽取
        # 这里提供一个简化的基于规则的实现
        relations = []
        
        # 简单的共现关系
        all_entities = []
        for entity_type, entity_list in entities.items():
            all_entities.extend([(e, entity_type) for e in entity_list])
        
        # 如果实体在同一段落中出现，建立"相关"关系
        for i, (entity1, type1) in enumerate(all_entities):
            for entity2, type2 in all_entities[i+1:]:
                if entity1 in text and entity2 in text:
                    relations.append((entity1, 'related_to', entity2))
        
        return relations
    
    def save_graph(self) -> None:
        """保存图谱到磁盘"""
        # 保存为GraphML格式
        graphml_path = self.kg_path / 'knowledge_graph.graphml'
        nx.write_graphml(self.graph, str(graphml_path))
        
        # 保存为pickle格式（保留所有属性）
        pickle_path = self.kg_path / 'knowledge_graph.pkl'
        with open(pickle_path, 'wb') as f:
            pickle.dump(self.graph, f)
        
        logger.info(f"知识图谱已保存到: {self.kg_path}")
    
    def _load_graph(self) -> None:
        """从磁盘加载图谱"""
        pickle_path = self.kg_path / 'knowledge_graph.pkl'
        
        if not pickle_path.exists():
            logger.info("未找到已有图谱，将创建新图谱")
            return
        
        try:
            with open(pickle_path, 'rb') as f:
                self.graph = pickle.load(f)
            
            logger.info(f"成功加载图谱，节点数: {self.graph.number_of_nodes()}, "
                       f"边数: {self.graph.number_of_edges()}")
        
        except Exception as e:
            logger.error(f"加载图谱失败: {e}")
            self.graph = nx.DiGraph()
    
    def clear(self) -> None:
        """清空图谱"""
        self.graph.clear()
        logger.info("知识图谱已清空")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取图谱统计信息"""
        return {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'entity_types': self.entity_types,
            'is_connected': nx.is_weakly_connected(self.graph) if self.graph.number_of_nodes() > 0 else False,
        }

