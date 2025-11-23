"""向量存储模块"""

import faiss
import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple
from sentence_transformers import SentenceTransformer
from loguru import logger


class VectorStore:
    """向量存储类，基于Faiss实现高效向量检索"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化向量存储
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.vector_db_path = Path(config.get('vector_db_path', './data/vector_db'))
        self.vector_db_path.mkdir(parents=True, exist_ok=True)
        
        # 加载嵌入模型
        embedding_config = config.get('embedding', {})
        model_name = embedding_config.get('model_name', 'BAAI/bge-m3')
        self.max_length = embedding_config.get('max_length', 8192)
        
        logger.info(f"加载嵌入模型: {model_name}")
        self.embedding_model = SentenceTransformer(model_name)
        
        # 向量维度
        self.embedding_dim = config.get('embedding_dim', 1024)
        
        # Faiss索引
        self.index = None
        self.index_type = config.get('faiss_index_type', 'IVFFlat')
        self.documents = []  # 存储文档信息
        self.doc_id_map = {}  # 文档ID映射
        
        # 检索参数
        self.top_k = config.get('top_k', 10)
        self.similarity_threshold = config.get('similarity_threshold', 0.7)
        
        # 尝试加载已有索引
        self._load_index()
        
        logger.info("向量存储初始化完成")
    
    def _create_index(self, dimension: int) -> faiss.Index:
        """创建Faiss索引
        
        Args:
            dimension: 向量维度
            
        Returns:
            Faiss索引对象
        """
        if self.index_type == 'Flat':
            # 暴力检索，适合小规模数据
            index = faiss.IndexFlatIP(dimension)  # 内积相似度
        
        elif self.index_type == 'IVFFlat':
            # 倒排索引，适合中等规模数据
            nlist = 100  # 聚类中心数量
            quantizer = faiss.IndexFlatIP(dimension)
            index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
        
        elif self.index_type == 'HNSW':
            # 分层可导航小世界图，适合大规模数据
            index = faiss.IndexHNSWFlat(dimension, 32)
        
        else:
            logger.warning(f"未知的索引类型: {self.index_type}，使用默认Flat索引")
            index = faiss.IndexFlatIP(dimension)
        
        logger.info(f"创建{self.index_type}索引，维度: {dimension}")
        return index
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """将文本编码为向量
        
        Args:
            texts: 文本列表
            
        Returns:
            向量矩阵
        """
        # 截断过长的文本
        truncated_texts = [text[:self.max_length] for text in texts]
        
        # 编码
        embeddings = self.embedding_model.encode(
            truncated_texts,
            normalize_embeddings=True,  # 归一化，用于余弦相似度
            show_progress_bar=True,
        )
        
        return embeddings.astype('float32')
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        """添加文档到向量库
        
        Args:
            documents: 文档列表，每个文档包含text和metadata
        """
        if not documents:
            return
        
        logger.info(f"添加 {len(documents)} 个文档到向量库")
        
        # 提取文本
        texts = [doc['text'] for doc in documents]
        
        # 编码为向量
        embeddings = self.encode_texts(texts)
        
        # 创建索引（如果还没有）
        if self.index is None:
            self.index = self._create_index(embeddings.shape[1])
            self.embedding_dim = embeddings.shape[1]
            
            # 如果是IVFFlat，需要训练
            if self.index_type == 'IVFFlat':
                logger.info("训练IVFFlat索引...")
                self.index.train(embeddings)
        
        # 添加向量到索引
        start_id = len(self.documents)
        self.index.add(embeddings)
        
        # 保存文档信息
        for i, doc in enumerate(documents):
            doc_id = start_id + i
            self.documents.append(doc)
            self.doc_id_map[doc_id] = doc
        
        logger.info(f"向量库当前文档数: {len(self.documents)}")
    
    def search(
        self,
        query: str,
        top_k: int = None,
        filter_func: callable = None
    ) -> List[Dict[str, Any]]:
        """搜索相似文档
        
        Args:
            query: 查询文本
            top_k: 返回top-k结果
            filter_func: 过滤函数
            
        Returns:
            搜索结果列表
        """
        if self.index is None or len(self.documents) == 0:
            logger.warning("向量库为空，无法搜索")
            return []
        
        top_k = top_k or self.top_k
        
        # 编码查询
        query_vector = self.encode_texts([query])
        
        # 搜索
        if self.index_type == 'IVFFlat':
            # 设置搜索参数
            self.index.nprobe = 10  # 搜索的聚类数量
        
        distances, indices = self.index.search(query_vector, top_k)
        
        # 构建结果
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx == -1:  # 无效索引
                continue
            
            # 相似度阈值过滤
            if distance < self.similarity_threshold:
                continue
            
            doc = self.documents[idx].copy()
            doc['score'] = float(distance)
            doc['doc_id'] = int(idx)
            
            # 应用过滤函数
            if filter_func is None or filter_func(doc):
                results.append(doc)
        
        logger.info(f"搜索完成，返回 {len(results)} 个结果")
        return results
    
    def save_index(self) -> None:
        """保存索引到磁盘"""
        if self.index is None:
            logger.warning("索引为空，无法保存")
            return
        
        # 保存Faiss索引
        index_path = self.vector_db_path / 'faiss.index'
        faiss.write_index(self.index, str(index_path))
        
        # 保存文档信息
        docs_path = self.vector_db_path / 'documents.pkl'
        with open(docs_path, 'wb') as f:
            pickle.dump({
                'documents': self.documents,
                'doc_id_map': self.doc_id_map,
                'embedding_dim': self.embedding_dim,
            }, f)
        
        logger.info(f"索引已保存到: {self.vector_db_path}")
    
    def _load_index(self) -> None:
        """从磁盘加载索引"""
        index_path = self.vector_db_path / 'faiss.index'
        docs_path = self.vector_db_path / 'documents.pkl'
        
        if not index_path.exists() or not docs_path.exists():
            logger.info("未找到已有索引，将创建新索引")
            return
        
        try:
            # 加载Faiss索引
            self.index = faiss.read_index(str(index_path))
            
            # 加载文档信息
            with open(docs_path, 'rb') as f:
                data = pickle.load(f)
                self.documents = data['documents']
                self.doc_id_map = data['doc_id_map']
                self.embedding_dim = data['embedding_dim']
            
            logger.info(f"成功加载索引，文档数: {len(self.documents)}")
        
        except Exception as e:
            logger.error(f"加载索引失败: {e}")
            self.index = None
            self.documents = []
            self.doc_id_map = {}
    
    def clear(self) -> None:
        """清空向量库"""
        self.index = None
        self.documents = []
        self.doc_id_map = {}
        logger.info("向量库已清空")
    
    def get_stats(self) -> Dict[str, Any]:
        """获取向量库统计信息"""
        return {
            'total_documents': len(self.documents),
            'embedding_dim': self.embedding_dim,
            'index_type': self.index_type,
            'index_size': self.index.ntotal if self.index else 0,
        }

