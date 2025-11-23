"""文档处理模块"""

import fitz  # PyMuPDF
import pdfplumber
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from PIL import Image
from paddleocr import PaddleOCR
from loguru import logger
import re
import json
import time

# ERNIE模型API调用
try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI库未安装，无法使用ERNIE API。请安装: pip install openai")

# vLLM相关导入（仅在使用本地模型时需要）
try:
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    logger.warning("vLLM未安装，无法使用本地模型加速。请安装: pip install vllm")


class DocumentProcessor:
    """文档处理器，负责PDF解析、OCR和内容提取"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化文档处理器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.chunk_size = config.get('chunk_size', 512)
        self.chunk_overlap = config.get('chunk_overlap', 50)
        
        # 初始化OCR
        ocr_config = config.get('ocr', {})
        self.ocr = PaddleOCR(
            use_gpu=ocr_config.get('use_gpu', True),
            lang=ocr_config.get('lang', 'ch'),
            show_log=False
        )
        
        # 实体类型到中文描述的映射
        self.entity_type_mapping = {
            'title': '标题',
            'research_background': '研究背景',
            'classification_tags': '分类标签',
            'key_contributions': '关键贡献',
            'methodology': '方法',
            'datasets': '数据集',
            'results': '结果',
            'metrics': '指标',
            'formulas': '公式',
            'algorithm': '算法',
            'figure': '图表',
            'table': '表格',
            'limitations': '局限性'
        }
        
        # 初始化ERNIE模型用于命名实体识别
        # 支持三种模式：ernie_api（远程API）、ernie_local（本地vLLM）、rules（规则方法）
        ner_config = config.get('ner', {})
        self.ner_mode = ner_config.get('mode', 'rules')  # 默认使用规则方法
        self.ernie_client = None
        self.vllm_model = None
        
        if self.ner_mode == 'ernie_api':
            # 初始化ERNIE API客户端
            if not OPENAI_AVAILABLE:
                logger.error("OpenAI库不可用，无法使用ERNIE API模式，将使用规则方法")
                self.ner_mode = 'rules'
            else:
                try:
                    api_key = ner_config.get('api_key', '')
                    base_url = ner_config.get('base_url', '')
                    self.model_name = ner_config.get('model_name', 'ernie-4.5-8k-latest')
                    
                    if not api_key or not base_url:
                        logger.warning("未配置ERNIE API密钥或地址，将使用规则方法")
                        self.ner_mode = 'rules'
                    else:
                        self.ernie_client = OpenAI(
                            api_key=api_key,
                            base_url=base_url
                        )
                        logger.info(f"ERNIE API客户端初始化完成，模型: {self.model_name}")
                except Exception as e:
                    logger.warning(f"ERNIE API客户端初始化失败: {e}，将使用规则方法")
                    self.ner_mode = 'rules'
                    
        elif self.ner_mode == 'ernie_local':
            # 初始化本地vLLM模型
            if not VLLM_AVAILABLE:
                logger.error("vLLM不可用，无法使用本地模型模式，将使用规则方法")
                self.ner_mode = 'rules'
            else:
                self.local_model_path = ner_config.get('local_model_path', '')
                self.tensor_parallel_size = ner_config.get('tensor_parallel_size', 1)
                # vLLM模型将在首次调用时延迟加载
                logger.info(f"配置本地vLLM模型模式，模型路径: {self.local_model_path}")
        
        logger.info(f"文档处理器初始化完成，NER模式: {self.ner_mode}")
    
    def process_pdf(self, pdf_path: str) -> Dict[str, Any]:
        """处理PDF文件
        
        Args:
            pdf_path: PDF文件路径
            
        Returns:
            处理结果，包含文本、图片、表格等
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF文件不存在: {pdf_path}")
        
        logger.info(f"开始处理PDF: {pdf_path.name}")
        
        # 提取元数据
        metadata = self._extract_metadata(pdf_path)
        
        # 提取文本内容
        text_content = self._extract_text(pdf_path)
        
        # 提取表格
        tables = self._extract_tables(pdf_path)
        
        # 提取图片
        images = self._extract_images(pdf_path)
        
        # 提取公式
        formulas = self._extract_formulas(text_content)
        
        result = {
            'file_path': str(pdf_path),
            'metadata': metadata,
            'text': text_content,
            'tables': tables,
            'images': images,
            'formulas': formulas,
        }
        
        logger.info(f"PDF处理完成: {pdf_path.name}, "
                   f"文本长度: {len(text_content)}, "
                   f"表格数: {len(tables)}, "
                   f"图片数: {len(images)}")
        
        return result
    
    def _extract_metadata(self, pdf_path: Path) -> Dict[str, Any]:
        """提取PDF元数据"""
        doc = fitz.open(pdf_path)
        metadata = doc.metadata
        
        return {
            'title': metadata.get('title', ''),
            'author': metadata.get('author', ''),
            'subject': metadata.get('subject', ''),
            'keywords': metadata.get('keywords', ''),
            'creator': metadata.get('creator', ''),
            'producer': metadata.get('producer', ''),
            'creation_date': metadata.get('creationDate', ''),
            'modification_date': metadata.get('modDate', ''),
            'page_count': doc.page_count,
        }
    
    def _extract_text(self, pdf_path: Path) -> str:
        """提取PDF文本内容"""
        doc = fitz.open(pdf_path)
        text_content = []
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            
            # 提取文本
            text = page.get_text()
            
            # 如果文本提取失败或内容很少，使用OCR
            if len(text.strip()) < 50:
                pix = page.get_pixmap()
                img_data = pix.tobytes("png")
                
                # 转换为PIL Image
                from io import BytesIO
                img = Image.open(BytesIO(img_data))
                
                # OCR识别
                ocr_result = self.ocr.ocr(np.array(img), cls=True)
                if ocr_result and ocr_result[0]:
                    text = '\n'.join([line[1][0] for line in ocr_result[0]])
            
            text_content.append(f"=== 第 {page_num + 1} 页 ===\n{text}")
        
        return '\n\n'.join(text_content)
    
    def _extract_tables(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """提取PDF中的表格"""
        tables = []
        
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                page_tables = page.extract_tables()
                
                for table_idx, table in enumerate(page_tables):
                    if table:
                        tables.append({
                            'page': page_num + 1,
                            'table_id': f"table_{page_num + 1}_{table_idx + 1}",
                            'data': table,
                            'rows': len(table),
                            'cols': len(table[0]) if table else 0,
                        })
        
        return tables
    
    def _extract_images(self, pdf_path: Path) -> List[Dict[str, Any]]:
        """提取PDF中的图片"""
        doc = fitz.open(pdf_path)
        images = []
        
        for page_num in range(doc.page_count):
            page = doc[page_num]
            image_list = page.get_images()
            
            for img_idx, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                
                images.append({
                    'page': page_num + 1,
                    'image_id': f"image_{page_num + 1}_{img_idx + 1}",
                    'xref': xref,
                    'width': base_image['width'],
                    'height': base_image['height'],
                    'image_data': base_image['image'],
                    'ext': base_image['ext'],
                })
        
        return images
    
    def _extract_formulas(self, text: str) -> List[str]:
        """提取文本中的数学公式（基于正则匹配LaTeX公式）"""
        # 匹配LaTeX公式
        formula_patterns = [
            r'\$\$.*?\$\$',  # 行间公式
            r'\$.*?\$',      # 行内公式
            r'\\begin\{equation\}.*?\\end\{equation\}',  # equation环境
            r'\\begin\{align\}.*?\\end\{align\}',        # align环境
        ]
        
        formulas = []
        for pattern in formula_patterns:
            matches = re.findall(pattern, text, re.DOTALL)
            formulas.extend(matches)
        
        return list(set(formulas))  # 去重
    
    def chunk_text(self, text: str) -> List[Dict[str, Any]]:
        """将文本分块
        
        Args:
            text: 输入文本
            
        Returns:
            分块结果列表
        """
        # 按段落分割
        paragraphs = text.split('\n\n')
        
        chunks = []
        current_chunk = ""
        current_length = 0
        chunk_id = 0
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            para_length = len(para)
            
            # 如果当前块加上新段落超过chunk_size，保存当前块
            if current_length + para_length > self.chunk_size and current_chunk:
                chunks.append({
                    'chunk_id': f"chunk_{chunk_id}",
                    'text': current_chunk.strip(),
                    'length': current_length,
                })
                chunk_id += 1
                
                # 保留overlap部分
                overlap_text = current_chunk[-self.chunk_overlap:] if self.chunk_overlap > 0 else ""
                current_chunk = overlap_text + '\n' + para
                current_length = len(current_chunk)
            else:
                current_chunk += '\n' + para
                current_length += para_length + 1
        
        # 添加最后一个块
        if current_chunk.strip():
            chunks.append({
                'chunk_id': f"chunk_{chunk_id}",
                'text': current_chunk.strip(),
                'length': current_length,
            })
        
        return chunks
    
    def extract_entities(self, text: str, entity_types: List[str]) -> Dict[str, List[str]]:
        """提取命名实体（使用ERNIE-4.5模型或规则方法）
        
        Args:
            text: 输入文本
            entity_types: 实体类型列表
            
        Returns:
            实体字典，每个实体类型对应一个实体列表
        """
        entities = {entity_type: [] for entity_type in entity_types}
        
        # 根据配置的模式选择提取方法
        if self.ner_mode in ['ernie_api', 'ernie_local']:
            try:
                entities = self._extract_with_ernie(text, entity_types)
            except Exception as e:
                logger.warning(f"ERNIE模型抽取失败: {e}，使用规则方法")
                entities = self._extract_with_rules(text, entity_types)
        else:
            # 使用规则方法
            entities = self._extract_with_rules(text, entity_types)
        
        return entities
    
    def _extract_with_ernie(self, text: str, entity_types: List[str]) -> Dict[str, List[str]]:
        """使用ERNIE-4.5模型提取实体
        
        Args:
            text: 输入文本
            entity_types: 实体类型列表
            
        Returns:
            实体字典
        """
        entities = {entity_type: [] for entity_type in entity_types}
        
        # 对长文本进行分段处理
        max_length = 4000  # ERNIE-4.5支持更长的上下文
        text_segments = self._split_text_for_ernie(text, max_length)
        
        # 逐个实体类型和文本段进行提取
        for entity_type in entity_types:
            chinese_name = self.entity_type_mapping.get(entity_type, entity_type)
            
            for segment in text_segments:
                if not segment.strip():
                    continue
                
                try:
                    # 根据模式选择调用方式
                    if self.ner_mode == 'ernie_api':
                        result = self._call_ernie_api(entity_type, chinese_name, segment)
                    elif self.ner_mode == 'ernie_local':
                        result = self._call_ernie_local(entity_type, chinese_name, segment)
                    else:
                        continue
                    
                    # 解析结果
                    extracted_entities = result.get('entities', [])
                    for entity in extracted_entities:
                        if entity and entity not in entities[entity_type]:
                            entities[entity_type].append(entity)
                    
                except Exception as e:
                    logger.warning(f"ERNIE模型处理片段时出错 ({entity_type}): {e}")
                    continue
        
        # 去重和清理
        for entity_type in entities:
            entities[entity_type] = list(set(entities[entity_type]))
            entities[entity_type].sort()
        
        logger.info(f"ERNIE模型抽取完成，共抽取 {sum(len(v) for v in entities.values())} 个实体")
        return entities
    
    def _call_ernie_api(self, entity_type: str, chinese_name: str, text: str) -> Dict[str, Any]:
        """调用ERNIE API进行实体提取
        
        Args:
            entity_type: 实体类型（英文）
            chinese_name: 实体类型（中文）
            text: 输入文本
            
        Returns:
            提取结果字典
        """
        max_retries = 3
        retry_delay = 2
        
        example_json = {
            "entities": ["entity1", "entity2", "entity3"]
        }
        
        prompt = f"""You are a professional academic paper entity extraction assistant. Please extract entities related to "{entity_type}" from the given text.

Requirements:
1. Only extract content directly related to "{entity_type}"
2. Extraction results should be accurate and specific
3. Return in JSON format with an entities array
4. If no relevant entities are found, return an empty array

Example output format:
{json.dumps(example_json, ensure_ascii=False)}

Text content:
{text}

Please extract "{entity_type}" entities:"""
        
        for attempt in range(max_retries):
            try:
                response = self.ernie_client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.1,
                    max_tokens=2048
                )
                
                # 解析响应
                response_text = response.choices[0].message.content.strip()
                
                # 清理markdown格式
                if response_text.startswith('```json'):
                    response_text = response_text[7:]
                if response_text.startswith('```'):
                    response_text = response_text[3:]
                if response_text.endswith('```'):
                    response_text = response_text[:-3]
                response_text = response_text.strip()
                
                # 解析JSON
                result = json.loads(response_text) if response_text else {"entities": []}
                return result
                
            except json.JSONDecodeError as e:
                logger.warning(f"JSON解析错误 (尝试 {attempt + 1}/{max_retries}): {response_text[:100]}")
                if attempt == max_retries - 1:
                    return {"entities": []}
                    
            except Exception as e:
                logger.warning(f"API调用错误 (尝试 {attempt + 1}/{max_retries}): {e}")
                if attempt == max_retries - 1:
                    return {"entities": []}
            
            # 等待后重试
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        
        return {"entities": []}
    
    def _call_ernie_local(self, entity_type: str, chinese_name: str, text: str) -> Dict[str, Any]:
        """调用本地vLLM模型进行实体提取
        
        Args:
            entity_type: 实体类型（英文）
            chinese_name: 实体类型（中文）
            text: 输入文本
            
        Returns:
            提取结果字典
        """
        try:
            # 初始化vLLM模型（延迟加载）
            if self.vllm_model is None:
                if not self.local_model_path:
                    logger.error("未配置本地模型路径")
                    return {"entities": []}
                
                logger.info(f"加载本地vLLM模型: {self.local_model_path}")
                self.vllm_model = LLM(
                    model=self.local_model_path,
                    tensor_parallel_size=self.tensor_parallel_size,
                    gpu_memory_utilization=0.9,
                    max_model_len=32768,
                    trust_remote_code=True
                )
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.local_model_path,
                    trust_remote_code=True
                )
                logger.info("本地vLLM模型加载完成")
            
            # 准备提示词
            example_json = {
                "entities": ["entity1", "entity2", "entity3"]
            }
            
            prompt = f"""You are a professional academic paper entity extraction assistant. Please extract entities related to "{entity_type}" from the given text.

Requirements:
1. Only extract content directly related to "{entity_type}"
2. Extraction results should be accurate and specific
3. Return in JSON format with an entities array
4. If no relevant entities are found, return an empty array

Example output format:
{json.dumps(example_json, ensure_ascii=False)}

Text content:
{text}

Please extract "{entity_type}" entities:"""
            
            # 应用聊天模板
            formatted_prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True
            )
            
            # 设置采样参数
            sampling_params = SamplingParams(
                temperature=0.1,
                top_p=0.9,
                max_tokens=2048,
                stop=["</s>", "<|endoftext|>", "<|im_end|>"]
            )
            
            # 生成响应
            outputs = self.vllm_model.generate([formatted_prompt], sampling_params)
            response_text = outputs[0].outputs[0].text.strip()
            
            # 解析JSON响应
            try:
                # 清理markdown格式
                if '```json' in response_text:
                    start_index = response_text.find("```json")
                    end_index = response_text.rfind("```")
                    response_text = response_text[start_index + 7:end_index]
                elif '```' in response_text:
                    start_index = response_text.find("```")
                    end_index = response_text.rfind("```")
                    response_text = response_text[start_index + 3:end_index]
                
                response_text = response_text.strip()
                
                # 解析JSON
                result = json.loads(response_text) if response_text else {"entities": []}
                return result
                
            except json.JSONDecodeError as e:
                logger.warning(f"vLLM JSON解析错误: {response_text[:100]}")
                return {"entities": []}
                
        except Exception as e:
            logger.error(f"vLLM调用错误: {e}")
            return {"entities": []}
    
    def _split_text_for_ernie(self, text: str, max_length: int) -> List[str]:
        """将文本分段以适应ERNIE模型的长度限制
        
        Args:
            text: 输入文本
            max_length: 最大长度
            
        Returns:
            文本片段列表
        """
        segments = []
        
        # 按段落分割
        paragraphs = text.split('\n\n')
        current_segment = ""
        
        for para in paragraphs:
            # 如果单个段落就超过最大长度，需要进一步分割
            if len(para) > max_length:
                # 按句子分割
                sentences = re.split(r'[。！？；\n]', para)
                for sentence in sentences:
                    if len(current_segment) + len(sentence) > max_length:
                        if current_segment:
                            segments.append(current_segment)
                        current_segment = sentence
                    else:
                        current_segment += sentence
            else:
                # 段落正常大小
                if len(current_segment) + len(para) > max_length:
                    if current_segment:
                        segments.append(current_segment)
                    current_segment = para
                else:
                    current_segment += '\n\n' + para if current_segment else para
        
        # 添加最后一个片段
        if current_segment:
            segments.append(current_segment)
        
        return segments
    
    def _extract_with_rules(self, text: str, entity_types: List[str]) -> Dict[str, List[str]]:
        """使用规则方法提取实体（作为备选方案）
        
        Args:
            text: 输入文本
            entity_types: 实体类型列表
            
        Returns:
            实体字典
        """
        entities = {entity_type: [] for entity_type in entity_types}
        
        # 标题提取
        if 'title' in entity_types:
            title_patterns = [
                r'(?:标题|题目|Title)[：:]\s*(.+?)(?:\n|$)',
                r'^#\s+(.+?)$',  # Markdown标题
                r'(?:论文|文章)名称[：:]\s*(.+?)(?:\n|$)'
            ]
            for pattern in title_patterns:
                matches = re.findall(pattern, text, re.MULTILINE)
                entities['title'].extend([m.strip() for m in matches])
        
        # 方法提取
        if 'methodology' in entity_types:
            method_patterns = [
                r'(?:方法|算法|模型)[：:]\s*(.+?)(?:\n|$)',
                r'(?:采用|使用|提出)(?:了)?(.{2,20}?方法)',
                r'(?:based on|using)\s+([A-Z][a-zA-Z\s]{2,30})',
            ]
            for pattern in method_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                entities['methodology'].extend([m.strip() for m in matches])
        
        # 数据集提取
        if 'datasets' in entity_types:
            dataset_patterns = [
                r'(?:数据集|dataset)[：:]\s*(.+?)(?:\n|$)',
                r'(?:在|on)\s+([A-Z][a-zA-Z0-9\-]{2,20})\s+(?:数据集|dataset)',
                r'(ImageNet|COCO|MNIST|CIFAR|WikiText|SQuAD|GLUE)',
            ]
            for pattern in dataset_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                entities['datasets'].extend([m.strip() for m in matches])
        
        # 指标提取
        if 'metrics' in entity_types:
            metric_patterns = [
                r'(准确率|精确率|召回率|F1[- ]?score|Accuracy|Precision|Recall)',
                r'([A-Z]{2,10})[：:]?\s*[\d.]+%',
                r'(BLEU|ROUGE|Perplexity|mAP|IoU)',
            ]
            for pattern in metric_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                entities['metrics'].extend([m.strip() for m in matches])
        
        # 算法提取
        if 'algorithm' in entity_types:
            algorithm_patterns = [
                r'(?:算法|algorithm)[：:]\s*(.+?)(?:\n|$)',
                r'([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+){0,3})\s+algorithm',
                r'(Transformer|BERT|GPT|ResNet|LSTM|CNN|RNN|GAN)',
            ]
            for pattern in algorithm_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE)
                entities['algorithm'].extend([m.strip() for m in matches])
        
        # 研究背景提取
        if 'research_background' in entity_types:
            bg_patterns = [
                r'(?:研究背景|背景|Background)[：:]((?:.+?(?:\n|$)){1,3})',
                r'(?:Introduction|Abstract)[：:]?((?:.+?(?:\n|$)){1,3})',
            ]
            for pattern in bg_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
                entities['research_background'].extend([m.strip()[:200] for m in matches])
        
        # 关键贡献提取
        if 'key_contributions' in entity_types:
            contrib_patterns = [
                r'(?:主要贡献|贡献|Contribution)[：:]((?:.+?(?:\n|$)){1,3})',
                r'(?:本文|本研究)(?:提出|实现|证明)了?(.+?)(?:\n|$)',
            ]
            for pattern in contrib_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
                entities['key_contributions'].extend([m.strip()[:200] for m in matches])
        
        # 结果提取
        if 'results' in entity_types:
            result_patterns = [
                r'(?:实验结果|结果|Results?)[：:]((?:.+?(?:\n|$)){1,3})',
                r'(?:达到|实现)了?(.{5,50}?)的?(?:性能|效果|结果)',
            ]
            for pattern in result_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
                entities['results'].extend([m.strip()[:200] for m in matches])
        
        # 局限性提取
        if 'limitations' in entity_types:
            limit_patterns = [
                r'(?:局限性?|不足|Limitation)[：:]((?:.+?(?:\n|$)){1,3})',
                r'(?:仍然存在|存在)(.{5,50}?)(?:问题|不足|局限)',
            ]
            for pattern in limit_patterns:
                matches = re.findall(pattern, text, re.IGNORECASE | re.DOTALL)
                entities['limitations'].extend([m.strip()[:200] for m in matches])
        
        # 去重和清理
        for entity_type in entities:
            entities[entity_type] = list(set(entities[entity_type]))
            entities[entity_type] = [e for e in entities[entity_type] if e]  # 移除空字符串
            entities[entity_type].sort()
        
        logger.info(f"规则方法抽取完成，共抽取 {sum(len(v) for v in entities.values())} 个实体")
        return entities

