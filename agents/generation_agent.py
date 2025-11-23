"""生成智能体 - Generation Agent"""

from typing import Dict, Any, List
from loguru import logger
import networkx as nx

from models.ernie_model import ERNIEModel


class GenerationAgent:
    """生成智能体，负责生成研究报告"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化Generation Agent
        
        Args:
            config: 配置字典
        """
        self.config = config
        
        # 初始化ERNIE模型
        model_config = config.get('models', {}).get('generation_agent', {})
        self.model = ERNIEModel(
            model_name=model_config.get('model_name', 'ERNIE-4.5-VL-28B-A3B'),
            max_tokens=model_config.get('max_tokens', 32768),
            temperature=model_config.get('temperature', 0.7),
        )
        
        # 报告格式
        deep_research_config = config.get('deep_research', {})
        self.report_format = deep_research_config.get('report_format', 'markdown')
        
        logger.info("Generation Agent初始化完成")
    
    def answer_question(
        self,
        question: str,
        context: str,
        previous_answers: List[str] = None
    ) -> str:
        """回答单个问题
        
        Args:
            question: 问题
            context: 上下文信息
            previous_answers: 前置答案
            
        Returns:
            答案
        """
        logger.info(f"生成答案: {question}")
        
        # 构建系统提示
        system_prompt = """你是一个专业的科研文献分析助手。你的任务是基于提供的上下文信息，准确、全面地回答问题。

要求：
1. 答案应该基于上下文信息，不要编造内容
2. 如果上下文信息不足，明确说明
3. 引用具体的来源和证据
4. 使用清晰、专业的语言
5. 适当使用结构化格式（如列表、段落）
"""
        
        # 构建用户提示
        user_prompt = f"""请回答以下问题：

问题：{question}

上下文信息：
{context}

请给出详细的答案："""
        
        # 如果有前置答案，加入提示
        if previous_answers:
            user_prompt = f"""基于之前的分析：

{chr(10).join([f'- {ans[:200]}...' for ans in previous_answers[-2:]])}

现在请回答以下问题：

问题：{question}

上下文信息：
{context}

请给出详细的答案："""
        
        # 生成答案
        answer = self.model.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7,
        )
        
        logger.info(f"答案生成完成，长度: {len(answer)}")
        
        return answer
    
    def generate_report(
        self,
        original_question: str,
        dag: nx.DiGraph,
        all_answers: Dict[str, str]
    ) -> str:
        """生成最终研究报告
        
        Args:
            original_question: 原始问题
            dag: 问题分解DAG
            all_answers: 所有子问题的答案
            
        Returns:
            完整报告
        """
        logger.info("开始生成研究报告")
        
        # 收集所有子问题和答案
        qa_pairs = []
        execution_order = list(nx.topological_sort(dag))
        
        for node_id in execution_order:
            if node_id == "root":
                continue
            
            node_data = dag.nodes[node_id]
            question = node_data.get('question', '')
            answer = all_answers.get(node_id, '未回答')
            
            qa_pairs.append({
                'question': question,
                'answer': answer,
            })
        
        # 构建报告内容
        report_content = self._build_report_content(
            original_question=original_question,
            qa_pairs=qa_pairs
        )
        
        # 格式化报告
        formatted_report = self._format_report(
            original_question=original_question,
            content=report_content
        )
        
        logger.info(f"研究报告生成完成，长度: {len(formatted_report)}")
        
        return formatted_report
    
    def _build_report_content(
        self,
        original_question: str,
        qa_pairs: List[Dict[str, str]]
    ) -> str:
        """构建报告内容
        
        Args:
            original_question: 原始问题
            qa_pairs: 问答对列表
            
        Returns:
            报告内容
        """
        # 收集所有答案
        all_answers_text = "\n\n".join([
            f"问题：{qa['question']}\n答案：{qa['answer']}"
            for qa in qa_pairs
        ])
        
        # 使用模型进行整合和润色
        system_prompt = """你是一个专业的科研报告撰写助手。你的任务是将一系列问答整合成一份连贯、完整、结构化的研究报告。

要求：
1. 报告应该逻辑清晰、结构完整
2. 整合所有问答的内容，避免重复
3. 使用专业的学术语言
4. 适当添加过渡和总结
5. 保持客观和准确性
"""
        
        user_prompt = f"""请将以下问答内容整合成一份完整的研究报告：

研究主题：{original_question}

问答内容：
{all_answers_text}

请生成一份结构化的研究报告："""
        
        report_content = self.model.generate(
            prompt=user_prompt,
            system_prompt=system_prompt,
            temperature=0.7,
            max_tokens=8192,
        )
        
        return report_content
    
    def _format_report(
        self,
        original_question: str,
        content: str
    ) -> str:
        """格式化报告
        
        Args:
            original_question: 原始问题
            content: 报告内容
            
        Returns:
            格式化后的报告
        """
        if self.report_format == 'markdown':
            return self._format_markdown(original_question, content)
        elif self.report_format == 'html':
            return self._format_html(original_question, content)
        else:
            return content
    
    def _format_markdown(self, title: str, content: str) -> str:
        """格式化为Markdown
        
        Args:
            title: 标题
            content: 内容
            
        Returns:
            Markdown格式报告
        """
        import datetime
        
        report = f"""# 研究报告：{title}

---

**生成时间**: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

**系统**: Deep Research System (基于多模态多智能体)

---

## 摘要

{content[:500]}...

---

## 详细内容

{content}

---

## 生成说明

本报告由Deep Research System自动生成，基于多个智能体协同工作：
- **Planning Agent**: 负责问题分解和规划
- **Search Agent**: 负责信息检索和多模态内容提取
- **Generation Agent**: 负责答案生成和报告整合

报告内容基于知识库中的文献资料，经过向量检索和知识图谱查询获取相关信息。

---

*报告结束*
"""
        
        return report
    
    def _format_html(self, title: str, content: str) -> str:
        """格式化为HTML
        
        Args:
            title: 标题
            content: 内容
            
        Returns:
            HTML格式报告
        """
        # 简单的HTML模板
        html = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>{title}</title>
    <style>
        body {{
            font-family: Arial, sans-serif;
            max-width: 900px;
            margin: 0 auto;
            padding: 20px;
            line-height: 1.6;
        }}
        h1 {{
            color: #333;
            border-bottom: 2px solid #333;
            padding-bottom: 10px;
        }}
        .content {{
            white-space: pre-wrap;
        }}
    </style>
</head>
<body>
    <h1>研究报告：{title}</h1>
    <div class="content">
{content}
    </div>
</body>
</html>
"""
        
        return html
    
    def summarize(self, text: str, max_length: int = 200) -> str:
        """文本摘要
        
        Args:
            text: 输入文本
            max_length: 最大长度
            
        Returns:
            摘要
        """
        prompt = f"""请对以下文本生成一个简洁的摘要（不超过{max_length}字）：

{text}

摘要："""
        
        summary = self.model.generate(prompt, temperature=0.5)
        
        return summary.strip()

