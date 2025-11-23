"""测试流式研究功能"""

from deep_research_system import DeepResearchSystem

# 初始化系统
system = DeepResearchSystem()

# 测试流式研究
question = "什么是Transformer？"

print(f"开始测试流式研究: {question}")
print("="*60)

try:
    for event in system.research_stream(question):
        print(f"\n收到事件: {event.get('type', 'unknown')}")
        
        if event.get('type') == 'dag_created':
            print(f"  - 总步骤数: {event.get('total_steps')}")
            print(f"  - DAG可视化:\n{event.get('dag_visualization')[:200]}...")
        
        elif event.get('type') == 'step_start':
            print(f"  - 步骤 {event.get('step_num')}/{event.get('total_steps')}")
            print(f"  - 问题: {event.get('question')}")
        
        elif event.get('type') == 'search_complete':
            print(f"  - 检索到 {event.get('num_docs')} 个文档")
        
        elif event.get('type') == 'answer_generated':
            answer = event.get('answer', '')
            print(f"  - 答案长度: {len(answer)} 字符")
            print(f"  - 答案预览: {answer[:100]}...")
        
        elif event.get('type') == 'report_generated':
            report = event.get('report', '')
            print(f"  - 报告长度: {len(report)} 字符")
            print(f"  - 报告预览: {report[:200]}...")
        
        elif event.get('type') == 'error':
            print(f"  - 错误: {event.get('error')}")
            break

except Exception as e:
    print(f"\n❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("测试完成")

