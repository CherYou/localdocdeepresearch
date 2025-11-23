"""测试事件流传递"""

from deep_research_system import DeepResearchSystem
from loguru import logger
import time

print("="*60)
print("测试事件流传递")
print("="*60)

# 初始化系统
print("\n1. 初始化系统...")
system = DeepResearchSystem()
print("✅ 系统初始化完成")

# 测试问题
question = "什么是Transformer？"
print(f"\n2. 开始测试流式研究")
print(f"   问题: {question}")
print("="*60)

# 记录收到的事件
events_received = []
start_time = time.time()

try:
    print("\n3. 开始迭代事件流...")
    for i, event in enumerate(system.research_stream(question), 1):
        elapsed = time.time() - start_time
        
        if isinstance(event, dict):
            event_type = event.get('type', 'unknown')
            events_received.append(event_type)
            print(f"   [{i}] {elapsed:.2f}s - ✅ 收到事件: {event_type}")
            
            # 显示详细信息
            if event_type == 'system_start':
                print(f"        → {event.get('message')}")
            elif event_type == 'dag_created':
                print(f"        → 子问题数: {event.get('total_steps')}")
            elif event_type == 'step_start':
                print(f"        → 步骤 {event.get('step_num')}/{event.get('total_steps')}")
            elif event_type == 'answer_generated':
                answer = event.get('answer', '')
                print(f"        → 答案长度: {len(answer)} 字符")
            
            # 只测试前几个事件，不要运行完整流程
            if i >= 5:
                print(f"\n⚠️  已收到 {i} 个事件，停止测试（避免运行过久）")
                break
        else:
            print(f"   [{i}] {elapsed:.2f}s - ❌ 非字典事件: {type(event)}")
            
except KeyboardInterrupt:
    print("\n\n⚠️  用户中断")
except Exception as e:
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("测试完成")
print("="*60)
print(f"\n收到的事件类型: {events_received}")
print(f"总事件数: {len(events_received)}")
print(f"总耗时: {time.time() - start_time:.2f}s")

if events_received:
    print("\n✅ 事件流工作正常！")
    print("\n如果 Gradio 界面没有显示，问题可能在于:")
    print("  1. Gradio queue 配置")
    print("  2. 浏览器需要强制刷新 (Ctrl+Shift+R)")
    print("  3. 应用需要重启")
else:
    print("\n❌ 没有收到任何事件，问题在 research_stream 函数")

