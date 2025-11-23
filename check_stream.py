"""检查流式研究功能是否可用"""

import sys
from pathlib import Path

print("="*60)
print("检查流式研究功能")
print("="*60)

try:
    # 导入系统
    from deep_research_system import DeepResearchSystem
    print("✅ 成功导入 DeepResearchSystem")
    
    # 创建实例
    system = DeepResearchSystem()
    print("✅ 成功创建系统实例")
    
    # 检查是否有 research_stream 方法
    if hasattr(system, 'research_stream'):
        print("✅ research_stream 方法存在")
        
        # 检查是否可调用
        if callable(system.research_stream):
            print("✅ research_stream 方法可调用")
        else:
            print("❌ research_stream 不可调用")
    else:
        print("❌ research_stream 方法不存在")
        print("\n可用方法:")
        methods = [m for m in dir(system) if not m.startswith('_') and callable(getattr(system, m))]
        for method in methods:
            print(f"  - {method}")
    
    # 检查是否有 research 方法
    if hasattr(system, 'research'):
        print("✅ research 方法存在")
    
    print("\n" + "="*60)
    print("检查完成")
    print("="*60)
    
except Exception as e:
    print(f"\n❌ 检查失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

