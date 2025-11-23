"""检查 Gradio Queue 是否正确启用"""

import sys
import importlib.util

print("="*60)
print("Gradio Queue 配置检查")
print("="*60)

# 1. 检查 Gradio 版本
print("\n1. 检查 Gradio 版本...")
try:
    import gradio as gr
    print(f"   ✅ Gradio 版本: {gr.__version__}")
    
    version_parts = gr.__version__.split('.')
    major = int(version_parts[0])
    
    if major < 4:
        print(f"   ⚠️  警告: Gradio 版本较旧，建议升级到 4.x")
    else:
        print(f"   ✅ Gradio 版本正常")
except ImportError:
    print("   ❌ Gradio 未安装")
    sys.exit(1)

# 2. 检查 app.py 中是否有 queue 调用
print("\n2. 检查 app.py 中的 queue 配置...")
try:
    with open("app.py", "r", encoding="utf-8") as f:
        content = f.read()
        
    if "app.queue(" in content:
        print("   ✅ 找到 app.queue() 调用")
        
        # 查找具体位置
        lines = content.split('\n')
        for i, line in enumerate(lines, 1):
            if 'app.queue(' in line:
                print(f"      第 {i} 行: {line.strip()}")
    else:
        print("   ❌ 未找到 app.queue() 调用")
        print("   ⚠️  这是问题所在！需要在 app.launch() 之前调用 app.queue()")
        
    if "app.launch(" in content:
        print("   ✅ 找到 app.launch() 调用")
    else:
        print("   ❌ 未找到 app.launch() 调用")
        
except FileNotFoundError:
    print("   ❌ 找不到 app.py 文件")
    sys.exit(1)

# 3. 检查是否有进程在运行
print("\n3. 检查是否有正在运行的 app.py 进程...")
import psutil
import os

current_pid = os.getpid()
app_processes = []

for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time']):
    try:
        if proc.info['cmdline'] and any('app.py' in str(arg) for arg in proc.info['cmdline']):
            if proc.info['pid'] != current_pid:
                app_processes.append(proc.info)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass

if app_processes:
    print(f"   ⚠️  发现 {len(app_processes)} 个运行中的 app.py 进程:")
    for proc in app_processes:
        from datetime import datetime
        start_time = datetime.fromtimestamp(proc['create_time']).strftime('%Y-%m-%d %H:%M:%S')
        print(f"      PID {proc['pid']}: 启动于 {start_time}")
    print("   ⚠️  如果你修改了代码，需要重启这些进程！")
else:
    print("   ✅ 没有运行中的 app.py 进程")

# 4. 创建简单的测试
print("\n4. 创建流式输出测试...")
test_code = '''
import gradio as gr
import time

def test_stream():
    """测试流式输出"""
    for i in range(5):
        yield f"步骤 {i+1}/5 (时间: {time.time():.2f})"
        time.sleep(0.5)

with gr.Blocks() as demo:
    gr.Markdown("# 测试 Gradio 流式输出")
    btn = gr.Button("测试")
    out = gr.Textbox(label="输出")
    btn.click(test_stream, outputs=out)

demo.queue()
demo.launch(server_port=7862, debug=True)
'''

with open("_test_gradio_queue.py", "w", encoding="utf-8") as f:
    f.write(test_code)

print("   ✅ 已创建测试文件: _test_gradio_queue.py")

# 总结
print("\n" + "="*60)
print("总结与建议")
print("="*60)

print("\n📋 问题诊断:")
print("   - 事件从 deep_research_system.py 成功发送 ✅")
print("   - 事件被 app.py 成功接收 ✅")
print("   - Python 执行了 yield ✅")
print("   - 但浏览器界面没有更新 ❌")

print("\n🔧 最可能的原因:")
print("   1. 应用是用旧代码启动的（没有 app.queue()）")
print("   2. 浏览器缓存问题")
print("   3. Gradio 版本或配置问题")

print("\n✅ 解决步骤:")
print("   步骤 1: 完全停止所有 app.py 进程")
if app_processes:
    print("          在 Windows 中:")
    for proc in app_processes:
        print(f"          taskkill /F /PID {proc['pid']}")
    print("          或在 Linux/Mac 中:")
    for proc in app_processes:
        print(f"          kill {proc['pid']}")

print("\n   步骤 2: 重新启动应用")
print("          python app.py")

print("\n   步骤 3: 强制刷新浏览器")
print("          Ctrl+Shift+R (Windows/Linux)")
print("          Cmd+Shift+R (Mac)")
print("          或使用隐身模式")

print("\n   步骤 4: 如果还是不行，运行测试")
print("          python _test_gradio_queue.py")
print("          访问 http://localhost:7862")
print("          点击'测试'按钮，看是否每0.5秒更新一次")

print("\n" + "="*60)
print("完成")
print("="*60)

