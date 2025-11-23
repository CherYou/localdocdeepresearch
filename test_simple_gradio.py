"""最简单的 Gradio 流式输出测试"""

import gradio as gr
import time

def simple_stream():
    """简单的流式生成器"""
    print("开始生成...")
    
    for i in range(5):
        text = f"步骤 {i+1}/5"
        print(f"yield: {text}")
        yield text
        time.sleep(1)
    
    print("完成！")

print("="*60)
print("Gradio 流式输出测试")
print("="*60)

with gr.Blocks() as demo:
    gr.Markdown("# 测试 Gradio 流式输出")
    gr.Markdown("点击按钮后，应该每秒更新一次文本（共5次）")
    
    btn = gr.Button("🔍 开始测试")
    output = gr.Textbox(label="输出", lines=5)
    
    btn.click(
        fn=simple_stream,
        inputs=[],
        outputs=[output],
    )

print("\n配置:")
print("✅ 使用生成器函数（yield）")
print("✅ 即将调用 demo.queue()")

demo.queue(default_concurrency_limit=10)
print("✅ 已调用 demo.queue()")

print("\n" + "="*60)
print("启动测试服务器...")
print("="*60)
print("\n请访问: http://localhost:7861")
print("点击'开始测试'按钮，观察输出是否每秒更新")
print("\n如果能看到实时更新 → Gradio 配置正确")
print("如果看不到 → Gradio 版本或环境问题\n")

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        debug=True
    )

