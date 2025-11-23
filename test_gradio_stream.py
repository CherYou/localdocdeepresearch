"""测试 Gradio 流式输出配置"""

import gradio as gr
import time

def test_generator():
    """测试生成器函数"""
    for i in range(5):
        time.sleep(1)
        yield f"步骤 {i+1}/5 完成"

print("=" * 60)
print("Gradio 流式输出配置测试")
print("=" * 60)

# 创建测试界面
with gr.Blocks() as demo:
    gr.Markdown("# 测试流式输出")
    
    btn = gr.Button("测试")
    output = gr.Textbox(label="输出")
    
    # ⭐ 关键：必须设置 queue=True
    btn.click(
        fn=test_generator,
        inputs=[],
        outputs=[output],
        queue=True
    )

print("\n检查配置:")
print("✅ 1. 使用了生成器函数（yield）")
print("✅ 2. 事件绑定设置了 queue=True")
print("✅ 3. 即将调用 demo.queue()")

# ⭐ 关键：必须调用 queue()
demo.queue()
print("✅ 4. 已调用 demo.queue()")

print("\n" + "=" * 60)
print("启动测试界面...")
print("=" * 60)
print("\n请在浏览器中打开界面，点击'测试'按钮")
print("如果看到输出每秒更新一次，说明流式输出配置正确！")
print("\n")

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861)

