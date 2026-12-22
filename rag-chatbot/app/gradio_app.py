import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gradio as gr
from src.rag_pipeline import RAGPipeline

rag = RAGPipeline()

def chat_fn(message: str):
    answer, contexts = rag.ask(message, top_k=3)
    sources_preview = "\n\n---\n\n".join(c["text"] for c in contexts)
    return answer, sources_preview

def build_demo():
    with gr.Blocks(title="Гід по настільних іграх (RAG)") as demo:
        gr.Markdown("# Гід по настільних іграх (Варіант 29 — RAG)")
        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(height=360)
                msg = gr.Textbox(placeholder="Наприклад: що пограти втрьох на 40 хвилин для новачків?")
                send = gr.Button("Запитати", variant="primary")
            with gr.Column(scale=1):
                gr.Markdown("### Знайдені фрагменти (Context)")
                ctx_box = gr.Markdown()

        def respond(user_msg, chat_history):
            user_msg = (user_msg or "").strip()
            if not user_msg:
                return chat_history, ""
            history = list(chat_history or [])
            answer, ctx = chat_fn(user_msg)
            history.append({"role": "user", "content": user_msg})
            history.append({"role": "assistant", "content": answer})
            return history, ctx

        send.click(respond, [msg, chatbot], [chatbot, ctx_box]).then(lambda: "", None, msg)
        msg.submit(respond, [msg, chatbot], [chatbot, ctx_box]).then(lambda: "", None, msg)

    return demo

if __name__ == "__main__":
    demo = build_demo()
    demo.launch(share=True)
