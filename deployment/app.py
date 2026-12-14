"""Gradio comparison UI for base and fine-tuned Ollama models."""

import gradio as gr
import ollama


SYSTEM_PROMPT = (
    "Kamu adalah asisten normalisasi bahasa Indonesia. Ubah kalimat bahasa gaul, "
    "singkatan, atau bahasa tidak baku menjadi kalimat bahasa Indonesia yang baku "
    "dan sesuai EYD tanpa mengubah makna aslinya. Berikan hanya hasil kalimat bakunya."
)


def normalize(text, model):
    if not text or not text.strip():
        return "Masukkan kalimat yang ingin dinormalisasi."
    response = ollama.chat(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": text.strip()}],
        options={"temperature": 0.1, "top_p": 0.9, "num_predict": 128},
    )
    return response["message"]["content"].strip()


def compare(text):
    if not text or not text.strip():
        return "", ""
    return normalize(text, "qwen2.5:1.5b"), normalize(text, "qwen2.5-gaul-ft")


with gr.Blocks(title="Normalisasi Bahasa Gaul") as demo:
    gr.Markdown("# Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku")
    source = gr.Textbox(label="Kalimat bahasa gaul", placeholder="Contoh: gw gbs ikut kls bsk")
    run = gr.Button("Normalisasi", variant="primary")
    with gr.Row():
        before = gr.Textbox(label="Qwen 2.5 1.5B (sebelum fine-tuning)")
        after = gr.Textbox(label="Qwen Gaul (sesudah fine-tuning)")
    gr.Examples(
        examples=[["gw gbs ikut kls bsk"], ["udah makan blm?"], ["gpp, nanti aja"]],
        inputs=source,
    )
    run.click(compare, inputs=source, outputs=[before, after])


if __name__ == "__main__":
    demo.launch()
