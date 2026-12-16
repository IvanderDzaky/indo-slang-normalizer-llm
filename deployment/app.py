"""Gradio side-by-side comparison UI for base and fine-tuned Ollama models."""

import argparse
import time
from pathlib import Path

import gradio as gr
import ollama
import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "model_config.yaml"

DEFAULT_SYSTEM_PROMPT = (
    "Kamu adalah asisten normalisasi bahasa Indonesia. Ubah kalimat bahasa gaul, "
    "singkatan, atau bahasa tidak baku menjadi kalimat bahasa Indonesia yang baku "
    "dan sesuai EYD tanpa mengubah makna aslinya. Berikan hanya hasil kalimat bakunya."
)
BASE_MODEL = "qwen2.5:1.5b"


def load_runtime_config():
    """Load prompt, model name, and generation options from configs/model_config.yaml."""
    if CONFIG_PATH.is_file():
        cfg = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        return {
            "system_prompt": cfg["prompt"]["system"],
            "ft_model": cfg.get("ollama_model_name", "qwen2.5-gaul-ft"),
            "options": {
                "temperature": cfg["generation"].get("temperature", 0.1),
                "top_p": cfg["generation"].get("top_p", 0.9),
                "num_predict": cfg["generation"].get("max_new_tokens", 128),
            },
        }
    return {
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "ft_model": "qwen2.5-gaul-ft",
        "options": {"temperature": 0.1, "top_p": 0.9, "num_predict": 128},
    }


RUNTIME_CFG = load_runtime_config()
SYSTEM_PROMPT = RUNTIME_CFG["system_prompt"]
FT_MODEL = RUNTIME_CFG["ft_model"]
GEN_OPTIONS = RUNTIME_CFG["options"]

EXAMPLES = [
    ["gw gbs ikut kls bsk"],
    ["gpp, nnti aja kita bahas dgn tim"],
    ["klo lu udh mkn siang, tlg kabarin gw skrg ya"],
    ["dia yapping mulu dari tadi"],
    ["info loker remote yg legit dong buat fresh graduate"],
    ["dia nge-ghosting gw padahal kemaren udah janji mau meet up"],
]

CUSTOM_CSS = """
.app-header {
    border-bottom: 1px solid var(--border-color-primary);
    padding-bottom: 10px;
    margin-bottom: 12px;
}
.status-note {
    font-size: 0.9rem;
    color: var(--body-text-color-subdued);
}
"""


def normalize(text, model):
    """Run one normalization request against Ollama and return (output_text, latency_sec)."""
    if not text or not text.strip():
        return "Masukkan kalimat yang ingin dinormalisasi.", 0.0
    t0 = time.perf_counter()
    try:
        response = ollama.chat(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text.strip()},
            ],
            options=GEN_OPTIONS,
        )
        elapsed = time.perf_counter() - t0
        return response["message"]["content"].strip(), elapsed
    except ollama.ResponseError as err:
        return (
            f"Error Ollama ({model}): {err.error}. "
            f"Pastikan model sudah tersedia (`ollama list`).",
            time.perf_counter() - t0,
        )
    except Exception as err:
        return (
            f"Gagal terhubung ke layanan Ollama lokal ({err}). "
            "Pastikan aplikasi/daemon Ollama berjalan pada port 11434.",
            time.perf_counter() - t0,
        )


def compare(text):
    """Compare base model and fine-tuned model side-by-side."""
    if not text or not text.strip():
        return "", "", "Masukkan kalimat bahasa gaul terlebih dahulu."
    before_text, before_sec = normalize(text, BASE_MODEL)
    after_text, after_sec = normalize(text, FT_MODEL)
    meta = (
        f"Latensi — `{BASE_MODEL}`: **{before_sec:.2f} dtk** | "
        f"`{FT_MODEL}`: **{after_sec:.2f} dtk** | "
        f"Parameter: `temp={GEN_OPTIONS['temperature']}`, `top_p={GEN_OPTIONS['top_p']}`"
    )
    return before_text, after_text, meta


def clear_all():
    return "", "", "", ""


with gr.Blocks(title="Normalisasi Bahasa Gaul ke Baku (EYD)") as demo:
    gr.Markdown(
        "# Normalisasi Bahasa Gaul ke Bahasa Indonesia Baku\n"
        "Perbandingan langsung *side-by-side* antara model dasar **`qwen2.5:1.5b`** "
        "dan model hasil QLoRA fine-tuning **`qwen2.5-gaul-ft`** (GGUF `Q4_K_M` + `imatrix`) via Ollama lokal.",
        elem_classes=["app-header"],
    )
    source = gr.Textbox(
        label="Kalimat Bahasa Gaul / Tidak Baku",
        placeholder="Contoh: klo lu udh mkn siang, tlg kabarin gw skrg ya",
        lines=2,
    )
    with gr.Row():
        run = gr.Button("Normalisasi", variant="primary")
        clear = gr.Button("Bersihkan", variant="secondary")
    with gr.Row():
        before = gr.Textbox(
            label="Qwen 2.5 1.5B (Sebelum Fine-Tuning — qwen2.5:1.5b)",
            lines=4,
            interactive=False,
        )
        after = gr.Textbox(
            label="Qwen Gaul FT (Sesudah Fine-Tuning — qwen2.5-gaul-ft)",
            lines=4,
            interactive=False,
        )
    status = gr.Markdown("", elem_classes=["status-note"])
    gr.Examples(
        label="Contoh Uji (Singkatan Klasik, Slang Gen-Z 2024–2026 & Code-Switching)",
        examples=EXAMPLES,
        inputs=source,
    )

    run.click(compare, inputs=source, outputs=[before, after, status])
    source.submit(compare, inputs=source, outputs=[before, after, status])
    clear.click(clear_all, inputs=[], outputs=[source, before, after, status])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server-name", default="127.0.0.1")
    parser.add_argument("--server-port", type=int, default=7860)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo.launch(
        server_name=args.server_name,
        server_port=args.server_port,
        theme=gr.themes.Soft(primary_hue="blue", neutral_hue="slate"),
        css=CUSTOM_CSS,
    )
