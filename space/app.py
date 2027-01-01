import gradio as gr
from huggingface_hub import snapshot_download

from model.small_lm import load_model
from model.predict import predict_text
from model.calibration import default_min_confidence
from model.math_solver import solve_math_text

MODEL_DIR = snapshot_download(
    "tbagriyanik/birdil-small-lm", local_dir="model_files"
)
model, tokenizer, label_names = load_model(MODEL_DIR, device="cpu")

MIN_CONFIDENCE = default_min_confidence(MODEL_DIR)
UNSURE_ID = 2

EXAMPLES = [
    "Hava bugün güzel mi?",
    "Is the sky blue?",
    "2+3 = 5 midir?",
    "5 km kaç metre?",
    "Bu bir soru değil, sadece bir cümle.",
    "Are you sure about that?",
]


def answer(message: str, history) -> str:
    text = message.strip()
    if not text:
        return "Lütfen bir soru yazın."

    solved = solve_math_text(text)
    if solved is not None:
        return f"**{solved['display_label']}**\n\n`{solved['reason']}`"

    label, probs, _, _ = predict_text(text, model, tokenizer, device="cpu")
    if max(probs) < MIN_CONFIDENCE:
        label = UNSURE_ID
    name = label_names.get(label, str(label))
    dist = "  ·  ".join(
        f"{label_names[i]}: {p:.0%}" for i, p in enumerate(probs)
    )
    return f"**{name}**\n\n{dist}"


with gr.Blocks(title="birdil Chat") as demo:
    gr.Markdown(
        "# birdil\n"
        "Türkçe/İngilizce metinleri **evet / hayır / bilmiyorum** olarak "
        "sınıflandıran küçük Transformer (~3,3M parametre). "
        "Matematik ve birim soruları önce deterministik çözücüyle yanıtlanır."
    )
    chat = gr.ChatInterface(
        answer,
        examples=EXAMPLES,
        placeholder="Bir soru yazın...",
    )

if __name__ == "__main__":
    demo.launch()
