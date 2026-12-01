import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL = "facebook/nllb-200-distilled-600M"

LANGS = {
    "English": "eng_Latn",
    "Tamil": "tam_Taml",
    "Hindi": "hin_Deva",
    "Malayalam": "mal_Mlym",
    "Telugu": "tel_Telu",
    "Kannada": "kan_Knda",
    "Marathi": "mar_Deva",
    "Bengali": "ben_Beng",
    "Gujarati": "guj_Gujr",
    "Urdu": "urd_Arab",
    "French": "fra_Latn",
    "Spanish": "spa_Latn",
    "German": "deu_Latn",
    "Arabic": "arb_Arab",
    "Japanese": "jpn_Jpan",
}

print("Loading model... first run downloads about 2.4 GB")
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)


def translate(text, source, target):
    if not text.strip():
        return "Please enter some text."
    if source == target:
        return text
    tokenizer.src_lang = LANGS[source]
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=400)
    with torch.no_grad():
        generated = model.generate(
            **inputs,
            forced_bos_token_id=tokenizer.convert_tokens_to_ids(LANGS[target]),
            max_length=400,
        )
    return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]


with gr.Blocks(title="Multilingual Translator") as demo:
    gr.Markdown("# 🌐 Multilingual Translator\nPowered by Meta NLLB-200")
    with gr.Row():
        source = gr.Dropdown(list(LANGS), value="English", label="Source language")
        target = gr.Dropdown(list(LANGS), value="Tamil", label="Target language")
    text = gr.Textbox(lines=5, label="Input text", placeholder="Type or paste text here...")
    btn = gr.Button("Translate", variant="primary")
    output = gr.Textbox(lines=5, label="Translation")
    btn.click(translate, inputs=[text, source, target], outputs=output)

demo.launch(share=True)