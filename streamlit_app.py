import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL = "facebook/nllb-200-distilled-600M"
LANGS = {"English": "eng_Latn", "Tamil": "tam_Taml",
         "Hindi": "hin_Deva", "French": "fra_Latn"}

@st.cache_resource          # loads the model only once
def load():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL)
    return tok, model

tok, model = load()

st.title("🌐 Multilingual Translator")
col1, col2 = st.columns(2)
source = col1.selectbox("Source language", list(LANGS), index=0)
target = col2.selectbox("Target language", list(LANGS), index=1)
text = st.text_area("Input text", height=150)

if st.button("Translate", type="primary") and text.strip():
    tok.src_lang = LANGS[source]
    inputs = tok(text, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            forced_bos_token_id=tok.convert_tokens_to_ids(LANGS[target]),
            max_new_tokens=256,
        )
    st.text_area("Translation", tok.batch_decode(out, skip_special_tokens=True)[0], height=150)