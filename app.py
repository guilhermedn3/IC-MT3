"""SolarGuard – aplicação web de classificação do estado de painéis solares (Meta III).

Fluxo: imagem (ficheiro ou câmara) -> RGB 224x224 -> modelo guardado (normalização + EfficientNetB0
congelada + rede de topo) -> probabilidades das 5 classes.

O modelo inclui o seu próprio pré-processamento, por isso a aplicação só precisa de redimensionar a
imagem exatamente como no treino (src/data.py: RGB, 224x224, interpolação bilinear, píxeis em [0, 255]).

Executar localmente:   streamlit run app/app.py
"""
import json
import os
import time
from io import BytesIO
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")   # inferência de 1 imagem ~45x mais rápida neste tipo de CPU
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "model"
EXAMPLES_DIR = APP_DIR / "exemplos"   # 1 imagem do conjunto de teste por classe (opcional)

DESCRICOES = {
    "Clean": "Painel limpo, sem anomalias visíveis.",
    "Damage": "Dano físico ou elétrico visível (fissuras, vidro partido, queimaduras).",
    "Dusty": "Acumulação de pó ou sujidade na superfície.",
    "Shading-Obstruction": "Sombra ou objeto a tapar parte do painel (folhas, ramos, detritos).",
    "Snow-Covered": "Painel coberto, total ou parcialmente, por neve.",
}

st.set_page_config(page_title="SolarGuard", page_icon="☀️", layout="wide")


@st.cache_resource(show_spinner="A carregar o modelo...")
def load_model():
    import keras

    info = json.loads((MODEL_DIR / "model_info.json").read_text(encoding="utf-8"))
    model = keras.models.load_model(MODEL_DIR / info["model_file"])
    size = info["img_size"]
    model.predict_on_batch(np.zeros((1, size, size, 3), "float32"))   # aquecimento
    return model, info


def preprocess(image: Image.Image, size: int) -> np.ndarray:
    """Igual ao treino: RGB, size x size (bilinear), píxeis [0, 255] em float32, lote de 1 imagem."""
    image = ImageOps.exif_transpose(image)   # fotografias de telemóvel: respeitar a orientação
    img = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return np.asarray(img, dtype="float32")[np.newaxis]


def classify(model, info, image):
    x = preprocess(image, info["img_size"])
    t0 = time.perf_counter()
    probs = np.asarray(model.predict_on_batch(x))[0]
    ms = 1000 * (time.perf_counter() - t0)
    return probs, ms


def show_result(image, name, probs, ms, classes, threshold):
    order = np.argsort(probs)[::-1]
    top, conf = classes[order[0]], float(probs[order[0]])
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.image(image, caption=name, width="stretch")
    with c2:
        if conf >= threshold:
            st.success(f"**Classe prevista: {top}** — confiança {100 * conf:.1f}%")
        else:
            st.warning(f"**Classe mais provável: {top}** ({100 * conf:.1f}%), mas a confiança está abaixo do "
                       f"limiar de {100 * threshold:.0f}%. A imagem pode ser ambígua ou não ser um painel solar.")
        st.caption(DESCRICOES.get(top, ""))
        df = pd.DataFrame({"classe": [classes[i] for i in order], "probabilidade (%)": 100 * probs[order]})
        df = df[df["probabilidade (%)"].round(1) > 0]   # esconde as classes que dariam 0,0%
        st.bar_chart(df, x="classe", y="probabilidade (%)", horizontal=True, sort=False,
                     height=60 + 45 * len(df))          # altura ajustada ao n.º de barras
        st.caption(f"Tempo de inferência: {ms:.0f} ms")
    return dict(imagem=name, classe_prevista=top, confianca=round(100 * conf, 1),
                **{c: round(100 * float(p), 1) for c, p in zip(classes, probs)})


def main():
    model, info = load_model()
    classes = info["classes"]
    st.session_state.setdefault("historico", [])

    st.title("☀️ SolarGuard — diagnóstico de painéis solares")
    st.write("Carregue uma ou mais fotografias de painéis fotovoltaicos (ou tire uma com a câmara) e o modelo "
             "indica o estado do painel: **" + "**, **".join(classes) + "**.")

    with st.sidebar:
        st.header("Modelo")
        st.write(f"**Base:** {info['backbone']} pré-treinada no ImageNet (congelada) + rede densa de topo")
        st.write(f"**Entrada:** {info['img_size']}×{info['img_size']} RGB")
        if "test_metrics" in info:
            m = info["test_metrics"]
            st.write(f"**Teste (110 imagens nunca vistas):** accuracy {100 * m['accuracy']:.1f}%, "
                     f"F1-macro {100 * m['f1_macro']:.1f}%")
        threshold = st.slider("Limiar de confiança", 0.0, 1.0, float(info.get("confidence_threshold", 0.5)), 0.05,
                              help="Abaixo deste valor a previsão é marcada como pouco fiável.")
        st.header("Classes")
        for c in classes:
            st.write(f"**{c}** — {DESCRICOES.get(c, '')}")
        st.caption("Projeto de Inteligência Computacional, ISEC 2026/27 — Meta III.")

    tab_file, tab_cam, tab_ex, tab_hist = st.tabs(["📁 Carregar imagens", "📷 Câmara", "🖼️ Exemplos", "🕘 Histórico"])

    with tab_file:
        files = st.file_uploader("Imagens (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp", "bmp"],
                                 accept_multiple_files=True)
        for f in files or []:
            st.divider()
            try:
                image = Image.open(BytesIO(f.getvalue()))
                image.load()
            except Exception:  # noqa: BLE001
                st.error(f"Não foi possível abrir '{f.name}' como imagem.")
                continue
            probs, ms = classify(model, info, image)
            row = show_result(image, f.name, probs, ms, classes, threshold)
            key = ("file", f.name, f.size)
            if key not in st.session_state.setdefault("vistos", set()):
                st.session_state["vistos"].add(key)
                st.session_state["historico"].append(row)

    with tab_cam:
        shot = st.camera_input("Tirar fotografia ao painel")
        if shot is not None:
            image = Image.open(BytesIO(shot.getvalue()))
            probs, ms = classify(model, info, image)
            row = show_result(image, "fotografia da câmara", probs, ms, classes, threshold)
            key = ("cam", hash(shot.getvalue()))
            if key not in st.session_state.setdefault("vistos", set()):
                st.session_state["vistos"].add(key)
                st.session_state["historico"].append(row)

    with tab_ex:
        examples = sorted(EXAMPLES_DIR.glob("*.jpg")) if EXAMPLES_DIR.exists() else []
        if not examples:
            st.info("Não há imagens de exemplo nesta instalação.")
        else:
            st.caption("Imagens do conjunto de TESTE (nunca usadas no treino). O nome do ficheiro é a classe real.")
            pick = st.selectbox("Imagem de exemplo", examples, format_func=lambda p: p.stem)
            image = Image.open(pick)
            probs, ms = classify(model, info, image)
            row = show_result(image, f"exemplo: {pick.stem}", probs, ms, classes, threshold)
            key = ("ex", pick.name)
            if key not in st.session_state.setdefault("vistos", set()):
                st.session_state["vistos"].add(key)
                st.session_state["historico"].append(row)

    with tab_hist:
        hist = st.session_state["historico"]
        if not hist:
            st.info("Ainda não foram classificadas imagens nesta sessão.")
        else:
            df = pd.DataFrame(hist)
            st.dataframe(df, hide_index=True, width="stretch")
            st.download_button("Descarregar histórico (CSV)", df.to_csv(index=False).encode("utf-8"),
                               "solarguard_historico.csv", "text/csv")
            if st.button("Limpar histórico"):
                st.session_state["historico"], st.session_state["vistos"] = [], set()
                st.rerun()


main()
