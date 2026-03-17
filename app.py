# =============================================
# Checkpoint 1 - VAE PneumoniaMNIST
# Interface Streamlit para triagem de pneumonia
# =============================================
# pip install streamlit tensorflow numpy pandas plotly altair Pillow
# Para rodar: streamlit run app.py
# =============================================

import os
import json
import io
import time
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
import plotly.express as px
import altair as alt
from PIL import Image


# --- Caminhos dos arquivos do modelo ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
WEIGHTS_PATH = os.path.join(MODELS_DIR, 'vae_pneumonia.weights.h5')
CONFIG_PATH = os.path.join(MODELS_DIR, 'config.json')


# --- Camada de amostragem (reparametrization trick) ---
class Sampling(tf.keras.layers.Layer):
    def call(self, inputs, **kwargs):
        z_mean, z_log_var = inputs
        epsilon = tf.random.normal(shape=tf.shape(z_mean))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# --- Construir o encoder ---
def build_encoder(latent_dim):
    inputs = tf.keras.Input(shape=(28, 28, 1))
    x = tf.keras.layers.Conv2D(32, 3, strides=2, padding='same', activation='relu')(inputs)
    x = tf.keras.layers.Conv2D(64, 3, strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation='relu')(x)
    z_mean = tf.keras.layers.Dense(latent_dim, name='z_mean')(x)
    z_log_var = tf.keras.layers.Dense(latent_dim, name='z_log_var')(x)
    z = Sampling()([z_mean, z_log_var])
    return tf.keras.Model(inputs, [z_mean, z_log_var, z], name='encoder')


# --- Construir o decoder ---
def build_decoder(latent_dim):
    latent_inputs = tf.keras.Input(shape=(latent_dim,))
    x = tf.keras.layers.Dense(7 * 7 * 64, activation='relu')(latent_inputs)
    x = tf.keras.layers.Reshape((7, 7, 64))(x)
    x = tf.keras.layers.Conv2DTranspose(64, 3, strides=2, padding='same', activation='relu')(x)
    x = tf.keras.layers.Conv2DTranspose(32, 3, strides=2, padding='same', activation='relu')(x)
    outputs = tf.keras.layers.Conv2DTranspose(1, 3, padding='same', activation='sigmoid')(x)
    return tf.keras.Model(latent_inputs, outputs, name='decoder')


# --- Classe do VAE ---
class VAE(tf.keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder

    def call(self, inputs, training=False):
        z_mean, z_log_var, z = self.encoder(inputs, training=training)
        return self.decoder(z, training=training)

    def encode(self, inputs, training=False):
        return self.encoder(inputs, training=training)

    def decode(self, z, training=False):
        return self.decoder(z, training=training)


# --- Carregar modelo com cache (carrega so uma vez) ---
@st.cache_resource
def load_model():
    if not os.path.exists(CONFIG_PATH) or not os.path.exists(WEIGHTS_PATH):
        return None, 'Modelo nao encontrado. Rode o train_vae.py primeiro.'
    with open(CONFIG_PATH, 'r', encoding='utf-8') as f:
        config = json.load(f)
    latent_dim = int(config.get('latent_dim', 16))
    encoder = build_encoder(latent_dim)
    decoder = build_decoder(latent_dim)
    vae = VAE(encoder, decoder)
    dummy = tf.zeros((1, 28, 28, 1))
    _ = vae(dummy, training=False)
    vae.load_weights(WEIGHTS_PATH)
    return vae, None


# --- Pre-processamento da imagem ---
def preprocess_image(image):
    if image.mode != 'L':
        image = image.convert('L')
    if image.size != (28, 28):
        image = image.resize((28, 28))
    arr = np.array(image).astype('float32')
    if arr.max() > 1.0:
        arr = arr / 255.0
    arr = np.expand_dims(arr, axis=-1)   # (28,28,1)
    arr = np.expand_dims(arr, axis=0)    # (1,28,28,1)
    return arr


# --- Calcular erro de reconstrucao (MSE) com cache ---
@st.cache_data
def compute_reconstruction_error(x, x_recon):
    return float(np.mean((x - x_recon) ** 2))


# --- Classificar baseado nos thresholds ---
@st.cache_data
def classify_pneumonia(mse, threshold_normal, threshold_borderline):
    if mse < threshold_normal:
        return "NORMAL", "Baixo risco de pneumonia", "green"
    elif mse < threshold_borderline:
        return "BORDERLINE", "Risco moderado - recomenda-se avaliacao medica", "orange"
    else:
        return "POSSIVEL PNEUMONIA", "Alto risco - urgente avaliacao medica", "red"


# --- Gerar imagens sinteticas ---
def generate_new_images(vae, num_images=4):
    latent_dim = vae.encoder.output_shape[0][-1]
    z_samples = np.random.normal(0, 1, (num_images, latent_dim))
    generated = vae.decode(z_samples, training=False).numpy()
    return generated


# =============================================
# CONFIGURACAO DA PAGINA
# =============================================
st.set_page_config(
    page_title='VAE PneumoniaMNIST - Checkpoint 1',
    layout='wide'
)


# =============================================
# INICIALIZACAO DO SESSION STATE
# =============================================
# Historico de analises feitas
if "history" not in st.session_state:
    st.session_state.history = []

# Ultimo resultado (pra nao recalcular toda hora)
if "last_result" not in st.session_state:
    st.session_state.last_result = None

# Log de feedbacks do usuario (human-in-the-loop)
if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []

# Controla se a analise ja rodou ou nao
if "analysis_ran" not in st.session_state:
    st.session_state.analysis_ran = False

# Imagens geradas pelo decoder
if "generated_images" not in st.session_state:
    st.session_state.generated_images = None

# Quantidade de imagens geradas
if "num_generated" not in st.session_state:
    st.session_state.num_generated = 4

# DataFrame com historico formatado
if "history_df" not in st.session_state:
    st.session_state.history_df = pd.DataFrame(
        columns=["Execucao", "Classificacao", "Erro MSE", "Confianca (%)"]
    )


# =============================================
# CALLBACK - reseta quando muda configuracao
# =============================================
def reset_analysis():
    st.session_state.analysis_ran = False
    st.session_state.last_result = None
    st.toast("Configuracao alterada! Rode a analise de novo.")


# =============================================
# SIDEBAR - configuracoes gerais
# =============================================
st.sidebar.header("Modelo VAE")

# Carrega o modelo (so carrega 1 vez por causa do cache)
vae, err = load_model()
if err:
    st.sidebar.error(err)
    st.stop()
else:
    st.sidebar.success("Modelo carregado!")
    st.sidebar.info(f"Dimensao latente: {vae.encoder.output_shape[0][-1]}")

st.sidebar.markdown("---")
st.sidebar.header("Configuracoes de Triagem")

# Slider pro threshold normal - quando muda, reseta a analise
st.sidebar.slider(
    "Threshold Normal (MSE)",
    min_value=0.000, max_value=0.050, value=0.010, step=0.001,
    format="%.3f",
    key="threshold_normal",
    on_change=reset_analysis,
    help="MSE abaixo desse valor = NORMAL",
)

# Slider pro threshold borderline
st.sidebar.slider(
    "Threshold Borderline (MSE)",
    min_value=0.000, max_value=0.100, value=0.020, step=0.001,
    format="%.3f",
    key="threshold_borderline",
    on_change=reset_analysis,
    help="MSE entre Normal e esse valor = BORDERLINE",
)

# Checkbox pra ativar animacoes de carregamento
st.sidebar.checkbox(
    "Simular latencia (animacoes)",
    value=True,
    key="simulate_latency",
)

st.sidebar.markdown("---")

# Botao pra limpar cache
if st.sidebar.button("Limpar Cache"):
    st.cache_data.clear()
    st.sidebar.success("Cache limpo!")

st.sidebar.markdown("---")
st.sidebar.markdown("### Sobre")
st.sidebar.info(
    "Sistema de triagem de pneumonia usando VAE. "
    "O erro de reconstrucao indica se a imagem e anomala. "
    "Sempre consulte um medico!"
)


# =============================================
# TITULO E UPLOAD
# =============================================
st.title("VAE PneumoniaMNIST - Triagem de Pneumonia e Geracao de Imagens")

# Upload da imagem
uploaded = st.file_uploader(
    "Envie uma imagem de raio-X para analise (PNG/JPG)",
    type=["png", "jpg", "jpeg"],
)

# Empty state - se nao tem imagem, mostra mensagem e para
if not uploaded:
    st.info("Envie uma imagem de raio-X acima para comecar a analise.")
    st.stop()


# =============================================
# BOTAO DE EXECUTAR (gatilho)
# =============================================
if st.button("Executar Triagem", type="primary"):
    st.session_state.analysis_ran = True
    st.session_state.run_file_key = uploaded.name + str(uploaded.size)


# =============================================
# EXECUCAO DA ANALISE (controlada pelo estado)
# =============================================
if st.session_state.analysis_ran:

    file_key = st.session_state.get("run_file_key", "")

    # --- Animacoes de carregamento (so na primeira vez pro arquivo) ---
    if st.session_state.get("last_file_key") != file_key:
        if st.session_state.simulate_latency:
            with st.spinner("Pre-processando imagem..."):
                time.sleep(0.5)
            with st.spinner("Codificando no espaco latente..."):
                time.sleep(0.5)
            with st.spinner("Reconstruindo imagem..."):
                bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    bar.progress(i + 1)
            st.toast("Analise concluida!")
        st.session_state.last_file_key = file_key

    # --- Processamento principal ---
    image = Image.open(io.BytesIO(uploaded.read()))
    x = preprocess_image(image)
    recon = vae(x, training=False).numpy()
    mse = compute_reconstruction_error(x, recon)

    # Classificacao usando os thresholds da sidebar
    classification, description, color = classify_pneumonia(
        mse,
        st.session_state.threshold_normal,
        st.session_state.threshold_borderline,
    )
    confidence_percent = max(0, int((1 - mse) * 100)) if mse < 1 else 0

    # Salva resultado e historico (so se for arquivo novo)
    if st.session_state.last_result is None or st.session_state.last_result.get("file_key") != file_key:
        st.session_state.last_result = {
            "x": x, "recon": recon, "mse": mse,
            "classification": classification,
            "confidence": confidence_percent,
            "file_key": file_key,
        }
        new_row = pd.DataFrame([{
            "Execucao": len(st.session_state.history) + 1,
            "Classificacao": classification,
            "Erro MSE": round(mse, 6),
            "Confianca (%)": confidence_percent,
        }])
        st.session_state.history_df = pd.concat(
            [st.session_state.history_df, new_row], ignore_index=True
        )
        st.session_state.history.append({
            "classification": classification,
            "mse": mse,
            "confidence": confidence_percent,
        })

    # =============================================
    # TABS COM OS RESULTADOS
    # =============================================
    tab_triagem, tab_geracao, tab_dados, tab_monitor, tab_sobre = st.tabs([
        "Triagem & Validacao",
        "Gerar Imagens",
        "Dados & Historico",
        "Monitoramento",
        "Sobre o Modelo",
    ])

    # =============================================
    # TAB 1 - TRIAGEM E VALIDACAO HUMANA
    # =============================================
    with tab_triagem:
        # Mostra imagem original e reconstruida lado a lado
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Imagem Original")
            st.image(x[0].squeeze(), clamp=True, width=150)
        with col2:
            st.subheader("Reconstrucao VAE")
            st.image(recon[0].squeeze(), clamp=True, width=150)

        st.markdown("---")
        st.subheader("Resultado da Triagem")

        # Delta em relacao a analise anterior
        prev_mse = st.session_state.history[-2]["mse"] if len(st.session_state.history) >= 2 else None
        delta_mse = f"{(mse - prev_mse):+.6f}" if prev_mse is not None else None

        # Metricas em 3 colunas
        m1, m2, m3 = st.columns(3)
        m1.metric("Erro de Reconstrucao (MSE)", f"{mse:.6f}", delta=delta_mse, delta_color="inverse")
        m2.metric("Classificacao", classification)
        m3.metric("Confianca estimada", f"{confidence_percent}%")

        # Barra de confianca visual
        st.progress(confidence_percent)

        # Alerta com cor semantica (verde/amarelo/vermelho)
        if color == "green":
            st.success(f"NORMAL - {description}")
        elif color == "orange":
            st.warning(f"BORDERLINE - {description}")
        else:
            st.error(f"POSSIVEL PNEUMONIA - {description}")

        # Banner colorido com HTML
        st.markdown(f"""
        <div style="padding:1rem; border-radius:0.5rem;
                    background-color:{color}20; border-left:4px solid {color}; margin-top:0.5rem;">
            <h4 style="color:{color}; margin:0;">{classification}</h4>
            <p style="margin:0.5rem 0 0 0;">{description}</p>
        </div>
        """, unsafe_allow_html=True)

        st.caption("**Importante:** Isso e apenas um auxiliar de triagem. Sempre consulte um medico para diagnostico definitivo.")

        st.markdown("---")

        # --- Human-in-the-loop: feedback do usuario ---
        st.subheader("Validacao Humana")
        st.write("O modelo acertou? Seu feedback ajuda a monitorar a qualidade do sistema.")

        fc1, fc2 = st.columns(2)
        with fc1:
            if st.button("Classificacao correta"):
                st.session_state.feedback_log.append(
                    {"classification": classification, "mse": mse, "correct": True}
                )
                st.success("Feedback registrado: correto!")
        with fc2:
            if st.button("Classificacao incorreta"):
                st.session_state.feedback_log.append(
                    {"classification": classification, "mse": mse, "correct": False}
                )
                st.error("Feedback registrado: incorreto!")

    # =============================================
    # TAB 2 - GERACAO DE IMAGENS
    # =============================================
    with tab_geracao:
        st.subheader("Gerar Novas Imagens de Raio-X")
        st.write("O VAE consegue gerar imagens sinteticas de raio-X amostrando do espaco latente.")

        col_gen1, col_gen2 = st.columns([2, 1])
        with col_gen1:
            num_images = st.slider("Quantidade de imagens", 1, 8, 4)
            if st.button("Gerar Imagens", type="primary"):
                with st.spinner("Gerando imagens..."):
                    generated = generate_new_images(vae, num_images)
                    st.session_state.generated_images = generated
                    st.session_state.num_generated = num_images

        with col_gen2:
            st.markdown("""
            **Como funciona:**
            - Amostras aleatorias do espaco latente
            - O decoder transforma em imagens
            - Cada clique gera imagens diferentes
            """)

        # Mostra as imagens geradas
        if st.session_state.generated_images is not None:
            st.subheader("Imagens Geradas")
            n = st.session_state.num_generated
            cols = st.columns(n)
            for i, col in enumerate(cols):
                if i < len(st.session_state.generated_images):
                    with col:
                        st.image(
                            st.session_state.generated_images[i].squeeze(),
                            clamp=True,
                            caption=f"Imagem {i+1}",
                            use_column_width=True,
                        )

    # =============================================
    # TAB 3 - DADOS E HISTORICO
    # =============================================
    with tab_dados:
        st.subheader("Historico de Analises")
        st.caption("Tabela com todas as analises feitas nessa sessao. A coluna Confianca mostra uma barra visual.")

        if not st.session_state.history_df.empty:
            st.dataframe(
                st.session_state.history_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Confianca (%)": st.column_config.ProgressColumn(
                        "Confianca",
                        help="Confianca estimada pelo modelo",
                        min_value=0,
                        max_value=100,
                        format="%d%%",
                    ),
                    "Erro MSE": st.column_config.NumberColumn(
                        "Erro MSE", format="%.6f"
                    ),
                },
            )

            st.markdown("#### Estatisticas")
            st.caption("Resumo estatistico dos dados.")
            st.dataframe(
                st.session_state.history_df[["Erro MSE", "Confianca (%)"]].describe().round(6),
                use_container_width=True,
            )
        else:
            st.info("Nenhuma analise realizada ainda.")

    # =============================================
    # TAB 4 - MONITORAMENTO
    # =============================================
    with tab_monitor:
        st.subheader("Monitoramento do Sistema")

        total_fb = len(st.session_state.feedback_log)
        if total_fb > 0:
            correct = sum(1 for f in st.session_state.feedback_log if f["correct"])
            accuracy = correct / total_fb

            mon1, mon2, mon3 = st.columns(3)
            mon1.metric("Feedbacks recebidos", total_fb)
            mon2.metric("Acertos validados", correct)
            mon3.metric("Acuracia percebida", f"{int(accuracy * 100)}%")

            # Alerta de degradacao do modelo
            if accuracy < 0.7:
                st.warning("Possivel degradacao do modelo detectada! Acuracia abaixo de 70%.")
            else:
                st.success(f"Modelo operando normalmente. Acuracia: {int(accuracy * 100)}%")
        else:
            st.info("Ainda nao tem feedback suficiente. Use os botoes na aba de Triagem para avaliar as classificacoes.")

        st.markdown("---")

        # Grafico de evolucao do MSE
        if len(st.session_state.history) > 1:
            st.markdown("#### Evolucao do Erro (MSE)")
            mse_series = pd.DataFrame(
                {"Erro MSE": [h["mse"] for h in st.session_state.history]},
                index=range(1, len(st.session_state.history) + 1),
            )
            mse_series.index.name = "Execucao"
            st.line_chart(mse_series)

        # Grafico de distribuicao de classificacoes com Plotly
        if len(st.session_state.history) > 0:
            st.markdown("#### Distribuicao de Classificacoes")
            class_counts = pd.DataFrame(st.session_state.history)
            class_counts = class_counts["classification"].value_counts().reset_index()
            class_counts.columns = ["Classificacao", "Quantidade"]

            fig = px.bar(
                class_counts,
                x="Classificacao",
                y="Quantidade",
                color="Classificacao",
                color_discrete_map={
                    "NORMAL": "green",
                    "BORDERLINE": "orange",
                    "POSSIVEL PNEUMONIA": "red",
                },
            )
            fig.update_layout(showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # Filtro de historico
        if not st.session_state.history_df.empty:
            st.markdown("---")
            st.markdown("#### Filtrar por MSE maximo")

            max_mse_filter = st.slider(
                "MSE maximo",
                min_value=0.000, max_value=0.100, value=0.050, step=0.001,
                format="%.3f",
                key="mse_filter",
            )

            if st.button("Aplicar filtro"):
                st.session_state["filtered_history"] = st.session_state.history_df[
                    st.session_state.history_df["Erro MSE"] <= max_mse_filter
                ]

            if "filtered_history" in st.session_state:
                st.dataframe(
                    st.session_state["filtered_history"],
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Confianca (%)": st.column_config.ProgressColumn(
                            "Confianca (%)", min_value=0, max_value=100, format="%d%%"
                        ),
                        "Erro MSE": st.column_config.NumberColumn("Erro MSE", format="%.6f"),
                    },
                )

    # =============================================
    # TAB 5 - SOBRE O MODELO
    # =============================================
    with tab_sobre:
        st.header("Sobre o Modelo VAE")

        st.markdown("""
        ### Arquitetura

        **Encoder:**
        Conv2D(32) -> Conv2D(64) -> Flatten -> Dense(128) -> Espaco Latente

        **Decoder:**
        Dense(7x7x64) -> Reshape -> Conv2DTranspose(64) -> Conv2DTranspose(32) -> Saida

        ### Como funciona a triagem

        1. **Imagens Normais:** O VAE aprendeu a reconstruir imagens normais. Entao o erro de reconstrucao e baixo.
        2. **Imagens com Pneumonia:** Como o padrao e diferente do que o modelo aprendeu, o erro de reconstrucao fica alto.
        3. **Thresholds:** Voce pode ajustar os limites na barra lateral:
           - MSE < Threshold Normal -> **NORMAL**
           - Entre os dois thresholds -> **BORDERLINE**
           - MSE > Threshold Borderline -> **POSSIVEL PNEUMONIA**

        ### Limitacoes

        - Treinado so com PneumoniaMNIST (imagens 28x28 preto e branco)
        - Nao substitui diagnostico medico
        - A qualidade da imagem afeta o resultado
        """)

        st.markdown("---")
        st.subheader("Estatisticas do Modelo")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Parametros Encoder", f"{vae.encoder.count_params():,}")
            st.metric("Parametros Decoder", f"{vae.decoder.count_params():,}")
        with col2:
            st.metric("Total de Parametros", f"{vae.count_params():,}")
            st.metric("Dimensao Latente", vae.encoder.output_shape[0][-1])

else:
    # Estado vazio: nenhuma analise rodou ainda
    st.info("Configure os parametros na barra lateral e clique em **Executar Triagem** para comecar.")


# =============================================
# FOOTER
# =============================================
st.markdown("---")
st.caption(
    "Modelo VAE para Triagem de Pneumonia | "
    "Feito com TensorFlow e Streamlit | "
    "Sempre consulte um medico para diagnostico definitivo."
)
