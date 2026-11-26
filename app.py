import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Mantenimiento predictivo", page_icon="🛠️", layout="wide")

FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
ESTADOS = {0: "Operación normal", 1: "Mantenimiento preventivo", 2: "Fallo crítico"}


# El modelo se carga una sola vez; esta app solo necesita el .pkl, no el CSV.
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")


try:
    modelo = cargar_modelo()
except FileNotFoundError:
    st.error("No encuentro modelo_mantenimiento.pkl. Corre primero: python entrenar.py")
    st.stop()


# ---------- Panel lateral ----------
st.sidebar.header("Lecturas de la máquina")
temperatura = st.sidebar.slider("Temperatura (°C)", 40.0, 120.0, 60.0, 0.5)
vibracion = st.sidebar.slider("Vibración (mm/s)", 0.0, 12.0, 1.5, 0.1)
horas = st.sidebar.slider("Horas de operación", 0, 5000, 300, 10)
presion = st.sidebar.slider("Presión (PSI)", 70.0, 170.0, 92.0, 0.5)

# ---------- Cuerpo ----------
st.title("Monitoreo de maquinaria")
st.caption("Mueve los controles de la izquierda para simular lo que reportan los sensores.")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Temperatura", f"{temperatura} °C")
c2.metric("Vibración", f"{vibracion} mm/s")
c3.metric("Operación", f"{horas} hrs")
c4.metric("Presión", f"{presion} PSI")

lectura = pd.DataFrame([[temperatura, vibracion, horas, presion]], columns=FEATURES)
estado = int(modelo.predict(lectura)[0])
probabilidades = modelo.predict_proba(lectura)[0]

st.divider()

if estado == 0:
    st.success("Operación normal: la máquina está dentro de parámetros.")
elif estado == 1:
    st.warning("Mantenimiento preventivo: hay desgaste, conviene programar revisión.")
else:
    st.error("Fallo crítico: riesgo inminente de avería, se recomienda paro inmediato.")

st.subheader("¿Qué tan seguro está el modelo?")
cols_prob = st.columns(len(modelo.classes_))
for col, clase, p in zip(cols_prob, modelo.classes_, probabilidades):
    col.metric(ESTADOS[int(clase)], f"{p * 100:.1f}%")


# ---------- Groq ----------
def obtener_cliente():
    """Devuelve el cliente de Groq, o None si no hay llave configurada."""
    try:
        from groq import Groq
        return Groq(api_key=st.secrets["GROQ_API_KEY"])
    except Exception:
        return None


def elegir_modelo(client):
    """Busca un modelo de chat vigente en lugar de fijar un nombre que mañana puede desaparecer."""
    excluidos = ["whisper", "guard", "tts", "playai", "embed"]
    activos = [
        m.id for m in client.models.list().data
        if not any(x in m.id.lower() for x in excluidos)
    ]
    return next((m for m in activos if "llama" in m.lower()), activos[0])


SYSTEM_PROMPT = (
    "Eres el Jefe de Mantenimiento Industrial de una planta de manufactura automatizada. "
    "Hablas en español, con tono técnico, directo y sin rodeos. "
    "Basas tus decisiones solo en las lecturas que te dan; no inventes datos."
)


def armar_pedido(estado, t, v, h, p):
    datos = (
        f"Lecturas actuales: temperatura {t} °C, vibración {v} mm/s, "
        f"{h} horas de operación, presión {p} PSI."
    )
    if estado == 0:
        return (
            f"{datos}\nEl clasificador indica operación normal. "
            "Escribe un dictamen breve (máximo 3 líneas) de monitoreo preventivo."
        )
    nivel = "mantenimiento preventivo" if estado == 1 else "FALLO CRÍTICO (requiere paro inmediato)"
    return (
        f"{datos}\nEl clasificador indica: {nivel}.\n"
        "Redacta una Orden de Trabajo en Markdown con estas secciones:\n"
        "1. Folio (inventa uno con formato OT-AAAA-NNN)\n"
        "2. Diagnóstico (basado en las lecturas)\n"
        "3. Tres acciones técnicas, numeradas y concretas\n"
        "4. Equipo de seguridad (EPP) necesario\n"
        "Ajusta la urgencia al nivel indicado."
    )


st.divider()
st.subheader("Orden de trabajo")

if st.button("Generar dictamen / orden de trabajo", type="primary"):
    client = obtener_cliente()
    if client is None:
        st.info(
            "No hay llave de Groq configurada, así que solo muestro el diagnóstico del modelo. "
            f"Estado detectado: **{ESTADOS[estado]}**."
        )
    else:
        try:
            with st.spinner("Redactando..."):
                respuesta = client.chat.completions.create(
                    model=elegir_modelo(client),
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": armar_pedido(estado, temperatura, vibracion, horas, presion)},
                    ],
                    temperature=0.3,
                )
            st.markdown(respuesta.choices[0].message.content)
        except Exception:
            # Llave inválida, límite de peticiones, sin internet... la app no se cae.
            st.info(
                "No pude contactar a Groq en este momento (revisa la llave o el límite de uso). "
                f"El diagnóstico del modelo sigue siendo: **{ESTADOS[estado]}**."
            )
