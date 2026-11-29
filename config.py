"""Configurações centrais da Elis. Ajuste aqui sem mexer no resto do código."""
import re
import unicodedata

# --- Modelos -----------------------------------------------------------------
MODELO_CEREBRO = "llama3.1"
MODELO_VISAO = "llava"
MODELO_WHISPER = "small"          # tiny | base | small (maior = mais preciso e mais lento)
IDIOMA = "pt"

# --- Hardware ----------------------------------------------------------------
INDICE_CAMERA = 0
CAMERA_INICIAL_LIGADA = False
MICROFONE_INICIAL_LIGADO = True
LIMIAR_VOZ_MINIMO = 300           # sensibilidade do microfone (menor = mais sensível)

# --- Conversa ----------------------------------------------------------------
MAX_TURNOS_MEMORIA = 10
PROMPT_SISTEMA = (
    "Você é a Elis, uma assistente pessoal inspirada no JARVIS. Responda sempre em "
    "português do Brasil, de forma natural, educada e objetiva (no máximo 3 frases), "
    "pois suas respostas também são faladas em voz alta. Não use markdown, listas, "
    "emojis ou símbolos especiais."
)

# --- Intenções (palavras inteiras, sem acentos) -------------------------------
PADRAO_VISAO = re.compile(
    r"\b(veja|olhe|olha|observe|enxerga|enxergue)\b"
    r"|o que (voce )?(esta )?(vendo|ve)\b|o que e isso|na sua frente|na camera"
)
PADRAO_SAIDA = re.compile(r"\b(tchau|encerrar|desligar|sair|ate logo)\b")

# --- Visual (tema JARVIS) ----------------------------------------------------
COR_FUNDO = "#050b14"
COR_PAINEL = "#0a1626"
COR_TEXTO = "#cfefff"
COR_DESTAQUE = "#00d4ff"


def normalizar(texto: str) -> str:
    """Minúsculas e sem acentos, para facilitar a detecção de intenções."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c)).strip()
