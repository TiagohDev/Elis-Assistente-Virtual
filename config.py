"""Configurações centrais da Elis. Ajuste aqui sem mexer no resto do código."""
import re
import unicodedata
from pathlib import Path


MODELO_CEREBRO = "llama3.1"
MODELO_VISAO = "llava"
MODELO_WHISPER = "small" 
WHISPER_BEAM = 5   
IDIOMA = "pt"
PROMPT_INICIAL_WHISPER = "Elis, abra o YouTube. Abrir o Spotify. Abra o Chrome. Pesquise na internet. Crie um arquivo. Desligar."


VOZ_MOTORES = ("edge", "kokoro", "piper")
EDGE_VOZ = "pt-BR-FranciscaNeural"   
EDGE_VELOCIDADE = "+0%"       
EDGE_TOM = "+0Hz"                 
KOKORO_VOZ = "pf_dora"           
KOKORO_VELOCIDADE = 1.0         
KOKORO_MODELO = "kokoro-v1.0.onnx"   
VOZ_PIPER = "pt_BR-faber-medium" 
VOZ_VELOCIDADE = 1.0              

MOSTRAR_TEMPOS = True          

# Hardware 
INDICE_CAMERA = 0
CAMERA_INICIAL_LIGADA = True     
MICROFONE_INICIAL_LIGADO = True
LIMIAR_VOZ_MINIMO = 300     

# Conversa 
MAX_TURNOS_MEMORIA = 10
PROMPT_SISTEMA = (
    "Você é a Elis, uma assistente pessoal inspirada no JARVIS. Responda sempre em "
    "português do Brasil, de forma natural, educada e objetiva (no máximo 3 frases), "
    "pois suas respostas também são faladas em voz alta. Não use markdown, listas, "
    "emojis ou símbolos especiais. Você só conversa: NUNCA diga que abriu programas, sites ou "
    "arquivos, nem que executou ações no computador, pois isso é feito por comandos específicos. "
    "Se o pedido parecer um comando para o computador, peça para o usuário repetir, por exemplo: "
    "'abra o YouTube'."
)

# Intenções 
PADRAO_VISAO = re.compile(
    r"\b(veja|olhe|olha|observe|enxerga|enxergue)\b"
    r"|o que (voce )?(esta )?(vendo|ve)\b|o que e isso|na sua frente|na camera"
)

PADRAO_COMANDO = re.compile(r"^(?!como\b|por que\b|porque\b|o que\b|quando\b|qual\b|quem\b).*\b(abr\w+|execut\w+)\b")
PADRAO_SAIDA = re.compile(r"\b(tchau|encerrar|desligar|sair|ate logo)\b")

# Reconhecimento facial
PASTA_DADOS = Path(__file__).resolve().parent / "dados"   # banco, fotos e modelos
LIMIAR_FACE = 0.363        
PASTA_WORKSPACE = Path(__file__).resolve().parent / "workspace"   # onde os scripts criados são salvos
TEMPO_PEDIDO_NOME = 60     # segundos esperando a pessoa dizer o nome antes de cancelar

PADRAO_ESQUECER = re.compile(r"\b(esqueca|apague|apaga|exclua|remova)\b.*\b(rosto|cadastro|dados)\b")
PADRAO_QUEM_SOU = re.compile(r"\bquem sou eu\b")
PADRAO_RENOMEAR = re.compile(
    r"\b(?:renome\w+|mude|muda|mudar|troque|troca|trocar|altere|altera|alterar|atualize|atualiza)\b"
    r".*\bmeu (?:nome|usuario)\b(?!\s+de\s+(?:arquivo|pasta))(?:.*?\b(?:para|pra|como)\s+(.+))?$")
PADRAO_ME_CHAME = re.compile(r"\bme (?:chame|chama|chamar)\s+(?:de|por)\s+(.+)$")

# Visual 
FPS_HOLOGRAMA = 20                # menos = mais leve para o processador; mais = mais fluido
COR_FUNDO = "#050816"             # azul-marinho quase preto
COR_PAINEL = "#0b1024"
COR_TEXTO = "#e6e8f5"
COR_DESTAQUE = "#7b82ff"          # azul-violeta (detalhes da interface)
COR_DISCRETA = "#7d86a8"
COR_LINHA = "#1a2142"


def normalizar(texto: str) -> str:
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c)).strip()
