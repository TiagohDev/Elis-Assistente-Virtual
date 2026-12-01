"""Configurações centrais da Elis. Ajuste aqui sem mexer no resto do código."""
import re
import unicodedata
from pathlib import Path

# --- Modelos -----------------------------------------------------------------
MODELO_CEREBRO = "llama3.1"
MODELO_VISAO = "llava"
MODELO_WHISPER = "small"          # tiny | base | small (maior = mais preciso e mais lento)
# Dica de velocidade: "base" transcreve bem mais rápido que "small", com um pouco menos de precisão.
IDIOMA = "pt"
WHISPER_BEAM = 3                  # 1 = mais rápido; 5 = mais preciso (e mais lento)
# Dica de vocabulário para o Whisper acertar os comandos. Se ela começar a "ouvir" estas frases
# no silêncio, apague o texto (deixe ""):
PROMPT_INICIAL_WHISPER = "Elis, abra o YouTube. Abrir o Spotify. Abra o Chrome. Pesquise na internet. Crie um arquivo. Desligar."

# --- Voz (Piper: voz neural local) ---------------------------------------------
# Ordem de tentativa dos motores de voz. Se um falhar (até no meio da conversa), passa para o próximo;
# se todos falharem, usa a voz do Windows.
#   "edge"   = voz neural ONLINE da Microsoft (a mais natural; o texto falado é enviado à Microsoft)
#   "kokoro" = voz neural local, offline
#   "piper"  = voz neural local masculina, offline
# Para ficar 100% offline: VOZ_MOTORES = ("kokoro", "piper")
VOZ_MOTORES = ("edge", "kokoro", "piper")
EDGE_VOZ = "pt-BR-FranciscaNeural"   # se não existir, usa a primeira voz feminina pt-BR disponível
EDGE_VELOCIDADE = "+0%"           # ex.: "-8%" fala mais devagar, "+5%" mais rápido
EDGE_TOM = "+0Hz"                 # ex.: "-4Hz" deixa a voz um pouco mais grave
KOKORO_VOZ = "pf_dora"            # feminina, português do Brasil (masculinas: pm_alex, pm_santa)
KOKORO_VELOCIDADE = 1.0           # abaixo de 1 = mais devagar; acima de 1 = mais rápido
KOKORO_MODELO = "kokoro-v1.0.onnx"   # completo (310 MB). O "kokoro-v1.0.int8.onnx" (92 MB) é menor, com um pouco menos de qualidade
VOZ_PIPER = "pt_BR-faber-medium"  # voz do Piper (masculina), segunda opção
VOZ_VELOCIDADE = 1.0              # só para o Piper: acima de 1 fala mais devagar

# --- Fluidez da fala (evita pausas no meio da resposta) -------------------------
# "fluida": espera juntar texto suficiente antes de começar, para a fala não alcançar o modelo.
# "rapida": começa a falar assim que a primeira frase fica pronta (pode ter pausas se o modelo for lento).
FALA_ESTILO = "fluida"
FALA_CHARS_POR_SEGUNDO = 16       # velocidade média da fala da Elis (caracteres por segundo)
FALA_TAMANHO_ESPERADO = 200       # tamanho típico de uma resposta, em caracteres
FALA_ESPERA_MAXIMA = 6.0          # nunca fica mais que isso (segundos) esperando para começar a falar
FALA_VELOCIDADE_MINIMA = 0.8      # se o modelo for lento, a voz desacelera até esse fator (0.8 = 20% mais devagar)

# --- Diagnóstico ---------------------------------------------------------------
MOSTRAR_TEMPOS = True             # mostra no chat quanto cada etapa demorou

# --- Hardware ----------------------------------------------------------------
INDICE_CAMERA = 0
CAMERA_INICIAL_LIGADA = True      # o reconhecimento facial precisa da câmera ligada
MICROFONE_INICIAL_LIGADO = True
LIMIAR_VOZ_MINIMO = 300           # sensibilidade do microfone (menor = mais sensível)

# --- Conversa ----------------------------------------------------------------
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

# --- Intenções (palavras inteiras, sem acentos) -------------------------------
PADRAO_VISAO = re.compile(
    r"\b(veja|olhe|olha|observe|enxerga|enxergue)\b"
    r"|o que (voce )?(esta )?(vendo|ve)\b|o que e isso|na sua frente|na camera"
)
# Frase curta com verbo de abrir/executar que nenhuma ferramenta reconheceu: não deixar o modelo inventar
PADRAO_COMANDO = re.compile(r"^(?!como\b|por que\b|porque\b|o que\b|quando\b|qual\b|quem\b).*\b(abr\w+|execut\w+)\b")
PADRAO_SAIDA = re.compile(r"\b(tchau|encerrar|desligar|sair|ate logo)\b")

# --- Reconhecimento facial -----------------------------------------------------
PASTA_DADOS = Path(__file__).resolve().parent / "dados"   # banco, fotos e modelos
LIMIAR_FACE = 0.363        # similaridade mínima (cosseno) para considerar a mesma pessoa
PASTA_WORKSPACE = Path(__file__).resolve().parent / "workspace"   # onde os scripts criados são salvos
TEMPO_PEDIDO_NOME = 60     # segundos esperando a pessoa dizer o nome antes de cancelar

PADRAO_ESQUECER = re.compile(r"\b(esqueca|apague|apaga|exclua|remova)\b.*\b(rosto|cadastro|dados)\b")
PADRAO_QUEM_SOU = re.compile(r"\bquem sou eu\b")
# "mude meu nome para Ana" / "renomeie meu nome de usuário para Ana" (grupo 1 = novo nome, pode faltar)
PADRAO_RENOMEAR = re.compile(
    r"\b(?:renome\w+|mude|muda|mudar|troque|troca|trocar|altere|altera|alterar|atualize|atualiza)\b"
    r".*\bmeu (?:nome|usuario)\b(?!\s+de\s+(?:arquivo|pasta))(?:.*?\b(?:para|pra|como)\s+(.+))?$")
PADRAO_ME_CHAME = re.compile(r"\bme (?:chame|chama|chamar)\s+(?:de|por)\s+(.+)$")

# --- Visual (holograma azul-marinho e roxo) ------------------------------------
FPS_HOLOGRAMA = 20                # menos = mais leve para o processador; mais = mais fluido
COR_FUNDO = "#050816"             # azul-marinho quase preto
COR_PAINEL = "#0b1024"
COR_TEXTO = "#e6e8f5"
COR_DESTAQUE = "#7b82ff"          # azul-violeta (detalhes da interface)
COR_DISCRETA = "#7d86a8"
COR_LINHA = "#1a2142"


def normalizar(texto: str) -> str:
    """Minúsculas e sem acentos, para facilitar a detecção de intenções."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c)).strip()
