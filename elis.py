#!/usr/bin/env python3
"""
Elis - Assistente virtual multimodal 100% local e offline (MVP)
Inspirada no OpenJarvis (Stanford SAIL), em versão simplificada.

Pipeline:  Ouvidos (STT) -> Roteador -> Cérebro (Llama) ou Olhos (LLaVA) -> Boca (TTS)

Uso:
    python elis.py            # modo voz (microfone + caixas de som)
    python elis.py --texto    # modo teclado (útil para testar sem microfone)
"""

import argparse
import sys
import unicodedata
from collections import deque

import cv2
import ollama

# ----------------------------------------------------------------------------
# CONFIGURAÇÕES (ajuste aqui conforme o seu hardware)
# ----------------------------------------------------------------------------
MODELO_CEREBRO = "llama3.1"        # alternativa: "qwen2.5"
MODELO_VISAO = "llava"             # modelo multimodal do Ollama
MODELO_WHISPER = "small"           # tiny | base | small | medium (maior = mais preciso e mais lento)
IDIOMA = "pt"
INDICE_CAMERA = 0
MAX_TURNOS_MEMORIA = 10            # quantos turnos (pergunta+resposta) a Elis lembra

PROMPT_SISTEMA = (
    "Você é a Elis, uma assistente pessoal que roda 100% localmente no computador "
    "do usuário. Responda sempre em português do Brasil, de forma natural, curta e "
    "objetiva (no máximo 3 frases), pois suas respostas serão faladas em voz alta. "
    "Não use markdown, listas, emojis ou símbolos especiais."
)

GATILHOS_VISAO = (
    "veja", "ve ", "olhe", "olha", "enxergue", "enxerga", "observe",
    "o que voce esta vendo", "o que tem na camera", "o que tem na minha mao",
    "o que e isso", "descreva o que", "na sua frente",
)
GATILHOS_SAIDA = ("tchau", "encerrar", "desligar", "ate logo", "sair")


def normalizar(texto: str) -> str:
    """Minúsculas e sem acentos, para facilitar a detecção de palavras-chave."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    return "".join(c for c in texto if not unicodedata.combining(c)).strip()


# ----------------------------------------------------------------------------
# OUVIDOS: SpeechRecognition (captura) + faster-whisper (transcrição local)
# ----------------------------------------------------------------------------
class Ouvidos:
    def __init__(self):
        import numpy as np
        import speech_recognition as sr
        from faster_whisper import WhisperModel

        self.np = np
        self.sr = sr
        print(f"[Ouvidos] Carregando Whisper '{MODELO_WHISPER}'...")
        self.whisper = WhisperModel(MODELO_WHISPER, device="cpu", compute_type="int8")
        self.reconhecedor = sr.Recognizer()
        self.reconhecedor.pause_threshold = 0.9
        self.microfone = sr.Microphone(sample_rate=16000)
        with self.microfone as fonte:
            print("[Ouvidos] Calibrando ruído ambiente (fique em silêncio)...")
            self.reconhecedor.adjust_for_ambient_noise(fonte, duration=1.5)

    def ouvir(self) -> str:
        with self.microfone as fonte:
            try:
                audio = self.reconhecedor.listen(fonte, timeout=10, phrase_time_limit=20)
            except self.sr.WaitTimeoutError:
                return ""
        # Converte para float32 mono 16 kHz, formato esperado pelo Whisper
        bruto = audio.get_raw_data(convert_rate=16000, convert_width=2)
        amostras = self.np.frombuffer(bruto, dtype=self.np.int16).astype(self.np.float32) / 32768.0
        segmentos, _ = self.whisper.transcribe(
            amostras, language=IDIOMA, vad_filter=True, beam_size=1
        )
        return " ".join(s.text.strip() for s in segmentos).strip()


# ----------------------------------------------------------------------------
# OLHOS: OpenCV (captura) + LLaVA (interpretação)
# ----------------------------------------------------------------------------
class Olhos:
    @staticmethod
    def capturar_frame() -> bytes | None:
        camera = cv2.VideoCapture(INDICE_CAMERA)
        if not camera.isOpened():
            return None
        try:
            # Descarta alguns frames iniciais: a câmera precisa ajustar a exposição
            for _ in range(8):
                camera.read()
            ok, frame = camera.read()
        finally:
            camera.release()
        if not ok:
            return None
        ok, jpg = cv2.imencode(".jpg", frame)
        return jpg.tobytes() if ok else None

    def descrever(self, pedido: str) -> str:
        imagem = self.capturar_frame()
        if imagem is None:
            return "Não consegui acessar a câmera."
        pergunta = (
            f"{pedido}\nResponda em português do Brasil, em no máximo 3 frases, "
            "sem markdown."
        )
        resposta = ollama.chat(
            model=MODELO_VISAO,
            messages=[{"role": "user", "content": pergunta, "images": [imagem]}],
        )
        return resposta["message"]["content"].strip()


# ----------------------------------------------------------------------------
# MEMÓRIA DE CURTO PRAZO (volátil: some quando a Elis é desligada)
# ----------------------------------------------------------------------------
class Memoria:
    def __init__(self, max_turnos: int = MAX_TURNOS_MEMORIA):
        self.historico = deque(maxlen=max_turnos * 2)

    def registrar(self, usuario: str, elis: str):
        self.historico.append({"role": "user", "content": usuario})
        self.historico.append({"role": "assistant", "content": elis})

    def mensagens(self, nova_fala: str) -> list[dict]:
        return (
            [{"role": "system", "content": PROMPT_SISTEMA}]
            + list(self.historico)
            + [{"role": "user", "content": nova_fala}]
        )


# ----------------------------------------------------------------------------
# CÉREBRO: Llama 3.1 / Qwen 2.5 via Ollama
# ----------------------------------------------------------------------------
class Cerebro:
    def pensar(self, mensagens: list[dict]) -> str:
        resposta = ollama.chat(model=MODELO_CEREBRO, messages=mensagens)
        return resposta["message"]["content"].strip()


# ----------------------------------------------------------------------------
# BOCA: pyttsx3 (TTS offline)
# ----------------------------------------------------------------------------
class Boca:
    def __init__(self, ativa: bool = True):
        self.ativa = ativa
        if not ativa:
            return
        import pyttsx3

        self.motor = pyttsx3.init()
        self.motor.setProperty("rate", 175)
        for voz in self.motor.getProperty("voices"):
            info = f"{voz.id} {voz.name} {voz.languages}".lower()
            if any(k in info for k in ("pt-br", "pt_br", "brazil", "portuguese", "pt")):
                self.motor.setProperty("voice", voz.id)
                break

    def falar(self, texto: str):
        print(f"Elis: {texto}")
        if self.ativa:
            self.motor.say(texto)
            self.motor.runAndWait()


# ----------------------------------------------------------------------------
# ELIS: orquestra o pipeline
# ----------------------------------------------------------------------------
class Elis:
    def __init__(self, modo_texto: bool = False):
        self.modo_texto = modo_texto
        self.ouvidos = None if modo_texto else Ouvidos()
        self.olhos = Olhos()
        self.cerebro = Cerebro()
        self.boca = Boca(ativa=not modo_texto)
        self.memoria = Memoria()

    def entrada(self) -> str:
        if self.modo_texto:
            return input("Você: ").strip()
        print("[Ouvindo...]")
        fala = self.ouvidos.ouvir()
        if fala:
            print(f"Você: {fala}")
        return fala

    def rotear(self, fala: str) -> str:
        """Decide entre visão (LLaVA) e conversa normal (Llama)."""
        fala_norm = normalizar(fala) + " "
        if any(g in fala_norm for g in GATILHOS_VISAO):
            print("[Roteador] Intenção visual detectada -> OpenCV + LLaVA")
            resposta = self.olhos.descrever(fala)
            # Registra na memória para a Elis lembrar o que viu
            self.memoria.registrar(f"{fala} (a Elis olhou pela câmera)", resposta)
            return resposta

        print("[Roteador] Conversa normal -> Llama")
        resposta = self.cerebro.pensar(self.memoria.mensagens(fala))
        self.memoria.registrar(fala, resposta)
        return resposta

    def executar(self):
        self.boca.falar("Olá, eu sou a Elis. Estou ouvindo.")
        while True:
            try:
                fala = self.entrada()
                if not fala:
                    continue
                if any(g in normalizar(fala) for g in GATILHOS_SAIDA):
                    self.boca.falar("Até logo!")
                    break
                self.boca.falar(self.rotear(fala))
            except KeyboardInterrupt:
                print("\nEncerrando.")
                break
            except Exception as erro:  # mantém a Elis viva diante de falhas pontuais
                print(f"[Erro] {erro}")
                self.boca.falar("Tive um problema ao processar isso. Pode repetir?")


def main():
    parser = argparse.ArgumentParser(description="Elis - assistente local multimodal")
    parser.add_argument("--texto", action="store_true", help="usa teclado em vez de voz")
    args = parser.parse_args()

    try:
        ollama.list()
    except Exception:
        sys.exit("Não consegui falar com o Ollama. Ele está rodando? (ollama serve)")

    Elis(modo_texto=args.texto).executar()


if __name__ == "__main__":
    main()
