"""Sentidos de áudio da Elis: Ouvidos (STT) e Boca (TTS), ambos locais."""
import queue
import re
import threading
import time
from collections import deque

from config import (IDIOMA, LIMIAR_VOZ_MINIMO, MODELO_WHISPER, PASTA_DADOS, PROMPT_INICIAL_WHISPER,
                    VOZ_PIPER, VOZ_VELOCIDADE, WHISPER_BEAM)


class Ouvidos:
    """Capta o microfone com sounddevice e transcreve com faster-whisper."""

    TAXA = 16000
    BLOCO = 1600            # 0,1 s por bloco
    SILENCIO_FINAL = 9      # ~0,9 s de silêncio encerra a frase
    ESPERA_MAXIMA = 100     # ~10 s sem fala -> desiste e tenta de novo
    FRASE_MAXIMA = 200      # ~20 s

    def __init__(self, status_cb=None):
        self.ultimo_stt: float | None = None   # segundos gastos na última transcrição
        self._modelo = None
        self._status = status_cb or (lambda texto: None)

    def _carregar_modelo(self):
        if self._modelo is None:
            from faster_whisper import WhisperModel

            self._status("Carregando Whisper (só na primeira vez)...")
            self._modelo = WhisperModel(MODELO_WHISPER, device="cpu", compute_type="int8")
            self._status("Pronta")

    def ouvir(self, deve_continuar) -> str:
        """Escuta uma frase. Retorna '' se não houve fala ou se foi interrompida."""
        import numpy as np
        import sounddevice as sd

        self._carregar_modelo()
        gravado, anterior = [], deque(maxlen=3)
        falando, silencio, espera = False, 0, 0

        with sd.InputStream(samplerate=self.TAXA, channels=1, dtype="int16",
                            blocksize=self.BLOCO) as fluxo:
            ruido = [self._nivel(fluxo.read(self.BLOCO)[0], np) for _ in range(5)]
            limiar = max(LIMIAR_VOZ_MINIMO, 2.5 * (sum(ruido) / len(ruido)))

            while True:
                if not deve_continuar():
                    return ""
                bloco, _ = fluxo.read(self.BLOCO)
                alto = self._nivel(bloco, np) > limiar
                if alto:
                    if not falando:
                        gravado.extend(anterior)
                    falando, silencio = True, 0
                    gravado.append(bloco.copy())
                elif falando:
                    gravado.append(bloco.copy())
                    silencio += 1
                    if silencio >= self.SILENCIO_FINAL:
                        break
                else:
                    anterior.append(bloco.copy())
                    espera += 1
                    if espera > self.ESPERA_MAXIMA:
                        return ""
                if len(gravado) > self.FRASE_MAXIMA:
                    break

        audio = np.concatenate(gravado).flatten().astype(np.float32) / 32768.0
        inicio = time.perf_counter()
        segmentos, _ = self._modelo.transcribe(
            audio, language=IDIOMA, vad_filter=True, beam_size=WHISPER_BEAM,
            initial_prompt=PROMPT_INICIAL_WHISPER or None, temperature=0.0)
        texto = " ".join(s.text.strip() for s in segmentos).strip()   # o gerador só roda aqui
        self.ultimo_stt = time.perf_counter() - inicio
        return texto

    @staticmethod
    def _nivel(bloco, np) -> float:
        return float(np.sqrt(np.mean(bloco.astype(np.float32) ** 2)))


def limpar_para_fala(texto: str) -> str:
    """Tira o que não deve ser lido em voz alta: links, marcações de markdown e emojis."""
    texto = re.sub(r"https?://\S+", "", texto)
    texto = re.sub(r"[\U00010000-\U0010ffff\u2600-\u27bf]", "", texto)
    texto = re.sub(r"[*_`#>~|]+", "", texto)
    return re.sub(r"\s+", " ", texto).strip()


class SeparadorFrases:
    """Recebe o texto aos pedaços e devolve frases inteiras, prontas para falar."""

    FIM = re.compile(r"(?<=[.!?…])\s+|\n+")
    ABREVIACOES = ("dr.", "dra.", "sr.", "sra.", "prof.", "ex.")
    MINIMO_PRIMEIRA = 8     # a primeira frase pode ser curta: assim a Elis começa a falar mais cedo
    MINIMO = 18             # as demais: frases muito curtas são juntadas com a seguinte
    LIMITE = 110            # sem pontuação por tanto tempo: corta na última vírgula

    def __init__(self):
        self._buf = ""
        self._primeira = True

    def alimentar(self, pedaco: str) -> list[str]:
        self._buf += pedaco
        frases, achou = [], True
        while achou:
            achou = False
            minimo = self.MINIMO_PRIMEIRA if self._primeira else self.MINIMO
            for m in self.FIM.finditer(self._buf):
                frase = self._buf[:m.start()].strip()
                if len(frase) < minimo or frase.lower().endswith(self.ABREVIACOES):
                    continue
                frases.append(frase)
                self._buf, self._primeira, achou = self._buf[m.end():], False, True
                break
        if len(self._buf) > self.LIMITE:
            corte = max(self._buf.rfind(", "), self._buf.rfind("; "), self._buf.rfind(": "))
            if corte >= 40:
                frases.append(self._buf[:corte + 1].strip())
                self._buf, self._primeira = self._buf[corte + 2:], False
        return frases

    def resto(self) -> str:
        """O que sobrou no fim do texto (a última frase, que não tem espaço depois)."""
        resto, self._buf = self._buf.strip(), ""
        return resto


class Boca:
    """Fala em voz alta, frase por frase.

    Usa o Piper (voz neural local). Se ele não estiver disponível, usa a voz do Windows (pyttsx3).
    Funciona em dois andares: uma thread sintetiza a próxima frase enquanto outra toca a anterior,
    então quase não há pausa entre as frases.
    """

    def __init__(self, status_cb=None):
        self._status = status_cb or (lambda texto: None)
        self._textos: queue.Queue = queue.Queue()
        self._audios: queue.Queue = queue.Queue(maxsize=6)
        self._pendentes = 0
        self._cond = threading.Condition()
        self.motor = "carregando"          # "piper" ou "pyttsx3", quando pronto
        threading.Thread(target=self._trabalho_sintese, daemon=True).start()

    # ------------------------------ uso ------------------------------
    def enfileirar(self, texto: str):
        """Coloca uma frase na fila para falar, sem esperar."""
        texto = limpar_para_fala(texto)
        if not texto:
            return
        with self._cond:
            self._pendentes += 1
        self._textos.put(texto)

    def esperar(self, tempo_maximo: float | None = 120):
        """Espera a Elis terminar de falar tudo o que está na fila."""
        with self._cond:
            self._cond.wait_for(lambda: self._pendentes == 0, timeout=tempo_maximo)

    def falar(self, texto: str):
        """Fala e só volta quando termina."""
        self.enfileirar(texto)
        self.esperar()

    def _concluir(self):
        with self._cond:
            self._pendentes = max(0, self._pendentes - 1)
            self._cond.notify_all()

    # ------------------------------ motores ------------------------------
    def _carregar_piper(self):
        try:
            from piper import PiperVoice

            pasta = PASTA_DADOS / "vozes"
            pasta.mkdir(parents=True, exist_ok=True)
            if not (pasta / f"{VOZ_PIPER}.onnx").exists() or not (pasta / f"{VOZ_PIPER}.onnx.json").exists():
                self._status("Baixando a voz (só na primeira vez)...")
                from piper.download_voices import download_voice

                download_voice(VOZ_PIPER, pasta)
            self._status("Carregando a voz...")
            voz = PiperVoice.load(pasta / f"{VOZ_PIPER}.onnx")
            self._status("Voz pronta")
            return voz
        except Exception as erro:
            self._status("Voz neural indisponível: usando a voz do Windows")
            print(f"[Boca] Piper indisponível: {erro}")
            return None

    def _trabalho_sintese(self):
        voz = self._carregar_piper()
        config = None
        if voz is not None:
            from piper import SynthesisConfig

            config = SynthesisConfig(length_scale=VOZ_VELOCIDADE)
            self.motor = "piper"
            threading.Thread(target=self._trabalho_tocar, daemon=True).start()
        else:
            self.motor = "pyttsx3"
        while True:
            texto = self._textos.get()
            try:
                if voz is not None:
                    for pedaco in voz.synthesize(texto, config):
                        self._audios.put((pedaco.audio_int16_array, pedaco.sample_rate))
                    self._audios.put(None)            # marca o fim da frase
                else:
                    self._falar_pyttsx3(texto)
                    self._concluir()
            except Exception as erro:
                print(f"[Boca] Falha ao sintetizar: {erro}")
                if voz is not None:
                    self._audios.put(None)
                else:
                    self._concluir()

    def _trabalho_tocar(self):
        import numpy as np
        import sounddevice as sd

        stream, taxa = None, None
        while True:
            item = self._audios.get()
            try:
                if item is None:                       # fim de uma frase
                    if stream is not None:
                        stream.write(np.zeros((int(taxa * 0.12), 1), dtype=np.int16))   # respiro curto
                    self._concluir()
                    continue
                audio, taxa_item = item
                if stream is None or taxa_item != taxa:
                    if stream is not None:
                        stream.stop()
                        stream.close()
                    taxa = taxa_item
                    stream = sd.OutputStream(samplerate=taxa, channels=1, dtype="int16")
                    stream.start()
                stream.write(np.asarray(audio, dtype=np.int16).reshape(-1, 1))
            except Exception as erro:
                print(f"[Boca] Falha ao tocar: {erro}")
                if item is None:
                    self._concluir()

    @staticmethod
    def _falar_pyttsx3(texto: str):
        import pyttsx3

        motor = pyttsx3.init()                  # motor novo a cada frase: mais estável em threads
        motor.setProperty("rate", 175)
        for voz in motor.getProperty("voices"):
            info = f"{voz.id} {voz.name}".lower()
            if any(k in info for k in ("portug", "brazil", "pt-br", "maria")):
                motor.setProperty("voice", voz.id)
                break
        motor.say(texto)
        motor.runAndWait()
        motor.stop()
