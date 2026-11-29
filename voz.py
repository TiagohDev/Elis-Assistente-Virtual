"""Sentidos de áudio da Elis: Ouvidos (STT) e Boca (TTS), ambos locais."""
import time
from collections import deque

from config import IDIOMA, LIMIAR_VOZ_MINIMO, MODELO_WHISPER, PROMPT_INICIAL_WHISPER, WHISPER_BEAM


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


class Boca:
    """Síntese de voz offline com pyttsx3 (motor novo a cada fala: mais estável em threads)."""

    def falar(self, texto: str):
        try:
            import pyttsx3

            motor = pyttsx3.init()
            motor.setProperty("rate", 175)
            for voz in motor.getProperty("voices"):
                info = f"{voz.id} {voz.name}".lower()
                if any(k in info for k in ("portug", "brazil", "pt-br", "maria")):
                    motor.setProperty("voice", voz.id)
                    break
            motor.say(texto)
            motor.runAndWait()
            motor.stop()
        except Exception as erro:
            print(f"[Boca] Falha ao falar: {erro}")
