"""Sentidos de áudio da Elis: Ouvidos (STT) e Boca (TTS), ambos locais."""
import queue
import re
import threading
import time
import urllib.request
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path

from config import (EDGE_TOM, EDGE_VELOCIDADE, EDGE_VOZ, FALA_CHARS_POR_SEGUNDO, FALA_ESPERA_MAXIMA,
                    FALA_ESTILO, FALA_TAMANHO_ESPERADO, FALA_VELOCIDADE_MINIMA, IDIOMA, KOKORO_MODELO, KOKORO_VELOCIDADE, KOKORO_VOZ, LIMIAR_VOZ_MINIMO, MODELO_WHISPER,
                    PASTA_DADOS, PROMPT_INICIAL_WHISPER, VOZ_MOTORES, VOZ_PIPER, VOZ_VELOCIDADE, WHISPER_BEAM)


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
    MINIMO_PRIMEIRA = 20    # frases muito curtas são juntadas com a seguinte (fala mais natural e com menos pausas)
    MINIMO = 30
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


def _baixar(url: str, destino: Path):
    destino.parent.mkdir(parents=True, exist_ok=True)
    temporario = destino.with_suffix(destino.suffix + ".part")
    urllib.request.urlretrieve(url, temporario)
    temporario.replace(destino)


class ControleDeFluidez:
    """Evita pausas no meio da resposta quando o modelo escreve mais devagar do que a Elis fala.

    Duas medidas: (1) desacelera um pouco a voz para acompanhar o modelo (fator_velocidade);
    (2) se mesmo assim a fala alcançaria o texto, espera juntar texto antes de começar (deve_liberar).
    """

    def __init__(self, estilo: str = FALA_ESTILO, chars_por_seg: float = FALA_CHARS_POR_SEGUNDO,
                 tamanho_esperado: int = FALA_TAMANHO_ESPERADO, espera_maxima: float = FALA_ESPERA_MAXIMA,
                 velocidade_minima: float = FALA_VELOCIDADE_MINIMA):
        self.estilo, self.chars_por_seg = estilo, chars_por_seg
        self.tamanho_esperado, self.espera_maxima = tamanho_esperado, espera_maxima
        self.velocidade_minima = velocidade_minima

    def fator_velocidade(self, chars_total: int, segundos: float) -> float:
        """1.0 = fala normal; menor que 1 = fala mais devagar para acompanhar um modelo lento."""
        if self.estilo != "fluida" or segundos < 1.0 or chars_total <= 0:
            return 1.0
        geracao = chars_total / segundos                      # caracteres por segundo do modelo
        return min(1.0, max(self.velocidade_minima, 0.95 * geracao / self.chars_por_seg))

    def deve_liberar(self, chars_prontos: int, chars_total: int, segundos: float) -> bool:
        """Já pode começar a falar? chars_prontos: caracteres em frases completas; chars_total: tudo que o
        modelo já escreveu; segundos: tempo desde o primeiro pedaço de texto."""
        if self.estilo != "fluida" or segundos >= self.espera_maxima:
            return True
        geracao = chars_total / max(segundos, 0.5)
        fala = self.chars_por_seg * self.fator_velocidade(chars_total, segundos)
        if geracao >= fala:
            return True
        return chars_prontos >= (1 - geracao / fala) * self.tamanho_esperado


class Sintetizador(ABC):
    """Contrato de um motor de voz neural."""

    nome = "?"

    @abstractmethod
    def carregar(self, status) -> None:
        """Baixa (se precisar) e carrega o modelo. Levanta exceção se não der."""

    @abstractmethod
    def sintetizar(self, texto: str, fator: float = 1.0):
        """Gera pares (áudio int16, taxa de amostragem). fator < 1 fala mais devagar."""


class SintetizadorEdge(Sintetizador):
    """Voz neural online da Microsoft (a mais natural). Precisa de internet."""

    nome = "edge"
    TAXA = 24000

    def carregar(self, status):
        import asyncio

        import edge_tts
        import miniaudio  # noqa: F401  (confere que está instalado)

        status("Conectando à voz online...")
        vozes = asyncio.run(asyncio.wait_for(edge_tts.list_voices(), 15))
        nomes = {v["ShortName"] for v in vozes}
        femininas = [v["ShortName"] for v in vozes if v["Locale"] == "pt-BR" and v["Gender"] == "Female"]
        if EDGE_VOZ in nomes:
            self._voz = EDGE_VOZ
        elif femininas:
            self._voz = femininas[0]
        else:
            raise ValueError("nenhuma voz feminina pt-BR encontrada")

    def sintetizar(self, texto, fator=1.0):
        import asyncio

        import edge_tts
        import miniaudio
        import numpy as np

        base = int(EDGE_VELOCIDADE.rstrip("%"))
        rate = f"{int(round(base + (fator - 1.0) * 100)):+d}%"

        async def baixar() -> bytes:
            mp3 = bytearray()
            comunicar = edge_tts.Communicate(texto, self._voz, rate=rate, pitch=EDGE_TOM)
            async for pedaco in comunicar.stream():
                if pedaco["type"] == "audio":
                    mp3.extend(pedaco["data"])
            return bytes(mp3)

        dados = asyncio.run(asyncio.wait_for(baixar(), 20))
        if not dados:
            raise RuntimeError("a voz online não devolveu áudio")
        som = miniaudio.decode(dados, output_format=miniaudio.SampleFormat.SIGNED16,
                               nchannels=1, sample_rate=self.TAXA)
        yield np.frombuffer(som.samples, dtype=np.int16), self.TAXA


class SintetizadorKokoro(Sintetizador):
    """Kokoro: voz neural leve com voz feminina em português do Brasil."""

    nome = "kokoro"
    URL_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
    VOZES = "voices-v1.0.bin"

    def carregar(self, status):
        from kokoro_onnx import Kokoro

        pasta = PASTA_DADOS / "vozes" / "kokoro"
        for arquivo in (KOKORO_MODELO, self.VOZES):
            destino = pasta / arquivo
            if not destino.exists() or destino.stat().st_size < 1_000_000:
                status(f"Baixando a voz ({arquivo}, só na primeira vez)...")
                _baixar(self.URL_BASE + arquivo, destino)
        status("Carregando a voz...")
        self._kokoro = Kokoro(str(pasta / KOKORO_MODELO), str(pasta / self.VOZES))
        if KOKORO_VOZ not in self._kokoro.get_voices():
            raise ValueError(f"voz {KOKORO_VOZ!r} não existe neste modelo")
        self._kokoro.create("Olá.", voice=KOKORO_VOZ, speed=KOKORO_VELOCIDADE, lang="pt-br")   # aquecimento

    def sintetizar(self, texto, fator=1.0):
        import numpy as np

        amostras, taxa = self._kokoro.create(texto, voice=KOKORO_VOZ, speed=KOKORO_VELOCIDADE * fator,
                                             lang="pt-br")
        yield (np.clip(amostras, -1.0, 1.0) * 32767).astype(np.int16), taxa


class SintetizadorPiper(Sintetizador):
    """Piper: voz neural local (as vozes em português do Brasil dele são masculinas)."""

    nome = "piper"

    def carregar(self, status):
        from piper import PiperVoice, SynthesisConfig

        pasta = PASTA_DADOS / "vozes"
        pasta.mkdir(parents=True, exist_ok=True)
        if not (pasta / f"{VOZ_PIPER}.onnx").exists() or not (pasta / f"{VOZ_PIPER}.onnx.json").exists():
            status("Baixando a voz (só na primeira vez)...")
            from piper.download_voices import download_voice

            download_voice(VOZ_PIPER, pasta)
        status("Carregando a voz...")
        self._voz = PiperVoice.load(pasta / f"{VOZ_PIPER}.onnx")
        self._configurar = SynthesisConfig

    def sintetizar(self, texto, fator=1.0):
        config = self._configurar(length_scale=VOZ_VELOCIDADE / max(fator, 0.1))
        for pedaco in self._voz.synthesize(texto, config):
            yield pedaco.audio_int16_array, pedaco.sample_rate


class Boca:
    """Fala em voz alta, frase por frase.

    Tenta os motores neurais de VOZ_MOTORES, na ordem; se nenhum funcionar, usa a voz do Windows (pyttsx3).
    Funciona em dois andares: uma thread sintetiza a próxima frase enquanto outra toca a anterior,
    então quase não há pausa entre as frases. Mede as pausas que ainda acontecerem e o motivo delas.
    """

    MOTORES = {"edge": SintetizadorEdge, "kokoro": SintetizadorKokoro, "piper": SintetizadorPiper}

    def __init__(self, status_cb=None):
        self._status = status_cb or (lambda texto: None)
        self._textos: queue.Queue = queue.Queue()
        self._audios: queue.Queue = queue.Queue(maxsize=6)
        self._pendentes = 0
        self._cond = threading.Condition()
        self.motor = "carregando"          # nome do motor em uso, quando pronto
        self._indice, self._sint, self._tocando = -1, None, False
        self._pausas: list = []            # (motivo, segundos) das pausas entre frases
        self._ultimo_fim = None            # quando terminou de tocar a frase anterior
        threading.Thread(target=self._trabalho_sintese, daemon=True).start()

    # ------------------------------ uso ------------------------------
    def enfileirar(self, texto: str, fator: float = 1.0):
        """Coloca uma frase na fila para falar, sem esperar. fator < 1 fala mais devagar."""
        texto = limpar_para_fala(texto)
        if not texto:
            return
        with self._cond:
            self._pendentes += 1
        self._textos.put((texto, time.monotonic(), fator))

    def esperar(self, tempo_maximo: float | None = 120):
        """Espera a Elis terminar de falar tudo o que está na fila."""
        with self._cond:
            self._cond.wait_for(lambda: self._pendentes == 0, timeout=tempo_maximo)

    def iniciar_resposta(self):
        """Marca o começo de uma resposta nova: zera a contagem de pausas (as pausas só valem dentro de uma resposta)."""
        with self._cond:
            self._ultimo_fim, self._pausas = None, []

    def falar(self, texto: str):
        """Fala e só volta quando termina."""
        self.iniciar_resposta()
        self.enfileirar(texto)
        self.esperar()

    def pegar_pausas(self) -> list:
        """Pausas (motivo, segundos) entre frases desde a última chamada."""
        with self._cond:
            pausas, self._pausas = self._pausas, []
        return pausas

    def _concluir(self):
        with self._cond:
            self._pendentes = max(0, self._pendentes - 1)
            self._cond.notify_all()

    # ------------------------------ motores ------------------------------
    def _proximo_sintetizador(self):
        """Carrega o próximo motor da lista que funcionar. Devolve None se não restar nenhum."""
        while self._indice + 1 < len(VOZ_MOTORES):
            self._indice += 1
            nome = VOZ_MOTORES[self._indice]
            try:
                sintetizador = self.MOTORES[nome]()
                sintetizador.carregar(self._status)
            except Exception as erro:
                print(f"[Boca] Motor {nome} indisponível: {erro}")
                continue
            self._status("Voz pronta" if nome != "edge" else "Voz online pronta")
            self.motor = nome
            if not self._tocando:
                self._tocando = True
                threading.Thread(target=self._trabalho_tocar, daemon=True).start()
            return sintetizador
        self._status("Voz neural indisponível: usando a voz do Windows")
        self.motor = "pyttsx3"
        return None

    def _trabalho_sintese(self):
        self._sint = self._proximo_sintetizador()
        while True:
            self._falar_frase(self._textos.get())

    def _falar_frase(self, item):
        """Sintetiza uma frase. Se o motor falhar, tenta de novo e depois passa para o próximo."""
        texto, t_enfileirado, fator = item
        falhas = 0
        while self._sint is not None:
            try:
                audios = list(self._sint.sintetizar(texto, fator))
            except Exception as erro:
                falhas += 1
                print(f"[Boca] {self._sint.nome} falhou ({erro})")
                if falhas >= 2:        # duas falhas seguidas: troca de motor
                    self._sint, falhas = self._proximo_sintetizador(), 0
                continue
            self._audios.put(("meta", t_enfileirado, time.monotonic()))   # para medir de onde vêm as pausas
            for audio in audios:
                self._audios.put(audio)
            self._audios.put(None)     # marca o fim da frase; quem toca é que dá a frase por concluída
            return
        try:
            self._falar_pyttsx3(texto, fator)
        except Exception as erro:
            print(f"[Boca] Falha ao falar: {erro}")
        self._concluir()

    def _registrar_pausa(self, meta):
        """Chamado quando uma frase começa a tocar: se demorou depois da anterior, anota o motivo."""
        fim = self._ultimo_fim
        if fim is None or meta is None:
            return
        espera = time.monotonic() - fim
        if espera < 0.25:
            return
        _, t_enfileirado, t_sintetizado = meta
        if t_enfileirado > fim - 0.05:
            motivo = "modelo lento"        # a frase só chegou depois que a anterior acabou
        elif t_sintetizado > fim - 0.05:
            motivo = "voz lenta"           # a frase chegou a tempo, mas a voz demorou para gerar o áudio
        else:
            motivo = "outro"
        with self._cond:
            self._pausas.append((motivo, espera))

    def _trabalho_tocar(self):
        import numpy as np
        import sounddevice as sd

        stream, taxa, meta, comecou = None, None, None, False
        while True:
            item = self._audios.get()
            try:
                if item is None:                       # fim de uma frase
                    if stream is not None:
                        stream.write(np.zeros((int(taxa * 0.12), 1), dtype=np.int16))   # respiro curto
                        latencia = getattr(stream, "latency", 0)
                        self._ultimo_fim = time.monotonic() + (latencia if isinstance(latencia, (int, float)) else 0)
                    meta, comecou = None, False
                    self._concluir()
                    continue
                if isinstance(item[0], str):           # ("meta", quando entrou na fila, quando ficou pronta)
                    meta = item
                    continue
                audio, taxa_item = item
                if stream is None or taxa_item != taxa:
                    if stream is not None:
                        stream.stop()
                        stream.close()
                    taxa = taxa_item
                    stream = sd.OutputStream(samplerate=taxa, channels=1, dtype="int16")
                    stream.start()
                if not comecou:
                    comecou = True
                    self._registrar_pausa(meta)
                stream.write(np.asarray(audio, dtype=np.int16).reshape(-1, 1))
            except Exception as erro:
                print(f"[Boca] Falha ao tocar: {erro}")
                if item is None:
                    self._concluir()

    @staticmethod
    def _falar_pyttsx3(texto: str, fator: float = 1.0):
        import pyttsx3

        motor = pyttsx3.init()                  # motor novo a cada frase: mais estável em threads
        motor.setProperty("rate", int(175 * fator))
        for voz in motor.getProperty("voices"):
            info = f"{voz.id} {voz.name}".lower()
            if any(k in info for k in ("portug", "brazil", "pt-br", "maria")):
                motor.setProperty("voice", voz.id)
                break
        motor.say(texto)
        motor.runAndWait()
        motor.stop()
