"""Reconhecimento facial local da Elis.

Detecção: YuNet. Reconhecimento: SFace. Ambos rodam via OpenCV, no próprio computador.
Os rostos ficam em dados/ (banco SQLite + fotos). Nada é enviado para fora.
"""
import re
import sqlite3
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from config import LIMIAR_FACE, PASTA_DADOS

URL_YUNET = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
URL_SFACE = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
             "face_recognition_sface/face_recognition_sface_2021dec.onnx")


@dataclass(frozen=True)
class Pessoa:
    id: int
    nome: str
    dono: bool


@dataclass
class PedidoCadastro:
    """Rosto desconhecido capturado, esperando a pessoa dizer o nome."""
    vetores: list
    foto: bytes | None
    dono: bool
    criado: float = field(default_factory=time.time)


class BancoPessoas:
    """Guarda pessoas conhecidas (nome, se é o dono, foto e vetores do rosto) em SQLite."""

    def __init__(self, pasta: Path | str = PASTA_DADOS):
        self._pasta = Path(pasta)
        (self._pasta / "rostos").mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.recuperado_de: Path | None = None   # preenchido se o banco estava corrompido
        caminho = self._pasta / "pessoas.db"
        try:
            self._con = self._abrir(caminho)
        except sqlite3.DatabaseError:
            # Arquivo inválido: guarda uma cópia com outro nome e começa um banco novo
            backup = caminho.with_name(f"pessoas_corrompido_{time.strftime('%Y%m%d_%H%M%S')}.db")
            caminho.replace(backup)
            self.recuperado_de = backup
            self._con = self._abrir(caminho)
        self._cache: list[tuple[Pessoa, np.ndarray]] = []
        self._recarregar()

    ESQUEMA = """
        CREATE TABLE IF NOT EXISTS pessoas(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nome TEXT NOT NULL,
            dono INTEGER NOT NULL DEFAULT 0,
            foto TEXT,
            criado_em TEXT DEFAULT CURRENT_TIMESTAMP);
        CREATE TABLE IF NOT EXISTS vetores(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            pessoa_id INTEGER NOT NULL REFERENCES pessoas(id) ON DELETE CASCADE,
            vetor BLOB NOT NULL);
    """

    @classmethod
    def _abrir(cls, caminho: Path) -> sqlite3.Connection:
        con = sqlite3.connect(caminho, check_same_thread=False)
        try:
            con.execute("PRAGMA foreign_keys=ON")
            con.executescript(cls.ESQUEMA)
        except sqlite3.DatabaseError:
            con.close()   # libera o arquivo (no Windows, senão não dá para renomear)
            raise
        return con

    def _recarregar(self):
        linhas = self._con.execute(
            "SELECT p.id, p.nome, p.dono, v.vetor FROM vetores v JOIN pessoas p ON p.id = v.pessoa_id"
        ).fetchall()
        self._cache = [(Pessoa(i, n, bool(d)), np.frombuffer(b, dtype=np.float32).copy())
                       for i, n, d, b in linhas]

    def vetores(self) -> list[tuple[Pessoa, np.ndarray]]:
        with self._lock:
            return list(self._cache)

    def tem_dono(self) -> bool:
        with self._lock:
            return self._con.execute("SELECT 1 FROM pessoas WHERE dono = 1 LIMIT 1").fetchone() is not None

    def cadastrar(self, nome: str, dono: bool, vetores: list, foto: bytes | None = None) -> Pessoa:
        with self._lock:
            pid = self._con.execute("INSERT INTO pessoas(nome, dono) VALUES(?, ?)",
                                    (nome, int(dono))).lastrowid
            for v in vetores:
                self._con.execute("INSERT INTO vetores(pessoa_id, vetor) VALUES(?, ?)",
                                  (pid, np.asarray(v, dtype=np.float32).flatten().tobytes()))
            if foto:
                caminho = self._pasta / "rostos" / f"{pid}.jpg"
                caminho.write_bytes(foto)
                self._con.execute("UPDATE pessoas SET foto = ? WHERE id = ?", (str(caminho), pid))
            self._con.commit()
            self._recarregar()
            return Pessoa(pid, nome, dono)

    def renomear(self, pessoa_id: int, novo_nome: str) -> Pessoa:
        with self._lock:
            linha = self._con.execute("SELECT dono FROM pessoas WHERE id = ?", (pessoa_id,)).fetchone()
            if linha is None:
                raise ValueError("pessoa não encontrada")
            self._con.execute("UPDATE pessoas SET nome = ? WHERE id = ?", (novo_nome, pessoa_id))
            self._con.commit()
            self._recarregar()
            return Pessoa(pessoa_id, novo_nome, bool(linha[0]))

    def remover(self, pessoa_id: int):
        with self._lock:
            linha = self._con.execute("SELECT foto FROM pessoas WHERE id = ?", (pessoa_id,)).fetchone()
            self._con.execute("DELETE FROM pessoas WHERE id = ?", (pessoa_id,))
            self._con.commit()
            if linha and linha[0]:
                Path(linha[0]).unlink(missing_ok=True)
            self._recarregar()


class ReconhecedorFacial:
    """Detecta rostos (YuNet) e os transforma em vetores de 128 números (SFace)."""

    def __init__(self, banco: BancoPessoas, status_cb=None):
        self._banco = banco
        self._status = status_cb or (lambda texto: None)
        self._detector = None
        self._reconhecedor = None

    def preparar(self):
        """Baixa os modelos na primeira vez (precisa de internet) e os carrega."""
        pasta = PASTA_DADOS / "modelos"
        pasta.mkdir(parents=True, exist_ok=True)
        arquivos = {"yunet.onnx": URL_YUNET, "sface.onnx": URL_SFACE}
        for nome, url in arquivos.items():
            destino = pasta / nome
            if destino.exists() and destino.stat().st_size > 100_000:
                continue
            self._status(f"Baixando modelo facial {nome} (só na primeira vez)...")
            try:
                temporario = destino.with_suffix(".part")
                urllib.request.urlretrieve(url, temporario)
                temporario.replace(destino)
            except Exception as erro:
                raise RuntimeError(
                    f"Não consegui baixar {nome} ({erro}). Baixe manualmente em:\n"
                    f"{URL_YUNET}\n{URL_SFACE}\n"
                    f"e salve como yunet.onnx e sface.onnx na pasta {pasta}") from erro
        self._detector = cv2.FaceDetectorYN.create(str(pasta / "yunet.onnx"), "", (320, 320), 0.85, 0.3, 5000)
        self._reconhecedor = cv2.FaceRecognizerSF.create(str(pasta / "sface.onnx"), "")

    def detectar(self, frame):
        """Devolve o maior rosto do quadro (ou None)."""
        altura, largura = frame.shape[:2]
        self._detector.setInputSize((largura, altura))
        _, rostos = self._detector.detect(frame)
        if rostos is None or len(rostos) == 0:
            return None
        return rostos[int(np.argmax(rostos[:, 2] * rostos[:, 3]))]

    def vetor(self, frame, rosto) -> np.ndarray:
        alinhado = self._reconhecedor.alignCrop(frame, rosto)
        return self._reconhecedor.feature(alinhado).flatten()

    def identificar(self, vetor) -> tuple[Pessoa | None, float]:
        """Compara o vetor com todos os cadastrados (similaridade do cosseno)."""
        v = np.asarray(vetor, dtype=np.float32).flatten()
        melhor, melhor_score = None, -1.0
        for pessoa, ref in self._banco.vetores():
            score = float(np.dot(v, ref) / (np.linalg.norm(v) * np.linalg.norm(ref) + 1e-9))
            if score > melhor_score:
                melhor, melhor_score = pessoa, score
        return (melhor if melhor_score >= LIMIAR_FACE else None), melhor_score

    @staticmethod
    def recortar_rosto(frame, rosto) -> bytes | None:
        x, y, w, h = (int(v) for v in rosto[:4])
        margem = int(0.25 * max(w, h))
        recorte = frame[max(0, y - margem): y + h + margem, max(0, x - margem): x + w + margem]
        ok, jpg = cv2.imencode(".jpg", recorte)
        return jpg.tobytes() if ok else None


def extrair_nome(texto: str) -> str | None:
    """Tira o nome de frases como 'meu nome é Ana' ou só 'Ana'. None se não parecer um nome."""
    limpo = re.sub(r"[.,!?;:]", " ", texto).strip()
    padrao = (r"(?:meu nome (?:e|é)|me chamo|pode me chamar de|eu sou|sou)\s+(?:o |a )?"
              r"([^\W\d_]+(?:\s+[^\W\d_]+){0,2})")
    achou = re.search(padrao, limpo, re.IGNORECASE)
    nome = achou.group(1) if achou else limpo
    palavras = nome.split()
    if not 1 <= len(palavras) <= 3:
        return None
    return " ".join(p.capitalize() for p in palavras)
