"""Cérebro da Elis: provedores de IA (trocáveis), memória de curto prazo e fachada."""
from abc import ABC, abstractmethod
from collections import deque

import ollama

from config import MODELO_CEREBRO, MODELO_VISAO, MAX_TURNOS_MEMORIA, PROMPT_SISTEMA


class ProvedorIA(ABC):
    """Contrato que qualquer motor de IA (Ollama, Gemini...) precisa cumprir."""

    @abstractmethod
    def conversar(self, mensagens: list[dict]) -> str: ...

    @abstractmethod
    def descrever_imagem(self, jpg: bytes, pedido: str) -> str: ...

    @abstractmethod
    def disponivel(self) -> bool: ...


class ProvedorOllama(ProvedorIA):
    """Motor local: Llama 3.1 para conversa e LLaVA para visão."""

    def conversar(self, mensagens: list[dict]) -> str:
        resposta = ollama.chat(model=MODELO_CEREBRO, messages=mensagens)
        return resposta["message"]["content"].strip()

    def descrever_imagem(self, jpg: bytes, pedido: str) -> str:
        pergunta = f"{pedido}\nResponda em português do Brasil, em no máximo 3 frases, sem markdown."
        resposta = ollama.chat(
            model=MODELO_VISAO,
            messages=[{"role": "user", "content": pergunta, "images": [jpg]}],
        )
        return resposta["message"]["content"].strip()

    def disponivel(self) -> bool:
        try:
            ollama.list()
            return True
        except Exception:
            return False


class Memoria:
    """Memória volátil: guarda só as últimas trocas, some ao desligar."""

    def __init__(self, max_turnos: int = MAX_TURNOS_MEMORIA):
        self._historico = deque(maxlen=max_turnos * 2)
        self.usuario: str | None = None   # nome de quem está na frente da câmera

    def registrar(self, usuario: str, elis: str):
        self._historico.append({"role": "user", "content": usuario})
        self._historico.append({"role": "assistant", "content": elis})

    def montar(self, nova_fala: str) -> list[dict]:
        sistema = PROMPT_SISTEMA
        if self.usuario:
            sistema += f" O usuário com quem você fala agora se chama {self.usuario}."
        return (
            [{"role": "system", "content": sistema}]
            + list(self._historico)
            + [{"role": "user", "content": nova_fala}]
        )


class Cerebro:
    """Fachada: junta provedor + memória. O resto do sistema só fala com esta classe."""

    def __init__(self, provedor: ProvedorIA, memoria: Memoria):
        self.provedor = provedor
        self.memoria = memoria

    def responder(self, texto: str) -> str:
        resposta = self.provedor.conversar(self.memoria.montar(texto))
        self.memoria.registrar(texto, resposta)
        return resposta

    def ver(self, texto: str, jpg: bytes) -> str:
        resposta = self.provedor.descrever_imagem(jpg, texto)
        self.memoria.registrar(f"{texto} (a Elis olhou pela câmera)", resposta)
        return resposta
