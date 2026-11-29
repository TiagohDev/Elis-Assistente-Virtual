"""Ponto de entrada da Elis. Execute com:  python main.py"""
import queue
import threading
import time

from camera import Camera
from cerebro import Cerebro, Memoria, ProvedorOllama
from config import (CAMERA_INICIAL_LIGADA, MICROFONE_INICIAL_LIGADO, PADRAO_SAIDA,
                    PADRAO_VISAO, normalizar)
from interface import JanelaPrincipal
from voz import Boca, Ouvidos


class Assistente:
    """Orquestra os sentidos (voz, câmera), o cérebro e a janela."""

    def __init__(self):
        self.ativo = True
        self.mic_ligado = MICROFONE_INICIAL_LIGADO
        self.fila = queue.Queue()
        self.ocupada = threading.Event()   # True enquanto a Elis pensa ou fala

        self.janela = JanelaPrincipal(
            ao_enviar=lambda t: self.receber_texto(t),
            ao_alternar_mic=self.alternar_mic,
            ao_alternar_camera=self.alternar_camera,
            ao_fechar=self.encerrar,
        )
        self.camera = Camera()
        self.janela.fonte_frame = self.camera.ultimo_frame
        self.cerebro = Cerebro(ProvedorOllama(), Memoria())
        self.ouvidos = Ouvidos(status_cb=self.janela.definir_status)
        self.boca = Boca()

    # ------------------------------ controles ------------------------------
    def alternar_mic(self) -> bool:
        self.mic_ligado = not self.mic_ligado
        if not self.mic_ligado:
            self.janela.definir_estado("repouso")
        return self.mic_ligado

    def alternar_camera(self) -> bool:
        if self.camera.ligada:
            self.camera.desligar()
            return False
        if not self.camera.ligar():
            self.janela.escrever("sistema", "Não consegui abrir a câmera. Ela está em uso por outro programa?")
            return False
        return True

    def encerrar(self):
        self.ativo = False
        self.camera.desligar()
        self.janela.fechar_seguro()

    # ------------------------------ entrada de texto ------------------------------
    def receber_texto(self, texto: str):
        self.janela.escrever("voce", texto)
        self.ocupada.set()  # pausa o microfone imediatamente
        self.fila.put(texto)

    # ------------------------------ threads ------------------------------
    def _loop_voz(self):
        while self.ativo:
            if not self.mic_ligado or self.ocupada.is_set():
                time.sleep(0.2)
                continue
            self.janela.definir_estado("ouvindo")
            try:
                texto = self.ouvidos.ouvir(
                    lambda: self.ativo and self.mic_ligado and not self.ocupada.is_set())
            except Exception as erro:
                self.mic_ligado = False
                self.janela.sincronizar_botoes(False, self.camera.ligada)
                self.janela.definir_estado("repouso")
                self.janela.escrever("sistema", f"Erro no microfone, desliguei-o: {erro}")
                continue
            if texto:
                self.receber_texto(texto)

    def _loop_processamento(self):
        while self.ativo:
            try:
                texto = self.fila.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                self._tratar(texto)
            except Exception as erro:
                self.janela.escrever("sistema", f"Erro: {erro}")
            finally:
                if self.fila.empty():
                    self.ocupada.clear()
                    self.janela.definir_estado("repouso")

    # ------------------------------ roteamento ------------------------------
    def _tratar(self, texto: str):
        norm = normalizar(texto)

        if PADRAO_SAIDA.search(norm):
            self._dizer("Até logo!")
            self.encerrar()
            return

        self.janela.definir_estado("pensando")
        if PADRAO_VISAO.search(norm):
            if not self.camera.ligada:
                resposta = "A câmera está desligada. Ligue-a no botão ao lado e peça de novo."
            else:
                resposta = self.cerebro.ver(texto, self.camera.frame_jpg())
        else:
            resposta = self.cerebro.responder(texto)
        self._dizer(resposta)

    def _dizer(self, texto: str):
        self.janela.escrever("elis", texto)
        self.janela.definir_estado("falando")
        self.boca.falar(texto)

    # ------------------------------ início ------------------------------
    def iniciar(self):
        self.janela.sincronizar_botoes(self.mic_ligado, False)
        if CAMERA_INICIAL_LIGADA and self.camera.ligar():
            self.janela.sincronizar_botoes(self.mic_ligado, True)

        if self.cerebro.provedor.disponivel():
            self.janela.definir_status("Ollama conectado")
            self.janela.escrever("sistema", "Elis online. Fale ou digite para conversar.")
        else:
            self.janela.definir_status("Ollama indisponível")
            self.janela.escrever("sistema", "Não consegui falar com o Ollama. Abra o aplicativo e reinicie a Elis.")

        threading.Thread(target=self._loop_voz, daemon=True).start()
        threading.Thread(target=self._loop_processamento, daemon=True).start()
        self.janela.mainloop()


if __name__ == "__main__":
    Assistente().iniciar()
