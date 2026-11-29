"""Olhos da Elis: webcam em thread própria, sempre guardando o último frame."""
import threading
import time

import cv2

from config import INDICE_CAMERA


class Camera:
    def __init__(self, indice: int = INDICE_CAMERA):
        self.indice = indice
        self._cap = None
        self._frame = None
        self._lock = threading.Lock()
        self._rodando = False

    @property
    def ligada(self) -> bool:
        return self._rodando

    def ligar(self) -> bool:
        if self._rodando:
            return True
        cap = cv2.VideoCapture(self.indice, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            return False
        self._cap = cap
        self._rodando = True
        threading.Thread(target=self._ler, daemon=True).start()
        return True

    def desligar(self):
        self._rodando = False

    def _ler(self):
        while self._rodando:
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
            else:
                time.sleep(0.05)
        self._cap.release()
        with self._lock:
            self._frame = None

    def ultimo_frame(self):
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def frame_jpg(self) -> bytes | None:
        frame = self.ultimo_frame()
        if frame is None:
            return None
        ok, jpg = cv2.imencode(".jpg", frame)
        return jpg.tobytes() if ok else None
