"""Interface gráfica da Elis (Tkinter): reator animado, CPU/memória, botões e chat."""
import base64
import math
import queue
import tkinter as tk
from tkinter import ttk

import cv2
import psutil

from config import COR_DESTAQUE, COR_FUNDO, COR_PAINEL, COR_TEXTO


def _mistura(cor: str, alfa: float, fundo: str = COR_FUNDO) -> str:
    """Mistura uma cor com o fundo (simula transparência/brilho no Canvas)."""
    c = [int(cor[i:i + 2], 16) for i in (1, 3, 5)]
    f = [int(fundo[i:i + 2], 16) for i in (1, 3, 5)]
    return "#%02x%02x%02x" % tuple(int(f[i] + (c[i] - f[i]) * alfa) for i in range(3))


class MonitorSistema:
    """Lê o uso de CPU e memória do computador."""

    def __init__(self):
        psutil.cpu_percent(None)  # a primeira leitura sempre vem zerada

    def ler(self) -> tuple[float, float]:
        return psutil.cpu_percent(None), psutil.virtual_memory().percent


class ReatorJarvis(tk.Canvas):
    """Símbolo animado estilo JARVIS. A cor e a velocidade mudam conforme o estado."""

    CORES = {"repouso": "#00d4ff", "ouvindo": "#3dff9a", "pensando": "#ffb020", "falando": "#ff4fd8"}
    VELOCIDADES = {"repouso": 1.0, "ouvindo": 1.6, "pensando": 4.0, "falando": 2.4}

    def __init__(self, mestre, tamanho: int = 250):
        super().__init__(mestre, width=tamanho, height=tamanho, bg=COR_FUNDO, highlightthickness=0)
        self.tamanho = tamanho
        self.estado = "repouso"
        self._fase = 0.0
        self._animar()

    def definir_estado(self, estado: str):
        self.estado = estado if estado in self.CORES else "repouso"

    def _animar(self):
        self.delete("all")
        c = self.tamanho / 2
        cor = self.CORES[self.estado]
        self._fase += self.VELOCIDADES[self.estado]
        pulso = 0.5 + 0.5 * math.sin(math.radians(self._fase * 3))

        # Anel externo: três arcos girando
        r = c - 8
        for i in range(3):
            self.create_arc(c - r, c - r, c + r, c + r, start=self._fase + i * 120,
                            extent=80, style="arc", outline=cor, width=4)
        # Anel médio: quatro arcos girando ao contrário
        r2 = r - 24
        for i in range(4):
            self.create_arc(c - r2, c - r2, c + r2, c + r2, start=-self._fase * 1.5 + i * 90,
                            extent=50, style="arc", outline=_mistura(cor, 0.7), width=3)
        # Régua de marcações
        r3 = r2 - 18
        for i in range(36):
            ang = math.radians(i * 10 + self._fase * 0.5)
            comp = 10 if i % 3 == 0 else 5
            self.create_line(c + r3 * math.cos(ang), c + r3 * math.sin(ang),
                             c + (r3 - comp) * math.cos(ang), c + (r3 - comp) * math.sin(ang),
                             fill=_mistura(cor, 0.55), width=2)
        # Anel interno fixo
        r4 = r3 - 22
        self.create_oval(c - r4, c - r4, c + r4, c + r4, outline=_mistura(cor, 0.4), width=2)
        # Núcleo pulsante
        for raio, alfa in ((44, 0.12), (34, 0.25), (25, 0.5)):
            rr = raio + 6 * pulso
            self.create_oval(c - rr, c - rr, c + rr, c + rr, fill=_mistura(cor, alfa), outline="")
        self.create_oval(c - 17, c - 17, c + 17, c + 17, fill=cor, outline="")
        self.create_text(c, c, text="ELIS", fill=COR_FUNDO, font=("Consolas", 8, "bold"))

        self.after(33, self._animar)


class JanelaPrincipal(tk.Tk):
    """Janela principal. Todos os métodos públicos podem ser chamados de outras threads."""

    ESTADOS = {"repouso": "EM ESPERA", "ouvindo": "OUVINDO", "pensando": "PENSANDO", "falando": "FALANDO"}

    def __init__(self, ao_enviar, ao_alternar_mic, ao_alternar_camera, ao_fechar):
        super().__init__()
        self.title("ELIS - Assistente Pessoal")
        self.geometry("1040x720")
        self.minsize(900, 680)
        self.configure(bg=COR_FUNDO)

        self._ao_enviar = ao_enviar
        self._ao_alternar_mic = ao_alternar_mic
        self._ao_alternar_camera = ao_alternar_camera
        self._ao_fechar = ao_fechar
        self.fonte_frame = None               # função que devolve o último frame da câmera
        self._fila_ui = queue.Queue()
        self._monitor = MonitorSistema()
        self._imagem_preview = None

        self._montar()
        self.protocol("WM_DELETE_WINDOW", ao_fechar)
        self._drenar_fila()
        self._atualizar_monitor()
        self._atualizar_preview()

    # --------------------------- construção da tela ---------------------------
    def _montar(self):
        esquerda = tk.Frame(self, bg=COR_FUNDO, width=300)
        esquerda.pack(side="left", fill="y", padx=14, pady=10)
        direita = tk.Frame(self, bg=COR_FUNDO)
        direita.pack(side="left", fill="both", expand=True, padx=(0, 14), pady=14)

        tk.Label(esquerda, text="E L I S", bg=COR_FUNDO, fg=COR_DESTAQUE,
                 font=("Consolas", 20, "bold")).pack()
        self.reator = ReatorJarvis(esquerda)
        self.reator.pack(pady=2)
        self.lbl_estado = tk.Label(esquerda, text="EM ESPERA", bg=COR_FUNDO, fg=COR_DESTAQUE,
                                   font=("Consolas", 11, "bold"))
        self.lbl_estado.pack()
        self.lbl_status = tk.Label(esquerda, text="Iniciando...", bg=COR_FUNDO, fg="#6f8ca3",
                                   font=("Consolas", 9), wraplength=270)
        self.lbl_status.pack()
        self.lbl_pessoa = tk.Label(esquerda, text="USUÁRIO: NINGUÉM NA CÂMERA", bg=COR_FUNDO,
                                   fg="#8a94a6", font=("Consolas", 10, "bold"), wraplength=270)
        self.lbl_pessoa.pack(pady=(2, 6))

        estilo = ttk.Style(self)
        estilo.theme_use("clam")
        estilo.configure("Elis.Horizontal.TProgressbar", troughcolor=COR_PAINEL,
                         background=COR_DESTAQUE, bordercolor=COR_PAINEL,
                         lightcolor=COR_DESTAQUE, darkcolor=COR_DESTAQUE)
        self.lbl_cpu, self.barra_cpu = self._criar_barra(esquerda, "CPU")
        self.lbl_mem, self.barra_mem = self._criar_barra(esquerda, "MEMÓRIA")

        botoes = tk.Frame(esquerda, bg=COR_FUNDO)
        botoes.pack(fill="x", pady=8)
        self.btn_mic = tk.Button(botoes, command=self._clicar_mic, relief="flat", bd=0,
                                 font=("Consolas", 10, "bold"), cursor="hand2")
        self.btn_mic.pack(fill="x", pady=2, ipady=4)
        self.btn_cam = tk.Button(botoes, command=self._clicar_camera, relief="flat", bd=0,
                                 font=("Consolas", 10, "bold"), cursor="hand2")
        self.btn_cam.pack(fill="x", pady=2, ipady=4)
        tk.Button(botoes, text="DESLIGAR ELIS", command=self._ao_fechar, relief="flat", bd=0,
                  bg="#3a1018", fg="#ff7a8a",
                  font=("Consolas", 10, "bold"), cursor="hand2").pack(fill="x", pady=2, ipady=4)

        quadro = tk.Frame(esquerda, bg=COR_PAINEL, width=200, height=150)
        quadro.pack(pady=4)
        quadro.pack_propagate(False)
        self.lbl_cam = tk.Label(quadro, text="CÂMERA DESLIGADA", bg=COR_PAINEL, fg="#6f8ca3",
                                font=("Consolas", 9))
        self.lbl_cam.pack(fill="both", expand=True)

        # Chat
        tk.Label(direita, text="CONVERSA", bg=COR_FUNDO, fg=COR_DESTAQUE,
                 font=("Consolas", 11, "bold"), anchor="w").pack(fill="x")
        area = tk.Frame(direita, bg=COR_PAINEL)
        area.pack(fill="both", expand=True, pady=(4, 8))
        barra = tk.Scrollbar(area)
        barra.pack(side="right", fill="y")
        self.chat = tk.Text(area, bg=COR_PAINEL, fg=COR_TEXTO, font=("Segoe UI", 11), wrap="word",
                            relief="flat", padx=10, pady=8, state="disabled", yscrollcommand=barra.set)
        self.chat.pack(side="left", fill="both", expand=True)
        barra.config(command=self.chat.yview)
        self.chat.tag_config("voce", foreground="#9bd6ff")
        self.chat.tag_config("elis", foreground="#7dffc0")
        self.chat.tag_config("sistema", foreground="#ffb020", font=("Segoe UI", 10, "italic"))
        self.chat.tag_config("nome", font=("Segoe UI", 9, "bold"))

        entrada = tk.Frame(direita, bg=COR_FUNDO)
        entrada.pack(fill="x")
        self.campo = tk.Entry(entrada, bg=COR_PAINEL, fg=COR_TEXTO, insertbackground=COR_DESTAQUE,
                              relief="flat", font=("Segoe UI", 12))
        self.campo.pack(side="left", fill="x", expand=True, ipady=8, padx=(0, 8))
        self.campo.bind("<Return>", lambda _e: self._enviar())
        self.campo.focus_set()
        tk.Button(entrada, text="ENVIAR", command=self._enviar, relief="flat", bd=0, bg=COR_DESTAQUE,
                  fg=COR_FUNDO, font=("Consolas", 10, "bold"), cursor="hand2").pack(side="left", ipadx=14, ipady=7)

        self._pintar(self.btn_mic, "MICROFONE", False)
        self._pintar(self.btn_cam, "CÂMERA", False)

    def _criar_barra(self, pai, nome):
        quadro = tk.Frame(pai, bg=COR_FUNDO)
        quadro.pack(fill="x", pady=2)
        rotulo = tk.Label(quadro, text=f"{nome}: 0%", bg=COR_FUNDO, fg=COR_TEXTO,
                          font=("Consolas", 10), anchor="w")
        rotulo.pack(fill="x")
        barra = ttk.Progressbar(quadro, style="Elis.Horizontal.TProgressbar", maximum=100, length=270)
        barra.pack(fill="x")
        return rotulo, barra

    @staticmethod
    def _pintar(botao, nome, ligado):
        botao.config(text=f"{nome}: {'LIGADO' if ligado else 'DESLIGADO'}",
                     bg="#0f3d2a" if ligado else "#2a2f3a",
                     fg="#3dff9a" if ligado else "#8a94a6")

    # --------------------------- ações dos botões ---------------------------
    def _enviar(self):
        texto = self.campo.get().strip()
        if texto:
            self.campo.delete(0, "end")
            self._ao_enviar(texto)

    def _clicar_mic(self):
        self._pintar(self.btn_mic, "MICROFONE", self._ao_alternar_mic())

    def _clicar_camera(self):
        self._pintar(self.btn_cam, "CÂMERA", self._ao_alternar_camera())

    # --------------------------- API segura para outras threads ---------------------------
    def escrever(self, remetente: str, texto: str):
        self._fila_ui.put(lambda: self._inserir(remetente, texto))

    def definir_estado(self, estado: str):
        self._fila_ui.put(lambda: self._aplicar_estado(estado))

    def definir_status(self, texto: str):
        self._fila_ui.put(lambda: self.lbl_status.config(text=texto))

    def definir_pessoa(self, texto: str, cor: str = "#8a94a6"):
        self._fila_ui.put(lambda: self.lbl_pessoa.config(text=texto, fg=cor))

    def sincronizar_botoes(self, mic: bool, camera: bool):
        self._fila_ui.put(lambda: (self._pintar(self.btn_mic, "MICROFONE", mic),
                                   self._pintar(self.btn_cam, "CÂMERA", camera)))

    def fechar_seguro(self):
        self._fila_ui.put(self.destroy)

    # --------------------------- internos (rodam na thread da interface) ---------------------------
    def _inserir(self, remetente, texto):
        nomes = {"voce": "Você", "elis": "Elis", "sistema": "Sistema"}
        self.chat.config(state="normal")
        self.chat.insert("end", f"{nomes.get(remetente, remetente)}\n", ("nome", remetente))
        self.chat.insert("end", f"{texto}\n\n", remetente)
        self.chat.config(state="disabled")
        self.chat.see("end")

    def _aplicar_estado(self, estado):
        self.reator.definir_estado(estado)
        cor = ReatorJarvis.CORES.get(estado, COR_DESTAQUE)
        self.lbl_estado.config(text=self.ESTADOS.get(estado, "EM ESPERA"), fg=cor)

    def _drenar_fila(self):
        try:
            while True:
                self._fila_ui.get_nowait()()
        except queue.Empty:
            pass
        self.after(50, self._drenar_fila)

    def _atualizar_monitor(self):
        cpu, mem = self._monitor.ler()
        self.lbl_cpu.config(text=f"CPU: {cpu:.0f}%")
        self.lbl_mem.config(text=f"MEMÓRIA: {mem:.0f}%")
        self.barra_cpu["value"] = cpu
        self.barra_mem["value"] = mem
        self.after(1000, self._atualizar_monitor)

    def _atualizar_preview(self):
        frame = self.fonte_frame() if self.fonte_frame else None
        if frame is None:
            self._imagem_preview = None
            self.lbl_cam.config(image="", text="CÂMERA DESLIGADA")
        else:
            ok, png = cv2.imencode(".png", cv2.resize(frame, (200, 150)))
            if ok:
                self._imagem_preview = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
                self.lbl_cam.config(image=self._imagem_preview, text="")
        self.after(100, self._atualizar_preview)
