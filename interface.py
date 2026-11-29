"""Interface da Elis (Tkinter): holograma azul e roxo no centro, ícones no topo e chat minimalista."""
import base64
import math
import queue
import random
import time
import tkinter as tk

import cv2
import psutil

from config import (COR_DESTAQUE, COR_DISCRETA, COR_FUNDO, COR_LINHA, COR_PAINEL, COR_TEXTO,
                    FPS_HOLOGRAMA)

FONTE_TEXTO = ("Segoe UI", 10)
FONTE_MONO = ("Consolas", 9)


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


# ======================================================================================
#  HOLOGRAMA
# ======================================================================================
class Holograma(tk.Canvas):
    """Esfera de partículas em degradê azul e roxo, em 3D, com anéis e fragmentos de dados orbitando."""

    ESTADOS = {  # (cor azul, cor roxa) do degradê, velocidade de rotação (rad/s), pulso, rótulo
        "repouso": (("#2f6bff", "#a24dff"), 0.35, 1.6, "EM ESPERA"),
        "ouvindo": (("#35b0ff", "#7f63ff"), 0.55, 2.4, "OUVINDO"),
        "pensando": (("#5a45ff", "#d43dff"), 1.60, 5.0, "PENSANDO"),
        "falando": (("#7fb0ff", "#dcb0ff"), 0.80, 6.5, "FALANDO"),
    }
    SEG = 40   # segmentos de cada anel

    def __init__(self, mestre):
        super().__init__(mestre, bg=COR_FUNDO, highlightthickness=0)
        self.estado = "repouso"
        self._cor = self.ESTADOS["repouso"][0]       # par (azul, roxo) do estado atual
        self._vel = self.ESTADOS["repouso"][1]
        self._desvio, self._ult_pal = 0.0, 0.0        # deriva lenta do degradê
        self._ay, self._t = 0.0, 0.0
        self._ultimo = time.perf_counter()
        self._larg, self._alt = 800, 560
        self._gerar_geometria()
        self._criar_itens()
        self.bind("<Configure>", self._ao_redimensionar)
        self._aplicar_cores()
        self._animar()

    # ------------------------------ geometria (tudo em raio 1) ------------------------------
    def _gerar_geometria(self):
        rnd = random.Random(7)
        pts = []
        n = 270
        for i in range(n):  # casca da esfera (espiral de Fibonacci)
            y = 1 - 2 * (i + 0.5) / n
            r = math.sqrt(max(0.0, 1 - y * y))
            fi = i * 2.399963
            k = 1 + rnd.uniform(-0.03, 0.03)
            pts.append((math.cos(fi) * r * k, y * k, math.sin(fi) * r * k))
        for _ in range(60):  # partículas no interior
            v = [rnd.gauss(0, 1) for _ in range(3)]
            norma = math.sqrt(sum(a * a for a in v)) or 1.0
            raio = rnd.uniform(0.25, 0.85)
            pts.append(tuple(a / norma * raio for a in v))
        self._pts = pts
        self._niveis = [-1] * len(pts)
        self._bandas = [min(3, max(0, int((p[1] + 1) / 2 * 4))) for p in pts]   # azul embaixo, roxo em cima

        self._frags = []  # fragmentos de dados: pequenos traços em volta da esfera
        for _ in range(44):
            v = [rnd.gauss(0, 1) for _ in range(3)]
            norma = math.sqrt(sum(a * a for a in v)) or 1.0
            raio = rnd.uniform(1.08, 1.32)
            p = [a / norma * raio for a in v]
            a = [rnd.gauss(0, 1) for _ in range(3)]
            t = [p[1] * a[2] - p[2] * a[1], p[2] * a[0] - p[0] * a[2], p[0] * a[1] - p[1] * a[0]]
            nt = math.sqrt(sum(x * x for x in t)) or 1.0
            comp = rnd.uniform(0.05, 0.16)
            self._frags.append((p, [x / nt * comp for x in t]))

        circ = [(2 * math.pi * i / self.SEG) for i in range(self.SEG + 1)]
        self._meridianos = [math.radians(a) for a in (0, 45, 90, 135)]
        self._latitudes = (-0.6, -0.3, 0.0, 0.3, 0.6)
        self._orbitas = [  # (raio, inclinação X, inclinação Z, velocidade de giro)
            (1.18, 1.15, 0.25, 0.9), (1.30, 0.55, -0.5, -0.6), (1.42, 1.45, 0.9, 0.4)]
        self._circ = circ

    def _criar_itens(self):
        self._halos = [self.create_oval(0, 0, 0, 0, outline="") for _ in range(6)]
        self._ondas = [self.create_oval(0, 0, 0, 0, fill="", width=1) for _ in range(2)]
        self._linhas_malha = [self.create_line(0, 0, 0, 0, width=1)
                              for _ in range(len(self._meridianos) + len(self._latitudes))]
        self._linhas_orbita = [self.create_line(0, 0, 0, 0, width=1, dash=(7, 5)) for _ in self._orbitas]
        self._linha_scan = self.create_line(0, 0, 0, 0, width=2)
        self._pontos = [self.create_oval(0, 0, 0, 0, outline="") for _ in self._pts]
        self._tracos = [self.create_line(0, 0, 0, 0, width=1) for _ in self._frags]
        self._nucleo = [self.create_oval(0, 0, 0, 0, outline="") for _ in range(4)]
        self._txt_estado = self.create_text(0, 0, text="EM ESPERA", font=("Consolas", 11, "bold"))
        self._txt_status = self.create_text(0, 0, text="", font=FONTE_MONO, fill=COR_DISCRETA)

    # ------------------------------ estado e cores ------------------------------
    def definir_estado(self, estado: str):
        self.estado = estado if estado in self.ESTADOS else "repouso"
        self._cor = self.ESTADOS[self.estado][0]
        self._aplicar_cores()

    def definir_status(self, texto: str):
        self.itemconfig(self._txt_status, text=texto)

    def _grad(self, m: float) -> str:
        """Cor do degradê azul -> roxo do estado atual (m de 0 a 1), com a deriva lenta."""
        azul, roxo = self._cor
        return _mistura(roxo, min(1.0, max(0.0, m * 1.0 + self._desvio * 0.6 - 0.05)), azul)

    def _aplicar_cores(self):
        g = self._grad
        meio = g(0.5)
        claro = _mistura("#ffffff", 0.30, meio)
        self._paleta = [[_mistura(g(b / 3), 0.45 + 0.55 * i / 8) for i in range(9)] for b in range(4)]
        self._niveis = [-1] * len(self._pts)          # força repintar os pontos
        for i, h in enumerate(self._halos):
            self.itemconfig(h, fill=_mistura(meio, 0.012 + 0.013 * i))
        nm = len(self._meridianos)
        for i, ln in enumerate(self._linhas_malha):
            m = i / (nm - 1) if i < nm else (self._latitudes[i - nm] + 0.6) / 1.2
            self.itemconfig(ln, fill=_mistura(g(m), 0.80))
        for i, ln in enumerate(self._linhas_orbita):
            self.itemconfig(ln, fill=_mistura(g(i / 2), 0.95))
        self.itemconfig(self._linha_scan, fill=claro)
        for i, tr in enumerate(self._tracos):
            self.itemconfig(tr, fill=_mistura(g((i % 4) / 3), 0.90))
        for i, n in enumerate(self._nucleo):
            self.itemconfig(n, fill=claro if i == 3 else _mistura(meio, (0.16, 0.34, 0.65)[i]))
        self.itemconfig(self._txt_estado, fill=claro, text=self.ESTADOS[self.estado][3])

    def _ao_redimensionar(self, evento):
        self._larg, self._alt = max(evento.width, 200), max(evento.height, 200)

    # ------------------------------ animação ------------------------------
    def _animar(self):
        agora = time.perf_counter()
        dt = min(agora - self._ultimo, 0.2)
        self._ultimo = agora
        if self.winfo_ismapped():
            self._t += dt
            if self._t - self._ult_pal > 0.4:         # o degradê desliza devagar entre azul e roxo
                self._ult_pal = self._t
                self._desvio = 0.12 + 0.12 * math.sin(self._t * 0.35)
                self._aplicar_cores()
            alvo, pulso_vel = self.ESTADOS[self.estado][1], self.ESTADOS[self.estado][2]
            self._vel += (alvo - self._vel) * min(1.0, dt * 3)
            self._ay += self._vel * dt
            self._desenhar(pulso_vel)
        self.after(int(1000 / FPS_HOLOGRAMA), self._animar)

    def _desenhar(self, pulso_vel: float):
        w, h, t = self._larg, self._alt, self._t
        cx, cy = w / 2, h * 0.47
        raio = min(w, h) * 0.29
        esc = max(0.7, raio / 230)
        ca, sa = math.cos(self._ay), math.sin(self._ay)
        inc = 0.38 + 0.05 * math.sin(t * 0.4)
        ct, st = math.cos(inc), math.sin(inc)
        coords, itemconfig = self.coords, self.itemconfig

        def proj(x, y, z, ca=ca, sa=sa):
            x1, z1 = x * ca + z * sa, -x * sa + z * ca
            y2, z2 = y * ct - z1 * st, y * st + z1 * ct
            f = 1.0 / (1.0 - 0.16 * z2)
            return cx + raio * x1 * f, cy + raio * y2 * f, z2

        # halos e núcleo pulsantes
        pulso = 0.5 + 0.5 * math.sin(t * pulso_vel)
        for i, hl in enumerate(self._halos):
            r = raio * (1.55 - 0.12 * i) * (1 + 0.012 * pulso)
            coords(hl, cx - r, cy - r, cx + r, cy + r)
        for i, n in enumerate(self._nucleo):
            r = raio * (0.30, 0.20, 0.12, 0.05)[i] * (1 + 0.18 * pulso)
            coords(n, cx - r, cy - r, cx + r, cy + r)

        # ondas que se expandem (só ouvindo/falando)
        ativo = self.estado in ("ouvindo", "falando")
        for i, onda in enumerate(self._ondas):
            if not ativo:
                itemconfig(onda, state="hidden")
                continue
            fase = (t * 0.55 + i * 0.5) % 1.0
            r = raio * (1.05 + 0.7 * fase)
            coords(onda, cx - r, cy - r, cx + r, cy + r)
            itemconfig(onda, state="normal", outline=_mistura(self._grad(0.5), 0.65 * (1 - fase)))

        # malha: meridianos e latitudes
        k = 0
        for a in self._meridianos:
            ca2, sa2 = math.cos(a), math.sin(a)
            plano = []
            for u in self._circ:
                x, y, z = math.cos(u) * ca2, math.sin(u), math.cos(u) * sa2
                px, py, _ = proj(x, y, z)
                plano += (px, py)
            coords(self._linhas_malha[k], *plano)
            k += 1
        for y0 in self._latitudes:
            r0 = math.sqrt(1 - y0 * y0)
            plano = []
            for u in self._circ:
                px, py, _ = proj(math.cos(u) * r0, y0, math.sin(u) * r0)
                plano += (px, py)
            coords(self._linhas_malha[k], *plano)
            k += 1

        # anel de varredura (sobe e desce)
        y0 = 0.95 * math.sin(t * 0.9)
        r0 = math.sqrt(max(0.0, 1 - y0 * y0))
        plano = []
        for u in self._circ:
            px, py, _ = proj(math.cos(u) * r0, y0, math.sin(u) * r0)
            plano += (px, py)
        coords(self._linha_scan, *plano)

        # órbitas inclinadas
        for ln, (r0, ix, iz, giro) in zip(self._linhas_orbita, self._orbitas):
            cxi, sxi, czi, szi = math.cos(ix), math.sin(ix), math.cos(iz), math.sin(iz)
            cg, sg = math.cos(t * giro), math.sin(t * giro)
            plano = []
            for u in self._circ:
                x, y = math.cos(u + t * giro) * r0, math.sin(u + t * giro) * r0
                y, z = y * cxi, y * sxi
                x, y = x * czi - y * szi, x * szi + y * czi
                px, py, _ = proj(x, y, z)
                plano += (px, py)
            coords(ln, *plano)

        # partículas, com brilho conforme a profundidade
        base = 1.5 * esc
        for i, (x, y, z) in enumerate(self._pts):
            px, py, z2 = proj(x, y, z)
            d = min(1.0, max(0.0, (z2 + 1.3) / 2.6))
            s = base + 2.2 * esc * d
            coords(self._pontos[i], px - s, py - s, px + s, py + s)
            nivel = int(d * 8)
            if nivel != self._niveis[i]:
                self._niveis[i] = nivel
                itemconfig(self._pontos[i], fill=self._paleta[self._bandas[i]][nivel])

        # fragmentos de dados girando mais rápido
        cf, sf = math.cos(t * 0.5), math.sin(t * 0.5)
        for tr, (p, v) in zip(self._tracos, self._frags):
            x1, y1, z1 = p[0] * cf + p[2] * sf, p[1], -p[0] * sf + p[2] * cf
            x2, y2, z2_ = x1 + v[0], y1 + v[1], z1 + v[2]
            ax, ay_, _ = proj(x1, y1, z1)
            bx, by, _ = proj(x2, y2, z2_)
            coords(tr, ax, ay_, bx, by)

        # textos
        ty = min(cy + raio * 1.62, h - 52)
        coords(self._txt_estado, cx, ty)
        coords(self._txt_status, cx, ty + 20)


# ======================================================================================
#  COMPONENTES MINIMALISTAS
# ======================================================================================
def _icone_microfone(c, cor):
    c.create_line(18, 9, 18, 17, width=8, fill=cor, capstyle="round")
    c.create_arc(10, 11, 26, 27, start=200, extent=140, style="arc", outline=cor, width=2)
    c.create_line(18, 27, 18, 30, width=2, fill=cor)
    c.create_line(13, 30, 23, 30, width=2, fill=cor)


def _icone_camera(c, cor):
    c.create_rectangle(8, 12, 22, 25, outline=cor, width=2)
    c.create_polygon(22, 17, 28, 13, 28, 24, 22, 20, outline=cor, fill="", width=2)


def _icone_energia(c, cor):
    c.create_arc(9, 9, 27, 27, start=120, extent=300, style="arc", outline=cor, width=2)
    c.create_line(18, 7, 18, 18, width=2, fill=cor, capstyle="round")


class BotaoIcone(tk.Canvas):
    """Botão só com ícone. ligado=None: botão simples; True/False: interruptor."""

    def __init__(self, mestre, desenho, ao_clicar, dica, ao_passar, ligado=None):
        super().__init__(mestre, width=36, height=36, bg=COR_FUNDO, highlightthickness=0, cursor="hand2")
        self._desenho, self._ligado, self._sobre = desenho, ligado, False
        self._dica, self._ao_passar = dica, ao_passar
        self.bind("<Button-1>", lambda _e: ao_clicar())
        self.bind("<Enter>", lambda _e: self._mudar_sobre(True))
        self.bind("<Leave>", lambda _e: self._mudar_sobre(False))
        self._pintar()

    def definir(self, ligado: bool):
        self._ligado = ligado
        self._pintar()

    def _mudar_sobre(self, sobre: bool):
        self._sobre = sobre
        self._ao_passar(self._dica() if sobre else "")
        self._pintar()

    def _pintar(self):
        self.delete("all")
        if self._ligado is None:
            cor = "#ff6b5e" if self._sobre else "#a0a7b4"
        elif self._ligado:
            cor = "#b3b8ff" if self._sobre else COR_DESTAQUE
        else:
            cor = "#8a94a6" if self._sobre else "#566070"
        if self._sobre:
            self.create_oval(2, 2, 34, 34, outline=_mistura(cor, 0.5), width=1)
        self._desenho(self, cor)
        if self._ligado is False:
            self.create_line(8, 28, 28, 8, width=2, fill="#ff6b5e")


class Medidor(tk.Frame):
    """Texto pequeno com uma barra fina embaixo (CPU / RAM)."""

    def __init__(self, mestre, nome: str):
        super().__init__(mestre, bg=COR_FUNDO)
        self._nome = nome
        self._rotulo = tk.Label(self, text=f"{nome} 0%", bg=COR_FUNDO, fg=COR_TEXTO, font=("Consolas", 10))
        self._rotulo.pack()
        self._barra = tk.Canvas(self, width=96, height=3, bg=COR_LINHA, highlightthickness=0)
        self._barra.pack(pady=(2, 0))
        self._enche = self._barra.create_rectangle(0, 0, 0, 3, fill=COR_DESTAQUE, outline="")

    def definir(self, valor: float):
        self._rotulo.config(text=f"{self._nome} {valor:.0f}%")
        self._barra.coords(self._enche, 0, 0, 96 * valor / 100, 3)
        self._barra.itemconfig(self._enche, fill="#ff6b5e" if valor >= 85 else COR_DESTAQUE)


# ======================================================================================
#  JANELA PRINCIPAL
# ======================================================================================
class JanelaPrincipal(tk.Tk):
    """Janela principal. Os métodos públicos podem ser chamados de outras threads."""

    PLACEHOLDER = "digite aqui..."

    def __init__(self, ao_enviar, ao_alternar_mic, ao_alternar_camera, ao_fechar):
        super().__init__()
        self.title("ELIS")
        self.geometry("1180x720")
        self.minsize(980, 620)
        self.configure(bg=COR_FUNDO)

        self._ao_enviar = ao_enviar
        self._ao_alternar_mic = ao_alternar_mic
        self._ao_alternar_camera = ao_alternar_camera
        self._ao_fechar = ao_fechar
        self.fonte_frame = None               # função que devolve o último frame da câmera
        self._fila_ui = queue.Queue()
        self._monitor = MonitorSistema()
        self._imagem_preview = None
        self._preview_visivel = False
        self._tag_stream = None               # remetente da mensagem que está sendo escrita aos pedaços

        self._montar()
        self.protocol("WM_DELETE_WINDOW", ao_fechar)
        self._drenar_fila()
        self._atualizar_monitor()
        self._atualizar_preview()

    # --------------------------- construção da tela ---------------------------
    def _montar(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        esquerda = tk.Frame(self, bg=COR_FUNDO)
        esquerda.grid(row=0, column=0, sticky="nsew")
        tk.Frame(self, bg=COR_LINHA, width=1).grid(row=0, column=1, sticky="ns")
        direita = tk.Frame(self, bg=COR_FUNDO, width=320)
        direita.grid(row=0, column=2, sticky="ns")
        direita.grid_propagate(False)
        direita.pack_propagate(False)

        # --- barra superior: ícones | CPU/RAM | usuário
        topo = tk.Frame(esquerda, bg=COR_FUNDO)
        topo.pack(fill="x", padx=22, pady=(16, 0))
        topo.columnconfigure(1, weight=1)

        icones = tk.Frame(topo, bg=COR_FUNDO)
        icones.grid(row=0, column=0, sticky="w")
        self.lbl_dica = tk.Label(topo, text="", bg=COR_FUNDO, fg=COR_DISCRETA, font=FONTE_MONO, anchor="w")
        self.btn_mic = BotaoIcone(icones, _icone_microfone, self._clicar_mic, lambda: self._dica("Microfone", self.btn_mic),
                                  self._dar_dica, ligado=False)
        self.btn_cam = BotaoIcone(icones, _icone_camera, self._clicar_camera, lambda: self._dica("Câmera", self.btn_cam),
                                  self._dar_dica, ligado=False)
        self.btn_off = BotaoIcone(icones, _icone_energia, self._ao_fechar, lambda: "Desligar a Elis",
                                  self._dar_dica, ligado=None)
        for b in (self.btn_mic, self.btn_cam, self.btn_off):
            b.pack(side="left", padx=(0, 6))

        medidores = tk.Frame(topo, bg=COR_FUNDO)
        medidores.grid(row=0, column=1)
        self.med_cpu, self.med_ram = Medidor(medidores, "CPU"), Medidor(medidores, "RAM")
        self.med_cpu.pack(side="left", padx=18)
        self.med_ram.pack(side="left", padx=18)

        self.lbl_pessoa = tk.Label(topo, text="NINGUÉM NA CÂMERA", bg=COR_FUNDO, fg=COR_DISCRETA,
                                   font=("Consolas", 10, "bold"), anchor="e", width=24)
        self.lbl_pessoa.grid(row=0, column=2, sticky="e")
        self.lbl_dica.grid(row=1, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # --- entrada de texto, embaixo
        base = tk.Frame(esquerda, bg=COR_FUNDO)
        base.pack(side="bottom", fill="x", padx=22, pady=(0, 18))
        linha = tk.Frame(base, bg=COR_FUNDO)
        linha.pack(fill="x")
        tk.Label(linha, text="›", bg=COR_FUNDO, fg=COR_DESTAQUE, font=("Consolas", 16, "bold")).pack(side="left")
        self.campo = tk.Entry(linha, bg=COR_FUNDO, fg=COR_DISCRETA, insertbackground=COR_DESTAQUE,
                              relief="flat", bd=0, font=("Segoe UI", 12), highlightthickness=0)
        self.campo.pack(side="left", fill="x", expand=True, padx=(8, 0), ipady=6)
        self.sublinha = tk.Frame(base, bg=COR_LINHA, height=1)
        self.sublinha.pack(fill="x")
        self.campo.insert(0, self.PLACEHOLDER)
        self.campo.bind("<FocusIn>", self._ao_focar)
        self.campo.bind("<FocusOut>", self._ao_desfocar)
        self.campo.bind("<Return>", lambda _e: self._enviar())

        # --- holograma ocupa o resto
        self.holograma = Holograma(esquerda)
        self.holograma.pack(fill="both", expand=True)

        # --- miniatura da câmera (só aparece com a câmera ligada)
        self.lbl_cam = tk.Label(esquerda, bg=COR_PAINEL, bd=0, highlightthickness=1,
                                highlightbackground=COR_LINHA)

        # --- chat à direita
        tk.Label(direita, text="CHAT", bg=COR_FUNDO, fg=COR_DESTAQUE,
                 font=("Consolas", 12, "bold"), anchor="w").pack(fill="x", padx=20, pady=(18, 4))
        tk.Frame(direita, bg=COR_DESTAQUE, height=1).pack(fill="x", padx=20, pady=(0, 10))
        self.chat = tk.Text(direita, bg=COR_FUNDO, fg=COR_TEXTO, font=FONTE_TEXTO, wrap="word", relief="flat",
                            bd=0, highlightthickness=0, padx=0, pady=0, state="disabled", cursor="arrow",
                            spacing1=0, spacing3=2, width=1)
        self.chat.pack(fill="both", expand=True, padx=(20, 14), pady=(0, 14))
        self.chat.tag_config("cab", font=("Consolas", 8, "bold"), spacing1=4)
        self.chat.tag_config("voce_cab", foreground=COR_DISCRETA)
        self.chat.tag_config("elis_cab", foreground=COR_DESTAQUE)
        self.chat.tag_config("voce", foreground="#d5dbe6")
        self.chat.tag_config("elis", foreground="#d6ccff")
        self.chat.tag_config("sistema", foreground="#667080", font=("Segoe UI", 9, "italic"))

    # --------------------------- ações ---------------------------
    def _dica(self, nome, botao):
        return f"{nome}: {'ligado' if botao._ligado else 'desligado'} (clique para alternar)"

    def _dar_dica(self, texto):
        self.lbl_dica.config(text=texto)

    def _ao_focar(self, _e):
        if self.campo.get() == self.PLACEHOLDER:
            self.campo.delete(0, "end")
        self.campo.config(fg=COR_TEXTO)
        self.sublinha.config(bg=COR_DESTAQUE)

    def _ao_desfocar(self, _e):
        if not self.campo.get().strip():
            self.campo.delete(0, "end")
            self.campo.insert(0, self.PLACEHOLDER)
            self.campo.config(fg=COR_DISCRETA)
        self.sublinha.config(bg=COR_LINHA)

    def _enviar(self):
        texto = self.campo.get().strip()
        if texto and texto != self.PLACEHOLDER:
            self.campo.delete(0, "end")
            self._ao_enviar(texto)

    def _clicar_mic(self):
        self.btn_mic.definir(self._ao_alternar_mic())
        self._dar_dica(self._dica("Microfone", self.btn_mic))

    def _clicar_camera(self):
        self.btn_cam.definir(self._ao_alternar_camera())
        self._dar_dica(self._dica("Câmera", self.btn_cam))

    # --------------------------- API segura para outras threads ---------------------------
    def escrever(self, remetente: str, texto: str):
        self._fila_ui.put(lambda: self._inserir(remetente, texto))

    def iniciar_mensagem(self, remetente: str):
        """Abre uma mensagem no chat que vai receber texto aos pedaços (streaming)."""
        self._fila_ui.put(lambda: self._abrir_stream(remetente))

    def acrescentar_mensagem(self, texto: str):
        self._fila_ui.put(lambda: self._anexar_stream(texto))

    def fechar_mensagem(self):
        self._fila_ui.put(self._fechar_stream)

    def definir_estado(self, estado: str):
        self._fila_ui.put(lambda: self.holograma.definir_estado(estado))

    def definir_status(self, texto: str):
        self._fila_ui.put(lambda: self.holograma.definir_status(texto))

    def definir_pessoa(self, texto: str, cor: str = COR_DISCRETA):
        texto = texto.replace("USUÁRIO: ", "")
        self._fila_ui.put(lambda: self.lbl_pessoa.config(text=texto, fg=cor))

    def sincronizar_botoes(self, mic: bool, camera: bool):
        self._fila_ui.put(lambda: (self.btn_mic.definir(mic), self.btn_cam.definir(camera)))

    def fechar_seguro(self):
        self._fila_ui.put(self.destroy)

    # --------------------------- internos (thread da interface) ---------------------------
    def _inserir(self, remetente, texto):
        self.chat.config(state="normal")
        if remetente == "sistema":
            self.chat.insert("end", f"{texto}\n\n", "sistema")
        else:
            nome = "VOCÊ" if remetente == "voce" else "ELIS"
            self.chat.insert("end", f"{nome}\n", ("cab", f"{remetente}_cab"))
            self.chat.insert("end", f"{texto}\n\n", remetente)
        self.chat.config(state="disabled")
        self.chat.see("end")

    def _abrir_stream(self, remetente):
        nome = "VOCÊ" if remetente == "voce" else "ELIS"
        self._tag_stream = remetente
        self.chat.config(state="normal")
        self.chat.insert("end", f"{nome}\n", ("cab", f"{remetente}_cab"))
        self.chat.config(state="disabled")

    def _anexar_stream(self, texto):
        if self._tag_stream is None:
            return
        self.chat.config(state="normal")
        self.chat.insert("end", texto, self._tag_stream)
        self.chat.config(state="disabled")
        self.chat.see("end")

    def _fechar_stream(self):
        if self._tag_stream is None:
            return
        self.chat.config(state="normal")
        self.chat.insert("end", "\n\n", self._tag_stream)
        self.chat.config(state="disabled")
        self.chat.see("end")
        self._tag_stream = None

    def _drenar_fila(self):
        try:
            while True:
                self._fila_ui.get_nowait()()
        except queue.Empty:
            pass
        self.after(50, self._drenar_fila)

    def _atualizar_monitor(self):
        cpu, mem = self._monitor.ler()
        self.med_cpu.definir(cpu)
        self.med_ram.definir(mem)
        self.after(1000, self._atualizar_monitor)

    def _atualizar_preview(self):
        frame = self.fonte_frame() if self.fonte_frame else None
        if frame is None:
            if self._preview_visivel:
                self.lbl_cam.place_forget()
                self._preview_visivel = False
        else:
            ok, png = cv2.imencode(".png", cv2.resize(frame, (160, 120)))
            if ok:
                self._imagem_preview = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
                self.lbl_cam.config(image=self._imagem_preview)
                if not self._preview_visivel:
                    self.lbl_cam.place(x=22, y=96)
                    self._preview_visivel = True
        self.after(200, self._atualizar_preview)
