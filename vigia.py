"""Vigia facial: observa a câmera em segundo plano e avisa a Elis sobre quem aparece.

Eventos enviados ao callback `ao_evento(tipo, dado)`:
    "conhecido"    -> (Pessoa, saudar: bool)   alguém cadastrado foi reconhecido
    "desconhecido" -> PedidoCadastro           rosto novo; a Elis deve perguntar o nome
    "ausente"      -> None                     ninguém na frente da câmera
    "erro"         -> str                      falha ao preparar o reconhecimento
"""
import threading
import time

from reconhecimento import BancoPessoas, PedidoCadastro, Pessoa, ReconhecedorFacial


class VigiaFacial:
    INTERVALO = 0.7        # segundos entre análises
    CONFIRMA = 2           # análises seguidas para confirmar uma pessoa conhecida
    DESCONHECIDO_N = 3     # análises seguidas de rosto novo antes de perguntar o nome
    AUSENTE_N = 6          # análises sem rosto para considerar que a pessoa saiu
    COOLDOWN = 60          # segundos sem perguntar de novo após um cancelamento
    REAPARECER = 30        # só cumprimenta de novo se a pessoa ficou fora por mais que isso

    def __init__(self, camera, reconhecedor: ReconhecedorFacial, banco: BancoPessoas,
                 ao_evento, status_cb=None):
        self._camera = camera
        self._rec = reconhecedor
        self._banco = banco
        self._ao_evento = ao_evento
        self._status = status_cb or (lambda texto: None)
        self._ativo = False

        self._atual: Pessoa | None = None
        self._pedido: PedidoCadastro | None = None
        self._ultimo_visto: dict[int, float] = {}
        self._cooldown_ate = 0.0
        self._cand_id = None
        self._cand_n = 0
        self._sem_rosto = 0
        self._resetar_desconhecido()

    # ------------------------------ controle ------------------------------
    def iniciar(self):
        self._ativo = True
        threading.Thread(target=self._loop, daemon=True).start()

    def parar(self):
        self._ativo = False

    def concluir_pedido(self, pessoa: Pessoa | None = None):
        """Chamado pela Elis quando o cadastro terminou (pessoa) ou foi cancelado (None)."""
        self._pedido = None
        self._resetar_desconhecido()
        if pessoa is not None:
            self._atual = pessoa
            self._ultimo_visto[pessoa.id] = time.time()
        else:
            self._cooldown_ate = time.time() + self.COOLDOWN

    def atualizar(self, pessoa: Pessoa):
        """Chamado quando a pessoa atual mudou de nome."""
        if self._atual is not None and self._atual.id == pessoa.id:
            self._atual = pessoa

    def esquecer(self, pessoa: Pessoa):
        self._ultimo_visto.pop(pessoa.id, None)
        if self._atual and self._atual.id == pessoa.id:
            self._atual = None
        self._cand_id, self._cand_n = None, 0

    # ------------------------------ laço principal ------------------------------
    def _resetar_desconhecido(self):
        self._desc_n = 0
        self._desc_vetores: list = []
        self._desc_foto = None

    def _loop(self):
        try:
            self._rec.preparar()
        except Exception as erro:
            self._ao_evento("erro", str(erro))
            return
        self._status("Reconhecimento facial pronto")
        while self._ativo:
            time.sleep(self.INTERVALO)
            frame = self._camera.ultimo_frame() if self._camera.ligada else None
            if frame is None:
                self._registrar_ausencia()
                continue
            try:
                self._analisar(frame)
            except Exception as erro:
                print(f"[Vigia] {erro}")

    def _analisar(self, frame):
        rosto = self._rec.detectar(frame)
        if rosto is None:
            self._registrar_ausencia()
            return
        self._sem_rosto = 0
        vetor = self._rec.vetor(frame, rosto)
        pessoa, _ = self._rec.identificar(vetor)
        agora = time.time()

        if pessoa is not None:
            self._resetar_desconhecido()
            self._cand_n = self._cand_n + 1 if self._cand_id == pessoa.id else 1
            self._cand_id = pessoa.id
            if self._cand_n >= self.CONFIRMA and (self._atual is None or self._atual.id != pessoa.id):
                saudar = agora - self._ultimo_visto.get(pessoa.id, 0) > self.REAPARECER
                self._atual = pessoa
                self._pedido = None
                self._ao_evento("conhecido", (pessoa, saudar))
            if self._atual is not None and self._atual.id == pessoa.id:
                self._ultimo_visto[pessoa.id] = agora
        else:
            self._cand_id, self._cand_n = None, 0
            self._acumular_desconhecido(frame, rosto, vetor, agora)

    def _acumular_desconhecido(self, frame, rosto, vetor, agora):
        if self._pedido is not None:        # já perguntou o nome: junta mais amostras do rosto
            if len(self._pedido.vetores) < 3:
                self._pedido.vetores.append(vetor)
            return
        if agora < self._cooldown_ate:
            return
        if len(self._desc_vetores) < 3:
            self._desc_vetores.append(vetor)
        if self._desc_foto is None:
            self._desc_foto = self._rec.recortar_rosto(frame, rosto)
        self._desc_n += 1
        if self._desc_n >= self.DESCONHECIDO_N:
            self._pedido = PedidoCadastro(vetores=list(self._desc_vetores), foto=self._desc_foto,
                                          dono=not self._banco.tem_dono(), criado=agora)
            self._atual = None
            self._ao_evento("desconhecido", self._pedido)

    def _registrar_ausencia(self):
        self._sem_rosto += 1
        if self._sem_rosto >= self.AUSENTE_N:
            self._cand_id, self._cand_n = None, 0
            self._resetar_desconhecido()
            if self._atual is not None:
                self._atual = None
                self._ao_evento("ausente", None)
