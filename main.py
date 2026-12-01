"""Ponto de entrada da Elis. Execute com:  python main.py"""
import queue
import threading
import time

from camera import Camera
from cerebro import Cerebro, Memoria, ProvedorOllama
from config import (CAMERA_INICIAL_LIGADA, MICROFONE_INICIAL_LIGADO, PADRAO_ESQUECER,
                    PADRAO_COMANDO, PADRAO_ME_CHAME, PADRAO_QUEM_SOU, PADRAO_RENOMEAR, PADRAO_SAIDA, PADRAO_VISAO, PASTA_WORKSPACE,
                    TEMPO_PEDIDO_NOME, MOSTRAR_TEMPOS, normalizar)
from ferramentas import (AbrirPrograma, AbrirSite, CriarArquivo, CriarScript, Locais, Permissoes,
                         PesquisarWeb, RoteadorFerramentas)
from interface import JanelaPrincipal
from reconhecimento import BancoPessoas, PedidoCadastro, Pessoa, ReconhecedorFacial, extrair_nome
from vigia import VigiaFacial
from voz import Boca, ControleDeFluidez, Ouvidos, SeparadorFrases

COR_DONO, COR_PESSOA, COR_VISITANTE, COR_NINGUEM = "#b9a6ff", "#8fd3ff", "#ff8fd1", "#7d86a8"


class Assistente:
    """Orquestra os sentidos (voz, câmera, rosto), o cérebro e a janela."""

    def __init__(self):
        self.ativo = True
        self.mic_ligado = MICROFONE_INICIAL_LIGADO
        self.fila = queue.Queue()          # itens: ("usuario", texto) ou ("facial", tipo, dado)
        self.ocupada = threading.Event()   # True enquanto a Elis pensa ou fala

        self.usuario: Pessoa | None = None           # quem está na frente da câmera
        self.pedido: PedidoCadastro | None = None    # rosto novo aguardando o nome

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
        self.boca = Boca(status_cb=self.janela.definir_status)

        # A ordem importa: "crie um script que abre o chrome" deve cair em CriarScript, não em AbrirPrograma;
        # AbrirSite vem depois de AbrirPrograma e antes de PesquisarWeb ("pesquise X no youtube").
        locais = Locais(PASTA_WORKSPACE)
        self.ferramentas = RoteadorFerramentas([
            CriarScript(self.cerebro, locais),
            CriarArquivo(locais),
            AbrirPrograma(),
            AbrirSite(),
            PesquisarWeb(self.cerebro),
        ])
        self.permissoes = Permissoes()

        self.banco = BancoPessoas()
        if self.banco.recuperado_de:
            self.janela.escrever(
                "sistema", "O banco de pessoas estava corrompido. Criei um novo e guardei o antigo como "
                f"{self.banco.recuperado_de.name}. Será preciso cadastrar o dono de novo.")
        self.vigia = VigiaFacial(self.camera, ReconhecedorFacial(self.banco), self.banco,
                                 self._ao_evento_facial, self.janela.definir_status)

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
        self.vigia.parar()
        self.camera.desligar()
        self.janela.fechar_seguro()

    # ------------------------------ entradas ------------------------------
    def receber_texto(self, texto: str):
        self.janela.escrever("voce", texto)
        self.ocupada.set()  # pausa o microfone imediatamente
        self.fila.put(("usuario", texto))

    def _ao_evento_facial(self, tipo: str, dado):
        """Chamado pela thread do vigia; só repassa o evento para a fila."""
        if tipo == "erro":
            self.janela.escrever("sistema", f"Reconhecimento facial indisponível: {dado}")
            self.janela.definir_status("Reconhecimento facial indisponível")
            return
        self.ocupada.set()
        self.fila.put(("facial", tipo, dado))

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
                item = self.fila.get(timeout=0.3)
            except queue.Empty:
                self._verificar_tempo_do_pedido()
                continue
            try:
                if item[0] == "usuario":
                    self._tratar(item[1])
                else:
                    self._tratar_facial(item[1], item[2])
            except Exception as erro:
                self.janela.escrever("sistema", f"Erro: {erro}")
            finally:
                if self.fila.empty():
                    self.ocupada.clear()
                    self.janela.definir_estado("repouso")

    def _verificar_tempo_do_pedido(self):
        if self.pedido and time.time() - self.pedido.criado > TEMPO_PEDIDO_NOME:
            self.pedido = None
            self.vigia.concluir_pedido(None)
            self.janela.escrever("sistema", "Cadastro cancelado: ninguém disse o nome a tempo.")

    # ------------------------------ eventos do rosto ------------------------------
    def _definir_usuario(self, pessoa: Pessoa | None):
        self.usuario = pessoa
        self.cerebro.memoria.usuario = pessoa.nome if pessoa else None
        if pessoa is None:
            self.janela.definir_pessoa("USUÁRIO: NINGUÉM NA CÂMERA", COR_NINGUEM)
        elif pessoa.dono:
            self.janela.definir_pessoa(f"USUÁRIO: {pessoa.nome} (DONO)", COR_DONO)
        else:
            self.janela.definir_pessoa(f"USUÁRIO: {pessoa.nome}", COR_PESSOA)

    def _tratar_facial(self, tipo: str, dado):
        if tipo == "conhecido":
            pessoa, saudar = dado
            self.pedido = None
            self._definir_usuario(pessoa)
            if saudar:
                self._dizer(f"Olá, {pessoa.nome}! " +
                            ("Bem-vindo de volta." if pessoa.dono else "Em que posso ajudar?"))
        elif tipo == "desconhecido":
            self.pedido = dado
            self._definir_usuario(None)
            self.janela.definir_pessoa("USUÁRIO: VISITANTE", COR_VISITANTE)
            if dado.dono:
                self._dizer("Olá! Eu sou a Elis e ainda não tenho um dono cadastrado. Qual é o seu nome?")
            else:
                self._dizer("Olá! Ainda não conheço você. Qual é o seu nome?")
        elif tipo == "ausente":
            self._definir_usuario(None)

    def _concluir_cadastro(self, texto: str):
        nome = extrair_nome(texto)
        if nome is None:
            self._dizer("Não entendi o seu nome. Pode repetir?")
            return
        pedido = self.pedido
        pessoa = self.banco.cadastrar(nome, pedido.dono, pedido.vetores, pedido.foto)
        self.pedido = None
        self.vigia.concluir_pedido(pessoa)
        self._definir_usuario(pessoa)
        if pessoa.dono:
            self._dizer(f"Prazer, {nome}! A partir de agora você é o meu dono.")
        else:
            self._dizer(f"Prazer, {nome}! Vou me lembrar de você.")

    # ------------------------------ roteamento do texto ------------------------------
    def _tratar(self, texto: str):
        norm = normalizar(texto)

        if PADRAO_SAIDA.search(norm):
            self._dizer("Até logo!")
            self.encerrar()
            return

        if self.pedido is not None:          # a próxima frase é a resposta "qual é o seu nome?"
            self._concluir_cadastro(texto)
            return

        if PADRAO_ESQUECER.search(norm):
            self._esquecer_usuario()
            return

        if PADRAO_QUEM_SOU.search(norm):
            if self.usuario:
                self._dizer(f"Você é {self.usuario.nome}" + (", meu dono." if self.usuario.dono else "."))
            else:
                self._dizer("Não estou reconhecendo ninguém na câmera agora.")
            return

        if self._renomear_usuario(texto, norm):
            return

        achado = self.ferramentas.identificar(texto)
        if achado:
            self._usar_ferramenta(texto, *achado)
            return

        if PADRAO_COMANDO.search(norm) and len(norm.split()) <= 8:
            # Parece um pedido para abrir algo, mas nenhuma ferramenta entendeu: não deixa o modelo inventar
            self._dizer("Não entendi o comando. Tente, por exemplo: abra o YouTube.")
            return

        self.janela.definir_estado("pensando")
        if PADRAO_VISAO.search(norm):
            if not self.camera.ligada:
                self._dizer("A câmera está desligada. Ligue-a no botão ao lado e peça de novo.")
                return
            imagem = self.camera.frame_jpg()
            if imagem is None:
                self._dizer("Não consegui capturar a imagem da câmera.")
                return
            self._falar_em_streaming(self.cerebro.ver_stream(texto, imagem))
        else:
            self._falar_em_streaming(self.cerebro.responder_stream(texto))

    def _falar_em_streaming(self, pedacos) -> str:
        """Mostra o texto no chat conforme o modelo escreve e fala cada frase, sem a fala alcançar o texto.

        Se o modelo escreve mais devagar do que a Elis fala, a voz desacelera um pouco e, se preciso,
        a fala espera juntar texto antes de começar (ver ControleDeFluidez).
        """
        self.boca.iniciar_resposta()
        separador, fluidez = SeparadorFrases(), ControleDeFluidez()
        partes, retidas = [], []               # retidas: frases prontas que ainda não foram para a voz
        chars_total, velocidade_modelo = 0, 0.0
        inicio = time.perf_counter()
        t_primeiro = primeira_frase = tempo_total = None
        liberou, fator_usado = False, 1.0

        def liberar():
            nonlocal liberou, primeira_frase, fator_usado
            if not retidas:
                return
            if not liberou:
                liberou = True
                primeira_frase = time.perf_counter() - inicio
                self.janela.definir_estado("falando")
            fator_usado = fluidez.fator_velocidade(chars_total, time.perf_counter() - t_primeiro)
            for frase in retidas:
                self.boca.enfileirar(frase, fator_usado)
            retidas.clear()

        try:
            self.janela.iniciar_mensagem("elis")
            try:
                for pedaco in pedacos:
                    agora = time.perf_counter()
                    if t_primeiro is None:
                        t_primeiro = agora
                    partes.append(pedaco)
                    chars_total += len(pedaco)
                    self.janela.acrescentar_mensagem(pedaco)
                    retidas.extend(separador.alimentar(pedaco))
                    if retidas and (liberou or fluidez.deve_liberar(
                            sum(len(f) for f in retidas), chars_total, agora - t_primeiro)):
                        liberar()
                resto = separador.resto()
                if resto:
                    retidas.append(resto)
                liberar()
                tempo_total = time.perf_counter() - inicio
                if t_primeiro is not None:
                    velocidade_modelo = chars_total / max(time.perf_counter() - t_primeiro, 0.1)
            finally:
                self.janela.fechar_mensagem()
            if tempo_total is not None:
                self._mostrar_tempos(tempo_total, primeira_frase, "resposta completa")
        finally:
            self.boca.esperar()          # só libera o microfone depois que ela terminar de falar
            self._mostrar_voz(velocidade_modelo, fator_usado)
        return "".join(partes).strip()

    def _mostrar_voz(self, velocidade_modelo: float, fator: float):
        """Diagnóstico da fala: motor de voz, velocidade do modelo e pausas no meio da resposta."""
        if not MOSTRAR_TEMPOS:
            return
        pausas = self.boca.pegar_pausas()
        texto = ", ".join(f"{d:.1f}s ({m})" for m, d in pausas) if pausas else "nenhuma"
        self.janela.escrever("sistema", f"[voz] {self.boca.motor} | modelo escreve {velocidade_modelo:.0f} car/s | "
                                        f"fala a {fator * 100:.0f}% | pausas: {texto}")

    def _mostrar_tempos(self, segundos: float, primeira_frase: float | None = None,
                        rotulo: str = "modelo/ferramenta"):
        """Diagnóstico: mostra no chat onde o tempo da resposta foi gasto."""
        if not MOSTRAR_TEMPOS:
            return
        partes = []
        if self.ouvidos.ultimo_stt is not None:
            partes.append(f"transcrição {self.ouvidos.ultimo_stt:.1f}s")
            self.ouvidos.ultimo_stt = None
        if primeira_frase is not None:
            partes.append(f"1ª frase {primeira_frase:.1f}s")
        partes.append(f"{rotulo} {segundos:.1f}s")
        self.janela.escrever("sistema", "[tempos] " + " | ".join(partes))

    def _usar_ferramenta(self, texto: str, ferramenta, args: dict):
        recusa = self.permissoes.verificar(ferramenta, self.usuario)
        if recusa:
            self.janela.escrever("sistema", f"ACESSO NEGADO: '{ferramenta.nome}' é exclusivo do dono.")
            self._dizer(recusa)
            return
        self.janela.definir_estado("pensando")
        inicio = time.perf_counter()
        resultado = ferramenta.executar(args)
        self._mostrar_tempos(time.perf_counter() - inicio)
        if resultado.exibir:
            self.janela.escrever("sistema", resultado.exibir)
        self.cerebro.memoria.registrar(texto, resultado.fala)   # para ela lembrar do que fez
        self._dizer(resultado.fala)

    def _renomear_usuario(self, texto: str, norm: str) -> bool:
        """'Mude meu nome para Ana' / 'me chame de Ana'. Devolve True se o pedido era esse."""
        achou = PADRAO_RENOMEAR.search(norm) or PADRAO_ME_CHAME.search(norm)
        if not achou:
            return False
        if self.usuario is None:
            self._dizer("Não sei quem você é no momento, então não consigo mudar o seu nome.")
            return True
        if achou.group(1) is None:
            self._dizer("Qual nome você quer usar? Diga, por exemplo: mude meu nome para Tiago.")
            return True
        base = texto.strip()
        trecho = (base if len(base) == len(norm) else norm)[achou.start(1):].strip(" .,!?")
        novo = extrair_nome(trecho)
        if novo is None:
            self._dizer("Não entendi o novo nome. Pode repetir?")
            return True
        pessoa = self.banco.renomear(self.usuario.id, novo)
        self.vigia.atualizar(pessoa)
        self._definir_usuario(pessoa)
        self._dizer(f"Pronto! A partir de agora vou te chamar de {novo}.")
        return True

    def _esquecer_usuario(self):
        if self.usuario is None:
            self._dizer("Não sei quem você é no momento, então não tenho o que apagar.")
            return
        pessoa = self.usuario
        self.banco.remover(pessoa.id)
        self.vigia.esquecer(pessoa)
        self._definir_usuario(None)
        self._dizer("Pronto, apaguei o seu rosto e o seu cadastro.")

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

        self.vigia.iniciar()
        threading.Thread(target=self._loop_voz, daemon=True).start()
        threading.Thread(target=self._loop_processamento, daemon=True).start()
        self.janela.mainloop()


if __name__ == "__main__":
    Assistente().iniciar()
