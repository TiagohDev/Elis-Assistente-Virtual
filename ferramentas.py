"""Ferramentas da Elis e controle de permissões.

Cada ferramenta é uma classe que (1) reconhece o pedido por regex e (2) o executa.
O roteamento é feito pelo código, e não pelo modelo de linguagem, para ser previsível.
Por padrão, todas as ferramentas são exclusivas do dono.
"""
import os
import re
import subprocess
import time
import webbrowser
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

from config import normalizar


@dataclass
class Resultado:
    fala: str                      # o que a Elis diz (voz + chat)
    exibir: str | None = None      # texto extra só para a tela (código, fontes...)


def _fatia(original: str, norm: str, inicio: int) -> str:
    """Recorta o texto original (com acentos) alinhado à posição achada no texto normalizado."""
    base = original if len(original) == len(norm) else norm
    return base[inicio:].strip(" .,!?")


class Ferramenta(ABC):
    nome = "ferramenta"
    somente_dono = True

    @abstractmethod
    def reconhecer(self, original: str, norm: str) -> dict | None:
        """Devolve os argumentos se o pedido for desta ferramenta; senão, None."""

    @abstractmethod
    def executar(self, args: dict) -> Resultado: ...


# Aceita até 4 palavras antes do verbo ("elis, por favor, pode abrir...") e ignora perguntas ("como abrir...")
_PREFIXO = r"^(?!como\b|por que\b|porque\b|o que\b|quando\b|qual\b|quem\b)(?:\w+\W+){0,4}?"


class Locais:
    """Traduz 'na área de trabalho', 'em documentos' ou um caminho digitado em uma pasta real.

    Segurança: só permite pastas dentro do usuário do Windows ou do workspace, e nunca AppData.
    """

    ALIAS = (  # (padrão no texto, pastas candidatas dentro do usuário, como a Elis fala)
        (r"\b(?:area de trabalho|desktop)\b",
         ("OneDrive/Desktop", "Desktop", "OneDrive/Área de Trabalho", "Área de Trabalho"),
         "na área de trabalho"),
        (r"\bdocumentos\b", ("OneDrive/Documents", "Documents", "OneDrive/Documentos", "Documentos"),
         "na pasta Documentos"),
        (r"\b(?:downloads|baixados)\b", ("Downloads",), "na pasta Downloads"),
        (r"\b(?:workspace|pasta de trabalho)\b", (), "na pasta workspace"),
    )
    CAMINHO = re.compile(r"[A-Za-z]:[\\/][^\s\"']*")

    def __init__(self, workspace: Path, home: Path | None = None):
        self.workspace = Path(workspace)
        self.home = Path(home) if home else Path.home()

    def _permitido(self, pasta: Path) -> bool:
        if "appdata" in {p.lower() for p in pasta.parts}:
            return False
        for raiz in (self.home, self.workspace):
            try:
                pasta.resolve().relative_to(raiz.resolve())
                return True
            except ValueError:
                continue
        return False

    def resolver(self, original: str, norm: str) -> tuple[Path | None, str | None, str | None]:
        """Devolve (pasta, descrição falada, erro). Tudo None = nenhum local foi citado."""
        achou = self.CAMINHO.search(original)
        if achou:
            pasta = Path(achou.group(0))
            if not self._permitido(pasta):
                return None, None, "Só posso criar arquivos dentro da sua pasta de usuário ou do workspace."
            return pasta, f"em {pasta}", None
        for padrao, candidatos, descricao in self.ALIAS:
            if re.search(padrao, norm):
                if not candidatos:
                    return self.workspace, descricao, None
                pasta = next((self.home / c for c in candidatos if (self.home / c).exists()),
                             self.home / candidatos[0])
                return pasta, descricao, None
        return None, None, None


class AbrirPrograma(Ferramenta):
    """Abre apenas programas de uma lista autorizada."""

    nome = "abrir programa"
    PADRAO = re.compile(_PREFIXO + r"(?:abr\w*|execut\w+|inici\w+|rode|rodar)\s+(.+)$")
    # nome -> (apelidos, alvo passado ao comando "start" do Windows)
    PROGRAMAS = {
        "spotify": (("spotify",), "spotify:"),
        "navegador": (("navegador", "browser", "internet"), None),
        "chrome": (("chrome", "google chrome"), "chrome"),
        "edge": (("edge",), "msedge"),
        "bloco de notas": (("bloco de notas", "notepad"), "notepad"),
        "calculadora": (("calculadora",), "calc"),
        "explorador de arquivos": (("explorador de arquivos", "explorador", "explorer"), "explorer"),
        "paint": (("paint",), "mspaint"),
        "word": (("word",), "winword"),
        "excel": (("excel",), "excel"),
        "powerpoint": (("powerpoint", "power point"), "powerpnt"),
    }

    def reconhecer(self, original, norm):
        achou = self.PADRAO.match(norm)
        if not achou:
            return None
        resto, melhor, alias_melhor = achou.group(1), None, ""
        if re.search(r"\bspotify\b", resto) and re.search(r"\b(web|site|navegador|online|player)\b", resto):
            return None   # "spotify web" / "spotify no navegador" é um site: quem trata é o AbrirSite
        for nome, (apelidos, _) in self.PROGRAMAS.items():
            for apelido in apelidos:
                if re.search(rf"\b{re.escape(apelido)}\b", resto) and len(apelido) > len(alias_melhor):
                    melhor, alias_melhor = nome, apelido
        site = AbrirSite.achar_site(resto)
        if site and site[2] not in alias_melhor:
            return None   # pedido cita um site ("youtube no chrome"): quem trata é o AbrirSite
        return {"programa": melhor} if melhor else None   # sem programa conhecido: segue para AbrirSite

    def _iniciar(self, alvo: str):
        subprocess.Popen(["cmd", "/c", "start", "", alvo])

    def executar(self, args):
        nome = args["programa"]
        if os.name != "nt":
            return Resultado("Abrir programas só funciona no Windows.")
        alvo = self.PROGRAMAS[nome][1]
        if alvo is None:
            webbrowser.open("https://www.google.com")
        else:
            self._iniciar(alvo)
        return Resultado(f"Abrindo {nome}.")


class AbrirSite(Ferramenta):
    """Abre sites conhecidos (ou um endereço dito) no navegador padrão e busca no YouTube.

    Também responde quando um pedido de 'abrir' não é nem programa nem site conhecido.
    """

    nome = "abrir site"
    SITES = {
        "youtube": (("youtube",), "https://www.youtube.com"),
        "spotify web": (("spotify web", "spotify no navegador", "spotify online",
                         "web player do spotify", "player web do spotify"), "https://open.spotify.com"),
        "google": (("google",), "https://www.google.com"),
        "gmail": (("gmail",), "https://mail.google.com"),
        "github": (("github",), "https://github.com"),
        "whatsapp web": (("whatsapp web", "whatsapp"), "https://web.whatsapp.com"),
        "netflix": (("netflix",), "https://www.netflix.com"),
        "wikipedia": (("wikipedia",), "https://pt.wikipedia.org"),
    }
    ABRIR = re.compile(_PREFIXO + r"(?:abr\w*|acess\w+|entre|va)\s+"
                       r"(?:(?:para|no|na|ao|em|o|a|site|pagina|do|da)\s+)*(.+)$")
    BUSCA_YOUTUBE = re.compile(_PREFIXO + r"(?:pesquise|pesquisa|pesquisar|busque|buscar|procure|procurar|"
                               r"toque|coloque)\s+(.+?)\s+no\s+youtube$")
    DOMINIO = re.compile(r"\b((?:[a-z0-9-]+\.)+(?:com|org|net|gov|edu|br|io|dev|app|ai)(?:\.[a-z]{2})?)\b")

    NAVEGADORES = {"chrome": ("chrome", "Chrome"), "edge": ("msedge", "Edge"), "firefox": ("firefox", "Firefox")}

    @classmethod
    def achar_site(cls, texto: str):
        """Procura um site conhecido (ou um endereço) no texto. Devolve (nome, url, trecho achado) ou None."""
        melhor, tamanho = None, 0
        for nome, (apelidos, url) in cls.SITES.items():
            for apelido in apelidos:
                if re.search(rf"\b{re.escape(apelido)}\b", texto) and len(apelido) > tamanho:
                    melhor, tamanho = (nome, url, apelido), len(apelido)
        if melhor:
            return melhor
        dominio = cls.DOMINIO.search(texto)
        return (dominio.group(1), "https://" + dominio.group(1), dominio.group(1)) if dominio else None

    def reconhecer(self, original, norm):
        busca = self.BUSCA_YOUTUBE.match(norm)
        if busca:
            base = original if len(original) == len(norm) else norm
            consulta = base[busca.start(1):busca.end(1)].strip(" .,!?")
            return self._com_navegador(norm, {
                "url": "https://www.youtube.com/results?search_query=" + quote_plus(consulta),
                "nome": f"o YouTube, buscando {consulta}"})
        achou = self.ABRIR.match(norm)
        if achou:
            site = self.achar_site(achou.group(1))
            if site:
                return self._com_navegador(achou.group(1), {"url": site[1], "nome": site[0]})
        if AbrirPrograma.PADRAO.match(norm):    # verbo de abrir, mas nada conhecido
            return {"desconhecido": True}
        return None

    def _com_navegador(self, texto: str, args: dict) -> dict:
        """Se o pedido diz 'no chrome' / 'no edge', guarda qual navegador usar."""
        for palavra, (comando, nome) in self.NAVEGADORES.items():
            if re.search(rf"\b{palavra}\b", texto):
                return {**args, "navegador": comando, "navegador_nome": nome}
        return args

    def _abrir_url(self, url: str, navegador: str | None) -> bool:
        if navegador and os.name == "nt":
            subprocess.Popen(["cmd", "/c", "start", "", navegador, url])
            return True
        return webbrowser.open(url)

    def executar(self, args):
        if args.get("desconhecido"):
            programas = ", ".join(AbrirPrograma.PROGRAMAS)
            sites = ", ".join(self.SITES)
            return Resultado(f"Não conheço esse programa ou site. Programas: {programas}. Sites: {sites}.")
        if not self._abrir_url(args["url"], args.get("navegador")):
            return Resultado("Não consegui abrir o navegador. Verifique se há um navegador padrão configurado.")
        onde = f" no {args['navegador_nome']}" if args.get("navegador_nome") else ""
        return Resultado(f"Abrindo {args['nome']}{onde}.")


class CriarScript(Ferramenta):
    """Pede o código ao modelo e salva em um arquivo. Nunca executa o código."""

    nome = "criar script"
    PADRAO = re.compile(r"\b(?:crie|cria|criar|gere|gera|gerar|escreva|escreve|escrever|faca|fazer)\b"
                        r".*\b(?:script|programa|codigo)\b")
    LINGUAGENS = (  # (padrão no texto, nome da linguagem, extensão)
        (r"\bjavascript\b|\bjava script\b|\bjs\b", "JavaScript", ".js"),
        (r"\bjava\b", "Java", ".java"),
        (r"\bhtml\b", "HTML", ".html"),
        (r"\bsql\b", "SQL", ".sql"),
        (r"\bpython\b", "Python", ".py"),
    )

    def __init__(self, cerebro, locais: Locais):
        self._cerebro = cerebro
        self._locais = locais

    def reconhecer(self, original, norm):
        if not self.PADRAO.search(norm):
            return None
        for padrao, linguagem, extensao in self.LINGUAGENS:
            if re.search(padrao, norm):
                break
        else:
            linguagem, extensao = "Python", ".py"
        pasta, descricao, erro = self._locais.resolver(original, norm)
        return {"pedido": original, "linguagem": linguagem, "extensao": extensao,
                "slug": re.sub(r"[^a-z0-9]+", "_", norm)[:30].strip("_") or "script",
                "pasta": pasta, "descricao": descricao, "erro": erro}

    @staticmethod
    def _limpar(resposta: str) -> str:
        bloco = re.search(r"```[\w+#-]*\n(.*?)```", resposta, re.DOTALL)
        return (bloco.group(1) if bloco else resposta).strip() + "\n"

    def executar(self, args):
        if args["erro"]:
            return Resultado(args["erro"])
        sistema = (f"Você é um programador experiente. Responda APENAS com o código {args['linguagem']} "
                   "completo, com comentários em português, dentro de um único bloco de código. "
                   "Sem explicações antes ou depois.")
        resposta = self._cerebro.provedor.conversar(
            [{"role": "system", "content": sistema}, {"role": "user", "content": args["pedido"]}])
        codigo = self._limpar(resposta)
        pasta = args["pasta"] or self._locais.workspace
        pasta.mkdir(parents=True, exist_ok=True)
        arquivo = pasta / f"{args['slug']}_{time.strftime('%Y%m%d_%H%M%S')}{args['extensao']}"
        arquivo.write_text(codigo, encoding="utf-8")
        onde = args["descricao"] or "na pasta workspace"
        return Resultado(f"Pronto! Criei o arquivo {arquivo.name} {onde}. O código está na tela.",
                         exibir=f"Arquivo salvo em: {arquivo}\n\n{codigo}")


class CriarArquivo(Ferramenta):
    """Cria um arquivo de texto ou de código, em um local escolhido, sem sobrescrever nada."""

    nome = "criar arquivo"
    EXTENSOES = {".txt", ".md", ".py", ".js", ".html", ".css", ".json", ".csv", ".java", ".sql"}
    PADRAO = re.compile(r"\b(?:crie|cria|criar|gere|gera|gerar|faca|fazer|salve|salvar)\b.*\barquivo\b")
    NOME = re.compile(r"\b(?:chamado|chamada|nomeado|nomeada|com o nome|de nome)\s+(.+?)"
                      r"(?=\s+(?:na|no|em|dentro|com|contendo|escrevendo|e escreva|e coloque)\b|$)")
    CONTEUDO = re.compile(r"\b(?:com o texto|com o conteudo|com a frase|contendo|escrevendo|"
                          r"e escreva|e coloque)\s+(.+)$")

    def __init__(self, locais: Locais):
        self._locais = locais

    def reconhecer(self, original, norm):
        if not self.PADRAO.search(norm):
            return None
        base = original if len(original) == len(norm) else norm
        conteudo, cabeca, cabeca_norm = "", base, norm
        achou = self.CONTEUDO.search(norm)
        if achou:   # o que vem depois de "com o texto" é conteúdo, não deve ser lido como local
            conteudo = base[achou.start(1):].strip().strip("\"'“”")
            cabeca, cabeca_norm = base[:achou.start()], norm[:achou.start()]
        nome_achado = self.NOME.search(cabeca_norm)
        nome = base[nome_achado.start(1):nome_achado.end(1)] if nome_achado else "novo arquivo"
        nome = re.sub(r"\s+ponto\s+", ".", nome.strip(" .,!?"))
        nome = re.sub(r"[^\w.\-]+", "_", nome).strip("_") or "novo_arquivo"
        if not Path(nome).suffix:
            nome += ".txt"
        pasta, descricao, erro = self._locais.resolver(cabeca, cabeca_norm)
        if not erro and Path(nome).suffix.lower() not in self.EXTENSOES:
            erro = ("Por segurança, só crio arquivos de texto e de código: "
                    + ", ".join(sorted(self.EXTENSOES)) + ".")
        return {"nome": nome, "conteudo": conteudo, "pasta": pasta, "descricao": descricao, "erro": erro}

    def executar(self, args):
        if args["erro"]:
            return Resultado(args["erro"])
        pasta = args["pasta"] or self._locais.workspace
        pasta.mkdir(parents=True, exist_ok=True)
        destino, n = pasta / args["nome"], 1
        while destino.exists():     # nunca sobrescreve: acrescenta _1, _2...
            destino = pasta / f"{Path(args['nome']).stem}_{n}{Path(args['nome']).suffix}"
            n += 1
        destino.write_text(args["conteudo"], encoding="utf-8")
        onde = args["descricao"] or "na pasta workspace"
        return Resultado(f"Pronto! Criei o arquivo {destino.name} {onde}.",
                         exibir=f"Arquivo salvo em: {destino}")


class PesquisarWeb(Ferramenta):
    """Busca na internet (DuckDuckGo) e pede ao modelo um resumo falado dos resultados."""

    nome = "pesquisar na internet"
    PADRAO = re.compile(_PREFIXO + r"(?:pesquise|pesquisa|pesquisar|busque|buscar|procure|procurar)\s+"
                        r"(?:(?:na|no|pela|pelo)\s+(?:internet|web|google|net)\s+)?"
                        r"(?:(?:sobre|por|a respeito de|acerca de)\s+)?(.+)$")

    def __init__(self, cerebro):
        self._cerebro = cerebro

    def reconhecer(self, original, norm):
        achou = self.PADRAO.match(norm)
        return {"consulta": _fatia(original, norm, achou.start(1))} if achou else None

    def _buscar(self, consulta: str) -> list[dict]:
        from ddgs import DDGS
        return list(DDGS().text(consulta, region="br-pt", max_results=5))

    def executar(self, args):
        consulta = args["consulta"]
        try:
            resultados = self._buscar(consulta)
        except Exception:
            return Resultado("Não consegui pesquisar agora. Verifique a conexão com a internet.")
        if not resultados:
            return Resultado("Não encontrei resultados para essa pesquisa.")
        contexto = "\n".join(f"[{i}] {r.get('title', '')}: {r.get('body', '')}"
                             for i, r in enumerate(resultados, 1))
        mensagens = [
            {"role": "system", "content": "Você é a Elis. Responda em português do Brasil, em no máximo "
             "3 frases, sem markdown, usando SOMENTE os resultados de busca fornecidos. "
             "Se eles não responderem, diga que não encontrou."},
            {"role": "user", "content": f"Pergunta: {consulta}\n\nResultados:\n{contexto}"},
        ]
        resposta = self._cerebro.provedor.conversar(mensagens)
        fontes = "\n".join(f"- {r.get('title', '')} ({r.get('href', '')})" for r in resultados)
        return Resultado(resposta, exibir=f"Fontes:\n{fontes}")


class RoteadorFerramentas:
    """Percorre as ferramentas na ordem e devolve a primeira que reconhecer o pedido."""

    def __init__(self, ferramentas: list[Ferramenta]):
        self._ferramentas = list(ferramentas)

    def identificar(self, texto: str):
        original = texto.strip()
        norm = normalizar(original)
        for ferramenta in self._ferramentas:
            args = ferramenta.reconhecer(original, norm)
            if args is not None:
                return ferramenta, args
        return None


class Permissoes:
    """Regra de acesso: ferramentas exclusivas do dono só rodam se o dono estiver na câmera."""

    def verificar(self, ferramenta: Ferramenta, usuario) -> str | None:
        """Devolve None se liberado, ou a mensagem de recusa."""
        if not ferramenta.somente_dono:
            return None
        if usuario is None:
            return ("Não consegui confirmar quem você é. Só o meu dono pode fazer isso, "
                    "e preciso vê-lo pela câmera.")
        if not usuario.dono:
            return f"Desculpe, {usuario.nome}. Só o meu dono pode fazer isso."
        return None
