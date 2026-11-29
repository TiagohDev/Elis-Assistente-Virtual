# 💠 Elis — Assistente Virtual Inteligente

> **Elis** é uma assistente virtual inteligente inspirada no *JARVIS*, desenvolvida em Python com arquitetura orientada a objetos (POO). Projetada para rodar prioritariamente de forma local, ela combina visão computacional, síntese e reconhecimento de voz, automação de sistema e modelos de linguagem avançados (LLMs).

## ✨ Funcionalidades Principais

* **🗣️ Interação Multimodal (Voz e Texto):** Escuta comandos de voz continuamente (com detecção de atividade vocal - VAD) e responde em áudio natural, além de contar com um chat integrado na interface.
* **👁️ Visão Computacional & Reconhecimento Facial:**
  * Identifica o administrador (dono) do sistema pelo rosto.
  * Cadastra novos visitantes dinamicamente (perguntando e salvando o nome localmente).
  * Analisa o ambiente e descreve objetos através da webcam sob demanda.
* **🔐 Controle de Acesso e Segurança:** Apenas o administrador autenticado facialmente tem permissão para executar ações críticas no sistema (abrir programas, criar scripts e realizar pesquisas web). Visitantes recebem alertas de restrição.
* **🖥️ Interface Estilo JARVIS:**
  * Núcleo/Reator animado que muda de cor e pulsação conforme o estado da assistente (*Espera*, *Ouvindo*, *Pensando*, *Falando*).
  * Monitoramento em tempo real de uso de **CPU** e **Memória RAM**.
  * Controles rápidos para ativar/desativar microfone e câmera.
* **🧠 Arquitetura Híbrida (Local-First):** Utiliza modelos locais via **Ollama** para máxima privacidade e custo zero, com suporte estruturado para fallback em nuvem (Google Gemini).

## 🏗️ Arquitetura do Projeto (POO)

O sistema foi modularizado seguindo os princípios de **Responsabilidade Única**, **Encapsulamento**, **Composição** e **Polimorfismo**:

```text
Elis/
├── main.py          # Classe Assistente: O "sistema nervoso" que orquestra threads, filas e roteamento.
├── cerebro.py       # Classes Cerebro, ProvedorIA (abstrata), ProvedorOllama e Memoria (deque volátil).
├── voz.py           # Classes Ouvidos (Whisper + sounddevice) e Boca (pyttsx3 / SAPI5).
├── camera.py        # Classe Camera: Captura contínua em thread dedicada e visão computacional.
├── interface.py     # Classes JanelaPrincipal, ReatorJarvis e MonitorSistema (Tkinter + psutil).
├── config.py        # Centralização de modelos, sensibilidade de áudio, cores e palavras-chave.
└── requirements.txt # Dependências do projeto.
```

## 🛠️ Stack Tecnológica

* **Linguagem:** Python 3.12
* **Interface Gráfica:** `Tkinter` (Canvas animado a ~30 FPS) + `psutil` (telemetria de hardware)
* **Cérebro (LLM & Visão):** `Ollama` rodando **Llama 3.1 (8B)** para conversação e **LLaVA** para análise de imagens
* **Audição (STT):** `sounddevice` (captura de áudio com pré-buffer e cálculo de RMS) + `faster-whisper` (transcrição otimizada em `int8`)
* **Fala (TTS):** `pyttsx3` (síntese offline via SAPI5 do Windows)
* **Visão:** `OpenCV` (`cv2`)
* **Concorrência:** `threading` e `queue.Queue` para evitar travamentos na interface gráfica durante o processamento da IA

## 🚀 Como Instalar e Executar

### 1. Pré-requisitos

* **Python 3.12** instalado.
* **Ollama** instalado e em execução no sistema ([baixar aqui](https://ollama.com/)).
* *Nota para usuários Windows:* Evite clonar o repositório dentro de pastas sincronizadas (como OneDrive) para prevenir conflitos com DLLs nativas (`ctranslate2`). Recomenda-se usar um caminho curto, como `C:\Elis`.

### 2. Baixar os Modelos de IA

No terminal, baixe os modelos utilizados pela Elis:

```bash
ollama pull llama3.1
ollama pull llava
```

### 3. Configurar o Ambiente Virtual

```bash
# Clone o repositório
git clone https://github.com/seu-usuario/elis-assistente.git
cd elis-assistente

# Crie e ative o ambiente virtual
python -m venv venv
venv\Scripts\activate  # No Windows
# source venv/bin/activate  # No Linux/Mac

# Instale as dependências
pip install sounddevice numpy faster-whisper pyttsx3 opencv-python ollama psutil
```

### 4. Iniciar a Assistente

```bash
python main.py
```

## 🎮 Comandos Rápidos (Exemplos)

| Gatilho / Ação | O que a Elis faz |
| :--- | :--- |
| *"Olhe isso" / "Veja" / "O que é isso?"* | Captura o frame atual da webcam e descreve o que está vendo via LLaVA. |
| *"Abrir [programa]"* | Inicia softwares instalados no computador *(restrito ao dono)*. |
| *"Pesquisar por [termo]"* | Busca informações atualizadas na internet *(restrito ao dono)*. |
| *"Criar script para [tarefa]"* | Gera e salva scripts automatizados localmente *(restrito ao dono)*. |
| *"Tchau" / "Desligar"* | Encerra as threads com segurança e fecha a aplicação. |

## 🛡️ Privacidade e LGPD

Os dados biométricos (embeddings faciais de usuários conhecidos) e o histórico recente de conversas são armazenados **exclusivamente de forma local** na máquina do usuário, contando com comandos nativos para exclusão imediata de registros.

## 👨‍💻 Autor

Desenvolvido por **Tiago Henrique**.