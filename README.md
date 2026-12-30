# Rucoy Stat Trainer (Macro)

Macro de automação e visão computacional em Python para **Rucoy Online**.

## Arquivos principais

- `macro.py` — interface gráfica (GUI) e ponto de entrada do macro.
- `engine.py` — motor de decisão, ações e lógica de treino/farm.
- `vision.py` — análise de frames e detecção visual na tela.
- `nav_grid.py` — navegação e controle de grade/corredores.
- `tile_templates.py` — carregamento e comparação de templates de tiles (`templates/`).
- `win32_io.py` — captura de tela e envio de comandos em segundo plano no Windows.
- `adb_io.py` — integração via ADB.
- `monitor.py` — monitoramento de status e eventos.
- `config.json` — configurações salvas do macro.
- `Iniciar_Macro.bat` — atalho para abrir o macro no Windows.

## Como executar

Dê um duplo clique em `Iniciar_Macro.bat` ou rode no terminal:

```bash
python macro.py
```

## Como publicar uma nova versão

```bash
git add .
git commit -m "Descreva o que mudou na nova versao"
git tag -a v1.1.0 -m "v1.1.0 - Resumo das mudancas"
git push --follow-tags
```
