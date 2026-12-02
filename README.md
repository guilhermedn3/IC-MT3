# ☀️ SolarGuard — diagnóstico de painéis solares

Aplicação web que classifica fotografias de painéis fotovoltaicos em 5 estados:
**Clean**, **Damage**, **Dusty**, **Shading-Obstruction** e **Snow-Covered**.

Projeto de Inteligência Computacional — ISEC, 2026/27 — Meta III
(Guilherme Dias Nunes, João André Braga Mendes).

**Aplicação online:** <https://COLOCAR-AQUI-O-LINK.streamlit.app>

## Modelo

- Base EfficientNetB0 pré-treinada no ImageNet (transfer learning) + rede densa de topo
  (128 neurónios ReLU, dropout 0.2, L2 1e-3), escolhida por otimização de híper-parâmetros
  (PSO, GWO, Random Search, Grid Search), seguida de fine-tuning das últimas 40 camadas.
- Entrada: imagem RGB redimensionada para 224×224; a normalização está dentro do modelo.
- Resultados no conjunto de teste (110 imagens nunca vistas): **accuracy 79,1 %**, **F1-macro 80,7 %**,
  AUC 0,964.

## Funcionalidades

- carregar uma ou várias imagens, ou tirar uma fotografia com a câmara;
- classe prevista, confiança e probabilidades de todas as classes (gráfico e tabela);
- limiar de confiança ajustável (aviso quando a previsão é pouco fiável);
- imagens de exemplo do conjunto de teste;
- histórico das imagens classificadas na sessão, exportável em CSV.

## Estrutura

```
app.py                  aplicação Streamlit
model/                  modelo treinado (.keras) + model_info.json + classes.json
exemplos/               1 imagem de teste por classe
requirements.txt        dependências (TensorFlow só CPU)
.streamlit/config.toml  configuração da aplicação
```

## Executar localmente

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install streamlit==1.67.0 tensorflow==2.22.0 keras==3.15.1 numpy pandas pillow
streamlit run app.py
```

(Em Windows usar `tensorflow`; o `tensorflow-cpu` do requirements.txt destina-se ao servidor Linux.)
