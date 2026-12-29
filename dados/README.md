# Dados e Configurações

## 1. Sinais Pré-processados (`sinais_eda_cvx/`)
Contém os **20 sinais de atividade eletrodérmica (`edaCvxBate1.wav` a `edaCvxBate20.wav`)**, já filtrados (passa-baixa FIR de ordem 100 com corte em 0,5 Hz) e com a componente fásica extraída pelo algoritmo **cvxEDA** (Capítulo 1 da dissertação), amostrados a **8 Hz**.

- **Sinais 1 a 18**: usados para geração de resíduos de treinamento/validação cruzada (6 folds por paciente).
- **Sinais 19 e 20**: reservados exclusivamente para o conjunto de teste (Seções 3.2.3 e 3.5).

## 2. Base Bruta PhysioNet (Opcional — para reexecutar o Capítulo 1)
Os sinais originais provêm da base pública **Non-EEG Dataset for Assessment of Neurological Status (v1.0.0)** da PhysioNet (Birjandtalab et al., 2016):

- Link oficial: https://physionet.org/content/noneeg/1.0.0/
- Para reexecutar o pré-processamento no MATLAB (`01_preprocessamento_matlab/gerar_sinais_cvxeda.m`), extraia os arquivos `Subject1_AccTempEDA.hea/.dat` até `Subject20_AccTempEDA.hea/.dat` dentro de `dados/physionet_bruto/`.

## 3. Arquivos de Configuração (`configuracoes/`)

| Arquivo | Função |
| :--- | :--- |
| `panelDecomp_MP.dat` | Configuração do Matching Pursuit padrão (`Usa rede = 0`, `Tipo de MP = 3`, 32 iterações). |
| `panelDecomp_ML.dat` | Configuração do Matching Pursuit acelerado por RNA (`Usa rede = 1`, 32 iterações). |
| `panelBlockRange_128.dat` | Janela de 128 amostras com salto de 64 (superposição de 50%, Capítulo 3). |
| `panelBlockRange_512.dat` | Janela de 512 amostras sem superposição (Capítulo 2). |
| `panelDictionary_base.dat` | Dicionário 1 (Base — Tabelas 2 e 3 da dissertação, 4 subdicionários). |
| `panelDictionary_ajustado.dat` | Dicionário Ajustado (Tabela 4 — Bateman, Sigmoide-Exponencial e Gabor, cardinalidade 14× menor). |
