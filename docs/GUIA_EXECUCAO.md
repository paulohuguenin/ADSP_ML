# Guia Passo a Passo de Execução e Reprodução dos Resultados

Este roteiro descreve a ordem completa para reproduzir todos os resultados da dissertação, desde o pré-processamento dos sinais de EDA (Capítulo 1) até a avaliação do seletor de subdicionários via RNA no laço do Matching Pursuit (Capítulo 3.5).

---

## Pré-requisitos do Ambiente

### 1. Python (recomendado: Python 3.9)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Compilador C++ (Opcional — apenas para o motor C++ em `03_decomposicao_cpp/`)
- **Windows**: MinGW-w64 (`g++` 64-bit, ex.: instalado junto com o Code::Blocks ou MSYS2).
- **Linux**: `g++`, `libfftw3-dev`, `libsndfile1-dev`.

### 3. MATLAB (Opcional — os 20 arquivos `.wav` já estão prontos em `dados/sinais_eda_cvx/`)
- MATLAB R2019b+ com *Signal Processing Toolbox* e *Optimization Toolbox*.

---

## Etapa 1 — Pré-processamento dos Sinais de EDA (Capítulo 1)

> **Atalho:** Os 20 sinais pré-processados (`edaCvxBate1.wav` a `edaCvxBate20.wav`) **já estão incluídos** em `dados/sinais_eda_cvx/`. Você só precisa rodar esta etapa se quiser refazer o Capítulo 1 a partir dos arquivos brutos da PhysioNet.

1. Baixe a base **Non-EEG Dataset for Assessment of Neurological Status (v1.0.0)** da PhysioNet (`https://physionet.org/content/noneeg/1.0.0/`).
2. Extraia os arquivos `Subject1_AccTempEDA.hea/.dat` .. `Subject20_AccTempEDA.hea/.dat` em `dados/physionet_bruto/`.
3. No MATLAB, execute:
   - `01_preprocessamento_matlab/gerar_sinais_cvxeda.m` — aplica filtro FIR passa-baixa (0,5 Hz) e extrai a componente fásica via `cvxEDA`, gerando os `.wav` em `dados/sinais_eda_cvx/`.
   - `01_preprocessamento_matlab/comparar_mmq_cvxeda.m` — reproduz a **Tabela 1** (SNR do MMQ para blocos de 64 a 1024 amostras) e as **Figuras 9 e 10** (comparação MMQ vs. cvxEDA).

---

## Etapa 2 — Decomposição Atômica via Matching Pursuit Padrão (Capítulo 2)

### Opção A — Motor Python (usado na geração final dos datasets da dissertação)

Decompor os 20 sinais com o **Dicionário Ajustado** (Tabela 4 — blocos de 128 amostras, salto de 64, 32 iterações):
```powershell
cd 02_decomposicao_python
python rodar_experimentos.py --modo mp_padrao --sinais 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20
```
Para decompor com o **Dicionário Base** (Tabelas 2 e 3 — blocos de 512 amostras):
```powershell
python rodar_experimentos.py --modo mp_base_512 --sinais 1 2 3 4 5
```
Para um **teste rápido** (2 blocos, 5 iterações no sinal 19):
```powershell
python rodar_experimentos.py --modo mp_padrao --sinais 19 --final-block 2 --max-iter 5
```
Os livros de estruturas (`.sba`) são salvos automaticamente em `saidas/<modo>/`.

### Opção B — Motor C++ (mais rápido para MP padrão sem RNA)

1. Compile o executável (64-bit):
   ```powershell
   cd 03_decomposicao_cpp
   powershell -ExecutionPolicy Bypass -File .\build.ps1
   ```
   *(No Linux, execute `make` dentro de `03_decomposicao_cpp/`.)*
2. Copie `panelDecomp_MP.dat` (como `panelDecomp.dat`), `panelBlockRange_128.dat` (como `panelBlockRange.dat`), `panelDictionary_ajustado.dat` (como `panelDictionary.dat`) e o `.wav` para uma pasta de trabalho e execute:
   ```powershell
   ..\03_decomposicao_cpp\bin\decomp.exe edaCvxBate19.wav
   ```

---

## Etapa 3 — Extração do Conjunto de Dados de Resíduos (Capítulo 3.2)

Gera os arquivos CSV de treinamento (`eda1`–`eda18`) e teste (`eda19`–`eda20`) com resíduos filtrados por média móvel ($k=5$), decimados por fator 2 (64 amostras) e filtrados pelos percentis 70% ($\lambda \ge 0{,}44$), 90% ($\lambda \ge 0{,}66$), 95% ($\lambda \ge 0{,}81$) e 97% ($\lambda \ge 0{,}90$) — tanto para todos os blocos quanto apenas para blocos com SCRs centralizados (Tabela 5):

```powershell
cd 04_treinamento_classificacao
python extrair_dataset_sba.py --sba-dir ..\saidas\mp_padrao --out-dir .\datasets_csv
```

---

## Etapa 4 — Treinamento e Validação do Classificador RNA (Capítulos 3.3 e 3.4)

> **Atalho:** Os modelos treinados finais da dissertação (`ModelNet70_128.h5`, `ModelNet90_128.h5`, `ModelNet95_128.h5`, `ModelNet97_128.h5`) e seus `StandardScaler` (`scalerParamsComp*.pkl`) **já estão salvos** em `modelos_treinados/`.

Para treinar novamente um classificador ternário (Gabor / Bateman / Sigmoide) com *undersampling* por taxa de aproximação e validação cruzada 6-folds por paciente (`GroupKFold`):

```powershell
cd 04_treinamento_classificacao
python treinar_classificador.py `
    --train-csv .\datasets_csv\dataFrame_res_filt_RedByApp97_128.csv `
    --test-csv  .\datasets_csv\dataFrame_res_filt_RedByApp97_128_TestData.csv `
    --percentil 97 `
    --out-dir   .\modelos_novos
```

Para classificadores binários (Seções 3.4.1.2 e 3.4.2.2), informe `--classes` (ex.: `--classes 4 6` para Gabor/Bateman, `--classes 6 7` para Bateman/Sigmoide, `--classes 4 7` para Gabor/Sigmoide).

---

## Etapa 5 — Decomposição MP Acelerada por RNA e Avaliação de SNR (Capítulo 3.5)

Execute os cenários das **Figuras 51 e 52** nos sinais de teste (`19` e `20`):

```powershell
cd 02_decomposicao_python
python rodar_experimentos.py --modo mp_padrao     --sinais 19 20
python rodar_experimentos.py --modo caso70_geral  --sinais 19 20
python rodar_experimentos.py --modo caso90_geral  --sinais 19 20
python rodar_experimentos.py --modo caso95_geral  --sinais 19 20
python rodar_experimentos.py --modo caso97_geral  --sinais 19 20
python rodar_experimentos.py --modo caso95_gabor  --sinais 19 20
python rodar_experimentos.py --modo caso97_gabor  --sinais 19 20
python rodar_experimentos.py --modo aleatorio     --sinais 19 20
```

Por fim, gere as curvas comparativas de SNR médio por iteração:

```powershell
cd ..\05_avaliacao_resultados
python avaliar_decomp_ml.py --saidas-root ..\saidas --sinais 19 20 --out-img .\snr_comparativo.png
```

---

## Referência dos Códigos de Subdicionário (`dicType`)

| Código | Subdicionário | Classe na RNA (Ternária) |
| :---: | :--- | :---: |
| `4` | Gabor (Gaussiana não modulada) | `0` |
| `6` | Bateman (bi-exponencial) | `1` |
| `7` | Sigmoide-Exponencial | `2` |
| `8` | Chi-Quadrado (descartado após Cap. 2.9.5) | — |
| `3` / `5` | Impulso / Triangular (legado) | — |
