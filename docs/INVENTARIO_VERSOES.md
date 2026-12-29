# Inventário de Versões Legadas vs. Versão Definitiva

Este documento mapeia todas as pastas históricas encontradas na pasta de pesquisa original (`IC/`) e explica qual versão foi selecionada para compor este repositório organizado da dissertação de mestrado (UERJ, 2023).

## Resumo por Etapa da Dissertação

| Etapa | Versão Definitiva (Usada na Dissertação) | Local neste Repositório | Versões Antigas / Descartadas |
| :--- | :--- | :--- | :--- |
| **Cap. 1 — Pré-processamento MATLAB (MMQ + cvxEDA)** | `adsp/matlab/eda_read/EDAcvx/` (`MMQCVX.m` mai/2023, `EDACvxEda.m` jan/2023, `cvxEDA.m`) e `EDA_MMQ/` | `01_preprocessamento_matlab/` | `adsp/matlab/eda_read/EDA/` (2021), `PV/Teste_Python_EDA_MMQ/` |
| **Cap. 2 e 3 — Motor MP + RNA (Python)** | `adsp_py/` (`Decomp.py` de 05/05/2023, `Dictionary.py`, `PanelFiles.py`, `AtomClass.py`, `readSBA.py`) | `02_decomposicao_python/` | `adsp_py(fast)/` (jan/2022), `Thalia_test/` (apenas venv + `requirements.txt` de mai/2025) |
| **Cap. 2 — Motor MP (C++)** | `adsp_PV/` (`dictionary.cpp` de 20/10/2022, com Bateman, Sigmoide, Chi2 e Gabor) | `03_decomposicao_cpp/` | `adsp_TeseMichel/` (2016–2019), `adsp/`, `adsp/ADSP_C/` (2019), `adsp_Win/` |
| **Cap. 2 — Análise de Discretização e Dicionários** | `Testes_Mestrado/Decomp/EDA_cvxBate/` (`Chasperi` = Dicionário Base; `Ajustado` = Dicionário Ajustado) | `dados/configuracoes/` e `05_avaliacao_resultados/` | `Testes_Mestrado/Decomp/EDA_mmq/`, `EDA_cvx/`, `PV/Teste_Mestrado/` |
| **Cap. 3.2–3.4 — Dataset e Treinamento das RNAs** | `Testes_Mestrado/Classification/` (`genStructBookDF2csv.ipynb`, `Model_Training - *_128.ipynb`, `ModelNet*_128.h5`, `scalerParamsComp*.pkl`) | `04_treinamento_classificacao/` e `modelos_treinados/` | `adsp_py/Python/Model_Training.ipynb` (2022), `ModelNetOrig*.h5`, `Net1..3.h5` (2021) |
| **Cap. 3.5 — Decomposição MP + RNA e Avaliação SNR** | `Testes_Mestrado/Decomp_ML/` (`Caso70/90/95/97` Geral/Gabor, `CasoAleatorio`, `Results_DecompML.ipynb`) | `02_decomposicao_python/rodar_experimentos.py` e `05_avaliacao_resultados/` | Testes avulsos na raiz de `adsp_py/` |

## Detalhamento das Pastas Legadas (Preservadas Localmente no Backup)

- **`adsp_TeseMichel/`**: Base original em C++ da tese de doutorado do Prof. Dr. Michel Pompeu Tcheou (sinais elétricos e áudio).
- **`adsp/` e `adsp/ADSP_C/`**: Adaptações iniciais de 2019–2021 em C++ (sem as atualizações de 2022 em `dictionary.cpp`). A subpasta `adsp/matlab/eda_read/` continha os scripts MATLAB mais atuais de 2023.
- **`adsp_PV/`**: Versão C++ mais atual (outubro de 2022), utilizada para validar os subdicionários de Bateman, Sigmoide-Exponencial, Chi-Quadrado e Gabor em C++ antes da consolidação do pipeline em Python.
- **`adsp_py(fast)/`**: Snapshot intermediário de janeiro de 2022 da portabilidade para Python.
- **`adsp_py/`**: Versão Python definitiva de maio de 2023, invocada por todos os `.bat` em `Testes_Mestrado/Decomp/EDA_cvxBate/AllDics/Ajustado/` e usada no Capítulo 3.5.
- **`Testes_Mestrado/`**: Pasta contendo os resultados finais da dissertação (CSVs, `.sba`, modelos `.h5`, scalers `.pkl`, notebooks e figuras).
- **`Thalia_test/`**: Tentativa posterior (maio/2025) de recriar o ambiente virtual Python (`requirements.txt`).
- **`PV/`**: Material anterior de Iniciação Científica (SEMIC 2019), TCC (2020) e testes de comparação C++ vs. Python (out/2022).
