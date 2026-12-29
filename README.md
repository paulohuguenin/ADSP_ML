# Representação de Sinais de Atividade Eletrodérmica (EDA) Usando Decomposições Atômicas com Aceleração via Redes Neurais Artificiais

Repositório oficial organizado da pesquisa de Mestrado em Engenharia Eletrônica (**PEL / UERJ**, 2023):

> **Autor:** Paulo Victor Martins Rosa Huguenin de Lima  
> **Orientadores:** Prof. Dr. Michel Pompeu Tcheou e Prof. Dr. Lisandro Lovisolo  
> **Instituição:** Universidade do Estado do Rio de Janeiro (UERJ) — Faculdade de Engenharia

---

## Visão Geral do Projeto

Sinais biomédicos de **Atividade Eletrodérmica (EDA)** possuem uma componente lenta (**tônica / SCL**) e picos rápidos associados a estímulos psicofisiológicos (**fásica / SCRs**). Esta pesquisa investiga a representação esparsa da componente fásica via algoritmo **Matching Pursuit (MP)** utilizando um dicionário composto por múltiplos subdicionários paramétricos (**Bateman**, **Sigmoide-Exponencial** e **Gabor**).

Como a combinação de múltiplos subdicionários aumenta significativamente o custo computacional do MP, propõe-se um **seletor de subdicionário baseado em Rede Neural Artificial (MLP)** inserido no laço iterativo do algoritmo: a cada iteração, a rede recebe o resíduo filtrado e decimado (64 amostras) e prevê qual subdicionário deve ser pesquisado, reduzindo a complexidade computacional em aproximadamente $1/N_d$ (cerca de 3× para 3 subdicionários) sem perda expressiva de SNR.

```mermaid
flowchart LR
    A["Sinais EDA PhysioNet<br/>(20 pacientes, 8 Hz)"] --> B["Cap. 1: Pré-processamento<br/>FIR Passa-Baixa 0,5 Hz + cvxEDA<br/>(MATLAB)"]
    B --> C["Cap. 2: Decomposição MP<br/>Dicionário Base → Ajustado (14x menor)<br/>(Python / C++)"]
    C --> D["Cap. 3.2: Extração de Resíduos<br/>Filtro Média (k=5) + Decimação (M=2)<br/>CDF Taxa de Aproximação"]
    D --> E["Cap. 3.3-3.4: Treino MLP<br/>Undersampling + StandardScaler<br/>6-Fold GroupKFold por Paciente"]
    E --> F["Cap. 3.5: MP Acelerado por RNA<br/>Seletor no Laço + Chaveamento Gabor<br/>Avaliação de SNR (Sinais 19 e 20)"]
```

---

## Estrutura de Pastas

```text
Mestrado_EDA_MP_RNA/
├── README.md                          # Visão geral e início rápido
├── requirements.txt                   # Dependências Python testadas (Python 3.9)
├── .gitignore
├── docs/
│   ├── GUIA_EXECUCAO.md               # Roteiro detalhado etapa por etapa (Cap. 1, 2 e 3)
│   ├── INVENTARIO_VERSOES.md          # Mapeamento das versões legadas vs. versão definitiva
│   └── CORRECOES_E_BUGS.md            # Relatório completo de erros de compilação/execução corrigidos
├── dados/
│   ├── README.md                      # Instruções da base PhysioNet e arquivos panel*.dat
│   ├── sinais_eda_cvx/                # 20 sinais pré-processados (edaCvxBate1.wav .. edaCvxBate20.wav)
│   └── configuracoes/                 # Templates panelDecomp, panelBlockRange e Dicionários Base/Ajustado
├── modelos_treinados/
│   ├── ternarios_todos_blocos/        # ModelNet{70,90,95,97}_128.h5 + scalerParamsComp{70,90,95,97}.pkl
│   ├── ternarios_centralizados/       # ModelNet95_Centered_128.h5
│   └── binarios/                      # Classificadores binários (Gabor/Bateman, Bateman/Sigmoide)
├── 01_preprocessamento_matlab/        # Cap. 1: scripts MATLAB (cvxEDA, MMQ/OLS, filtro 0,5 Hz)
├── 02_decomposicao_python/            # Cap. 2 e 3: motor MP + RNA corrigido e parametrizado via CLI
├── 03_decomposicao_cpp/               # Cap. 2: motor C++ (adsp_PV) limpo, corrigido e compilável (64-bit)
├── 04_treinamento_classificacao/      # Cap. 3.2-3.4: extração .sba->CSV, treino MLP e notebooks originais
└── 05_avaliacao_resultados/           # Cap. 2 e 3.5: avaliação de SNR comparativa e notebooks originais
```

---

## Início Rápido

### 1. Configurar ambiente Python (3.9 recomendado)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Executar um teste rápido do Matching Pursuit + RNA (2 blocos do sinal 19)
```powershell
cd 02_decomposicao_python
python rodar_experimentos.py --modo caso97_geral --sinais 19 --final-block 2 --max-iter 5
```

### 3. Reproduzir os cenários completos do Capítulo 3.5 (Sinais de teste 19 e 20)
```powershell
cd 02_decomposicao_python
python rodar_experimentos.py --modo mp_padrao     --sinais 19 20
python rodar_experimentos.py --modo caso90_geral  --sinais 19 20
python rodar_experimentos.py --modo caso95_geral  --sinais 19 20
python rodar_experimentos.py --modo caso95_gabor  --sinais 19 20
python rodar_experimentos.py --modo caso97_geral  --sinais 19 20
python rodar_experimentos.py --modo aleatorio     --sinais 19 20

cd ..\05_avaliacao_resultados
python avaliar_decomp_ml.py --saidas-root ..\saidas --sinais 19 20 --out-img .\snr_comparativo.png
```

### 4. Compilar o motor C++ (Windows MinGW-w64 ou Linux GCC)
```powershell
cd 03_decomposicao_cpp
powershell -ExecutionPolicy Bypass -File .\build.ps1
```

---

## Principais Resultados da Dissertação

### Redução de Cardinalidade do Dicionário (Capítulo 2 — Tabelas 3 e 4)
| Subdicionário | Dicionário Base (`panelDictionary_base.dat`) | Dicionário Ajustado (`panelDictionary_ajustado.dat`) |
| :--- | ---: | ---: |
| Bateman | 6.294.528 | 523.264 |
| Sigmoide-Exponencial | 5.829.632 | 376.832 |
| Chi-Quadrado | 828.416 | *(descartado)* |
| Gabor | 13.312 | 6.144 |
| **Total** | **12.965.888** | **906.240 (14× menor)** |

### Acurácia do Classificador Ternário — Todos os Blocos (Capítulo 3 — Tabela 13)
| Percentil CDF | Limiar $\lambda$ | Treino | Validação (6-Folds) | Teste (`eda19`–`eda20`) | Modelo Salvo |
| :---: | :---: | :---: | :---: | :---: | :--- |
| 70% | 0,44 | 73,50% | 69,50% | 41,00% | `ModelNet70_128.h5` |
| 90% | 0,66 | 82,50% | 74,50% | 63,60% | `ModelNet90_128.h5` |
| 95% | 0,81 | 86,30% | 80,00% | 72,80% | `ModelNet95_128.h5` |
| **97%** | **0,90** | **87,80%** | **81,20%** | **76,90%** | **`ModelNet97_128.h5`** |

---

## Documentação Adicional

- [Guia Passo a Passo de Execução (`docs/GUIA_EXECUCAO.md`)](docs/GUIA_EXECUCAO.md)
- [Inventário de Versões Legadas (`docs/INVENTARIO_VERSOES.md`)](docs/INVENTARIO_VERSOES.md)
- [Erros de Compilação e Bugs Corrigidos (`docs/CORRECOES_E_BUGS.md`)](docs/CORRECOES_E_BUGS.md)
- [Base de Dados e Configurações (`dados/README.md`)](dados/README.md)

---

## Citação

```bibtex
@mastersthesis{lima2023eda,
  author  = {Paulo Victor Martins Rosa Huguenin de Lima},
  title   = {Representa{\c{c}}{\~a}o de Sinais de Atividade Eletrod{\'e}rmica Usando Decomposi{\c{c}}{\~o}es At{\^o}micas com Acelera{\c{c}}{\~a}o via Redes Neurais Artificiais},
  school  = {Universidade do Estado do Rio de Janeiro (UERJ)},
  year    = {2023},
  address = {Rio de Janeiro, Brasil}
}
```
