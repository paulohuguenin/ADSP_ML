# Relatório de Erros de Compilação e Execução Corrigidos

Durante a auditoria dos códigos originais (`adsp_py/`, `adsp_PV/` e `Testes_Mestrado/`), foram identificados e corrigidos os seguintes problemas que impediam a compilação e a reprodução dos resultados da dissertação.

---

## 1. Motor C++ (`03_decomposicao_cpp/`, baseado em `adsp_PV/`)

| Problema Encontrado | Causa Raiz | Correção Aplicada |
| :--- | :--- | :--- |
| **Falha de compilação em `program/decomp/src/`** | Presença de arquivos lixo de *resource fork* do macOS (`._main.cpp`, `__decomp.cpp`, `__mpursuit.cpp`) e de arquivos obsoletos quebrados (`mpursuit-errado.cpp`, `mpursuitold.cpp`) na mesma pasta dos fontes válidos. | Arquivos inválidos removidos; criado `Makefile` e `build.ps1` limpos. |
| **Erro em tempo de execução `std::bad_alloc`** | `CFileDecompBlockRange::loadData()` em `libadsp/src/filemgr.cpp` esperava 9 linhas (com `Salto de Bloco` na linha 2), mas os arquivos `panelBlockRange.dat` do Python possuem 10 linhas (inserindo `Block Shift` na linha 2). O parser lia `blockHop = 0`, causando divisão por zero e alocação infinita. | `CFileDecompBlockRange::loadData()` atualizado para detectar e pular automaticamente a linha opcional `Block Shift`, validar `blockHop > 0` e `blockSize > 0`, e sincronizar o `rewind(stream)`. |
| **Travamento / crash com `panel*.dat` ausente** | `CFileDecomp`, `CFileDecompBlockRange` e `CFileDictionary` não verificavam se `fopen(...) == NULL`. | Adicionada verificação explícita com mensagem clara no `stderr` e `exit(EXIT_FAILURE)`. |
| **Incompatibilidade 32-bit vs. 64-bit no Code::Blocks** | `decomp.cbp` linkava contra `fftw-3.3.5-dll32` e `libsndfile` 32-bit, enquanto o compilador MinGW instalado é 64-bit (`x86_64`). | `Makefile` e `build.ps1` configurados para linkar contra `third_party/fftw64/` e `third_party/libsndfile64/` e copiar as DLLs 64-bit para `bin/`. |
| **Log de debug `fastkolasa.out` no laço interno** | `program/decomp/src/mpursuit.cpp` abria, escrevia e fechava `fastkolasa.out` a cada passo de `tau` (~114 mil vezes por iteração), travando a execução e gerando gigabytes em disco. | Protegido sob `#ifdef DEBUG_FASTKOLASA` (desativado por padrão). |
| **Warnings de compilação em GCC/MinGW moderno** | Atribuição de `NULL` para `char` (`auxStr[i] = NULL`) e strings literais passadas para `char*`. | Substituído `NULL` por `'\0'` nos trechos modificados de `filemgr.cpp` e configuradas flags compatíveis no `Makefile`/`build.ps1`. |

---

## 2. Motor Python (`02_decomposicao_python/`, baseado em `adsp_py/`)

| Problema Encontrado | Causa Raiz | Correção Aplicada |
| :--- | :--- | :--- |
| **`FileNotFoundError: 'scalerParamsComp70.pkl'`** | `Decomp.py` continha nomes fixos (*hardcoded*) `'scalerParamsComp70.pkl'` e `'ModelNet70_128.h5'` nas linhas 723–724; a seleção de chaveamento para Gabor e modo aleatório também exigia editar e descomentar código manualmente. | Adicionados parâmetros de linha de comando (`--model`, `--scaler`, `--gabor-threshold`, `--random-dic`, `--config-dir`, `--panel-*`, `--output-dir`, `--max-iter`, `--init-block`, `--final-block`) e criado o orquestrador `rodar_experimentos.py`. |
| **Truncamento silencioso do Dicionário Base** | `PanelFiles.FileDictionary.loadData()` tinha `if self.numDic == 10000: break`, cortando silenciosamente o Dicionário Base (`panelDictionary_base.dat`, com 12.664 blocos). | Removido o limite arbitrário de 10.000 linhas e corrigido o tratamento de `99999` e EOF. |
| **`RuntimeWarning: divide by zero` em `SigmoDic`** | `Dictionary.SigmoDic.setRealAtom` calculava `(self.eta * (n - self.u))**-2` quando `n == self.u`. | Adicionada guarda explícita retornando `0.0` para `dt <= 0` (limite analítico exato). |
| **Erro de digitação `signal == 1024`** | Em `Dictionary.py`, todos os métodos `getApproxRatio` comparavam o módulo `scipy.signal` (`signal == 1024`) em vez da variável `signalSize == 1024`. | Corrigido para `signalSize == 1024` via função auxiliar `_default_approx_ratio`. |
| **Risco de `IndexError` no último bloco** | `Decomp.py` e `readSBA.py` usavam `origSignal[j*blockHop + i - 1]` com `abs(len - ...)` no último bloco parcial. | Corrigido para fatiamento seguro `origSignal[start_idx:end_idx]` com preenchimento por zeros (*zero-padding*). |
| **Importações obsoletas e lentidão na inicialização** | `from scipy.signal.filter_design import normalize` (duplicada e obsoleta) e importação incondicional de `tensorflow`/`keras` mesmo com `Usa rede = 0`. | Removidas importações não utilizadas e adotada importação sob demanda (*lazy import*) do Keras apenas no modo ML. |

---

## 3. Notebooks, MATLAB e Git

- **Caminhos absolutos fixos**: Todos os notebooks e `.bat` antigos continham `C:\Users\pv_ri\Documents\PV\IC\...`. Os novos scripts Python (`rodar_experimentos.py`, `extrair_dataset_sba.py`, `treinar_classificador.py`, `avaliar_decomp_ml.py`) e MATLAB (`gerar_sinais_cvxeda.m`, `comparar_mmq_cvxeda.m`) usam caminhos relativos portáveis.
- **Notebooks leves para GitHub**: Cópias em `notebooks_originais/` tiveram as saídas binárias/imagens embutidas limpas (reduzindo de >70 MB para <1 MB) mantendo 100% do código original.
- **Histórico Git / SSL no Windows**: A branch antiga `main` de `ADSP_ML` incluía ~10.000 arquivos de virtualenv e CSVs de >1,7 GB. A nova branch limpa contém apenas código, modelos, configurações e sinais `.wav` (~18 MB), com `.gitignore` adequado e nota sobre `git config http.sslBackend schannel` no Windows.
