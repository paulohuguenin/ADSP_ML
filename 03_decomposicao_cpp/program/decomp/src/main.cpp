/*
 * Motor C++ de Decomposição Atômica (Matching Pursuit) — Projeto ADSP / Mestrado UERJ
 *
 * Como compilar (Windows, MinGW-w64 64-bit):
 *   cd 03_decomposicao_cpp
 *   powershell -ExecutionPolicy Bypass -File .\build.ps1
 *
 * Como compilar (Linux):
 *   cd 03_decomposicao_cpp && make
 *
 * Como executar:
 *   Na pasta contendo `panelDecomp.dat`, `panelBlockRange.dat`, `panelDictionary.dat`
 *   e o arquivo `.wav` do sinal:
 *     .\bin\decomp.exe edaCvxBate19.wav
 *
 * Saída gerada no diretório atual:
 *   `<sinal>_b<blocoInicial>-<blocoFinal>.sba` (livro de estruturas em texto) e `.sbb`.
 */

#include "decomp.h"

using namespace std;

int main(int argc, char *argv[])
{
    // 1) Arquivo de entrada (.wav para EDA/áudio ou .cfg para COMTRADE)
    char InputFile[_MAX_PATH];
    if (argc > 1)
    {
        strcpy(InputFile, argv[1]);
    }
    else
    {
        strcpy(InputFile, "Sample_Signal.wav");
    }

    // 2) Carrega parâmetros gerais da decomposição (tipo de sinal, MP, iterações, critérios de parada)
    CFileDecomp* genData = new CFileDecomp;
    genData->setFileName("panelDecomp.dat");
    genData->loadData();
    genData->echo();

    // 3) Carrega janela, salto de bloco e faixa de blocos a decompor (aceita Block Shift opcional)
    CFileDecompBlockRange* blockRange = new CFileDecompBlockRange;
    blockRange->setFileName("panelBlockRange.dat");
    blockRange->loadData();

    // 4) Carrega a tabela de átomos paramétricos dos subdicionários (Bateman, Sigmoide, Gabor, Chi2)
    CFileDictionary* dicData = new CFileDictionary;
    dicData->setFileName("panelDictionary.dat");
    dicData->loadData();
    dicData->printToScreen();

    // 5) Despacha para o módulo de decomposição conforme o campo "Tipo de Sinal" de panelDecomp.dat:
    //    1 = Elétrico (COMTRADE) | 2 = Áudio | 3 = Ruído | 5 = Atividade Eletrodérmica (EDA)
    if (genData->getSigType() == 1)
    {
        decompElectric(genData, blockRange, dicData, InputFile);
    }
    if (genData->getSigType() == 2)
    {
        decompAudio(genData, blockRange, dicData, InputFile);
    }
    if (genData->getSigType() == 3)
    {
        decompNoise(genData, blockRange, dicData);
    }
    if (genData->getSigType() == 5)
    {
        decompEDA(genData, blockRange, dicData, InputFile);
    }

    // 6) Liberação de memória
    delete genData;
    delete blockRange;
    delete dicData;

    return 0;
}
