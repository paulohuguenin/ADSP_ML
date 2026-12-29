"""Leitura dos arquivos de configuração `panel*.dat` do projeto ADSP.

Arquivos suportados:
  - `panelDecomp*.dat`      -> `FileDecomp` (tipo de MP, uso de RNA, nº de iterações, critérios de parada)
  - `panelBlockRange*.dat`  -> `FileDecompBlockRange` (tamanho de bloco, salto, shift e faixa de blocos)
  - `panelDictionary*.dat`  -> `FileDictionary` (tabela de átomos paramétricos dos subdicionários)
"""

import re
import numpy as np


def _extract_first_number(line, fallback_slice=(39, 50)):
    """Extrai o primeiro valor numérico após o rótulo de uma linha panel*.dat."""
    sub = line[fallback_slice[0] : fallback_slice[1]].strip()
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", sub)
    if m:
        return m.group(0)
    # Fallback: procurar o primeiro numero após o texto inicial
    m2 = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", line)
    if m2:
        return m2.group(0)
    raise ValueError(f"Não foi possível extrair valor numérico da linha: {line!r}")


class FileDecomp:
    """Leitor de `panelDecomp.dat`."""

    def __init__(self):
        self.fileName = ""
        self.sigType = 0
        self.dicType = 0
        self.MPType = 0
        self.flagOMP = 0
        self.flagML = 0
        self.maxIter = 0
        self.flagHeur = 0
        self.coefBlockSub = 0.0
        self.atomCont = 0
        self.flagSupTemp = 0
        self.flagOptDecay = 0
        self.approxRatioTarget = 0.0
        self.SNRTarget = 0.0
        self.flagPrintDecompStage = 0
        self.loadRDFile = 0
        self.blockHop = 0
        self.blockSize = 0
        self.initBlock = 0
        self.endBlock = 0
        self.coefSupTemp = 0.0
        self.flagSeqBlock = 0
        self.coefSeqBlock = 0.0

    def loadData(self, fileName):
        """Carrega os 16 parâmetros de controle do Matching Pursuit a partir de `panelDecomp*.dat`."""
        self.fileName = fileName
        with open(self.fileName, "r", encoding="latin-1") as f:
            _ = f.readline()  # Header XXXXXXXXXXX
            self.sigType = int(float(_extract_first_number(f.readline())))
            self.MPType = int(float(_extract_first_number(f.readline())))
            self.dicType = int(float(_extract_first_number(f.readline())))
            self.flagOMP = int(float(_extract_first_number(f.readline())))
            self.flagML = int(float(_extract_first_number(f.readline())))
            self.maxIter = int(float(_extract_first_number(f.readline())))
            self.coefSupTemp = float(_extract_first_number(f.readline()))
            self.flagHeur = int(float(_extract_first_number(f.readline())))
            self.coefBlockSub = float(_extract_first_number(f.readline()))
            self.atomCont = int(float(_extract_first_number(f.readline())))
            self.flagSupTemp = int(float(_extract_first_number(f.readline())))
            self.flagOptDecay = int(float(_extract_first_number(f.readline())))
            self.approxRatioTarget = float(_extract_first_number(f.readline()))
            self.SNRTarget = float(_extract_first_number(f.readline()))
            self.flagPrintDecompStage = int(float(_extract_first_number(f.readline())))
            self.loadRDFile = int(float(_extract_first_number(f.readline())))

    def getSigType(self):
        return self.sigType

    def getMPType(self):
        return self.MPType

    def getDicType(self):
        return self.dicType

    def getFlagOMP(self):
        return self.flagOMP

    def getFlagML(self):
        return self.flagML

    def getMaxIter(self):
        return self.maxIter

    def getCoefSupTemp(self):
        return self.coefSupTemp

    def getFlagHeur(self):
        return self.flagHeur

    def getCoefBlockSub(self):
        return self.coefBlockSub

    def getAtomCont(self):
        return self.atomCont

    def getFlagSupTemp(self):
        return self.flagSupTemp

    def getFlagOptDecay(self):
        return self.flagOptDecay

    def getApproxRatioTarget(self):
        return self.approxRatioTarget

    def getSNRTarget(self):
        return self.SNRTarget

    def getFlagPrintDecompStage(self):
        return self.flagPrintDecompStage

    def getLoadRDFile(self):
        return self.loadRDFile


class FileDecompBlockRange:
    """Leitor de `panelBlockRange.dat` (compatível com ou sem linha `Block Shift`)."""

    def __init__(self):
        self.fileName = ""
        self.blockShift = 0
        self.blockHop = 512
        self.blockSize = 512
        self.initBlock = 1
        self.finalBlock = 9999

    def loadData(self, fileName):
        """Carrega `blockShift` (opcional), `blockHop`, `blockSize`, `initBlock` e `finalBlock`."""
        self.fileName = fileName
        with open(self.fileName, "r", encoding="latin-1") as f:
            _ = f.readline()  # Header XXXXXXXXXXX
            line = f.readline()
            if "Block Shift" in line or "Shift" in line:
                self.blockShift = int(float(_extract_first_number(line, (11, 50))))
                line = f.readline()
            else:
                self.blockShift = 0

            self.blockHop = int(float(_extract_first_number(line)))
            self.blockSize = int(float(_extract_first_number(f.readline())))
            self.initBlock = int(float(_extract_first_number(f.readline())))
            self.finalBlock = int(float(_extract_first_number(f.readline())))

    def getBlockShift(self):
        return self.blockShift

    def getBlockHop(self):
        return self.blockHop

    def getBlockSize(self):
        return self.blockSize

    def getInitBlock(self):
        return self.initBlock

    def getFinalBlock(self):
        return self.finalBlock


class FileDictionary:
    """Leitor de `panelDictionary.dat` (sem limite artificial de 10.000 linhas)."""

    def __init__(self):
        self.fileName = ""
        self.panelDic = []
        self.numDic = 0

    def loadData(self, fileName):
        """Lê todas as entradas do dicionário até a sentinela `99999` (ou fim do arquivo)."""
        self.panelDic = []
        self.numDic = 0
        self.fileName = fileName

        with open(self.fileName, "r", encoding="latin-1") as f:
            _ = f.readline()  # Cabeçalho
            _ = f.readline()  # XXXXX ...

            for raw_line in f:
                stripped = raw_line.strip()
                if not stripped or stripped.startswith("99999"):
                    break
                parts = stripped.split()
                if len(parts) < 8:
                    continue
                sb = np.zeros(8, dtype=float)
                sb[0] = float(parts[0])  # Scale
                sb[1] = float(parts[1])  # WinShift
                sb[2] = int(float(parts[2]))  # Freq. Discr.
                sb[3] = float(parts[3])  # Init. Freq.
                sb[4] = float(parts[4])  # Final Freq.
                sb[5] = int(float(parts[5]))  # DicType
                sb[6] = float(parts[6])  # Decay/Rho
                sb[7] = float(parts[7])  # Rise/Eta
                self.panelDic.append(sb)
                self.numDic += 1

    def getDicData(self):
        return self.panelDic

    def getNumDicBlock(self):
        return self.numDic
