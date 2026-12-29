"""Leitor de arquivos de Livro de Estruturas (`.sba`) gerados pelo Matching Pursuit.

Uso programático:
  from readSBA import ReadSBA
  header, rcell, racell, dcell, acell, scell, ncell, ecell, sb = ReadSBA().readsba(
      "edaCvxBate19.wav", "edaCvxBate19_b1-285.sba", dicSize=128
  )
"""

import numpy as np
import soundfile as sf

import AtomClass
import Dictionary


class ReadSBA:
    """Carrega cabeçalho, resíduos, átomos reconstruídos e tabela de parâmetros de um `.sba`."""

    def readsba(self, fileName_wav, fileName_sba, dicSize=None):
        """Lê o `.wav` original e o `.sba` correspondente, reconstruindo resíduos e átomos por bloco.

        Retorna:
          - sbaHeader : metadados do cabeçalho (Fs, blockSize, blockHop, initBlock, finalBlock)
          - rcell     : dict {bloco -> lista de vetores de resíduo antes de cada iteração}
          - racell    : dict {bloco -> lista de átomos ponderados escolhidos}
          - dcell     : dict {bloco -> lista de códigos dicType escolhidos}
          - acell     : dict {bloco -> lista de taxas de aproximação (AppRatio)}
          - scell     : dict {bloco -> lista de SNRs em dB por iteração}
          - ncell     : dict {bloco -> flag da rede utilizada (chosenNet)}
          - ecell     : dict auxiliar de energia (legado)
          - structBook: matriz NumPy (N_atomos x 18) com todas as linhas do `.sba`
        """
        origSignal, Fs = sf.read(str(fileName_wav))
        if origSignal.ndim > 1:
            origSignal = origSignal[:, 0]

        with open(fileName_sba, "r", encoding="latin-1") as f:
            sigtype = int(f.readline()[14:].strip())
            nSignal = int(f.readline()[14:].strip())
            signalSize = int(f.readline()[14:].strip())

            # Cabeçalho compatível com arquivos .sba do Python (com Block Shift) e do C++ (sem Block Shift)
            line = f.readline()
            if "Block Shift" in line:
                blockShift = int(line[14:].strip())
                blockHop = int(f.readline()[14:].strip())
            else:
                blockShift = 0
                blockHop = int(line[14:].strip())

            blockSize = int(f.readline()[14:].strip())
            Fs = float(f.readline()[14:].strip())
            initBlock = int(f.readline()[14:].strip())
            finalBlock = int(f.readline()[14:].strip())

            if dicSize is None:
                dicSize = blockSize

            sbaHeader = {
                "sigType": sigtype,
                "nSignal": nSignal,
                "signalSize": signalSize,
                "blockShift": blockShift,
                "blockHop": blockHop,
                "blockSize": blockSize,
                "Fs": Fs,
                "initBlock": initBlock,
                "finalBlock": finalBlock,
            }

            gabDic = Dictionary.GabDic()
            gabDic.setSignalSize(dicSize)
            triangDic = Dictionary.TriangDic()
            triangDic.setSignalSize(dicSize)
            bateDic = Dictionary.BateDic()
            bateDic.setSignalSize(dicSize)
            sigmoDic = Dictionary.SigmoDic()
            sigmoDic.setSignalSize(dicSize)
            chiDic = Dictionary.ChiDic()
            chiDic.setSignalSize(dicSize)

            rcell = {}
            racell = {}
            acell = {}
            scell = {}
            dcell = {}
            ncell = {}
            ecell = {}
            struct_rows = []

            iBlock = 0
            nBlock = 0
            normSignal = float(np.linalg.norm(origSignal))
            x = np.zeros(blockSize)
            rmtx, ramtx, amtx, dmtx, smtx, nmtx = [], [], [], [], [], []
            emtx = np.zeros((3, 512))

            while True:
                string = f.readline()
                if not string:
                    break
                if string.startswith("88888"):
                    break

                if string.startswith("XXXX"):
                    _ = f.readline()  # Signal:
                    norm_line = f.readline()
                    normSignal = float(norm_line.split(":")[1].strip())

                elif string.startswith("----"):
                    rmtx, ramtx, amtx, dmtx, smtx, nmtx = [], [], [], [], [], []
                    emtx = np.zeros((3, 512))
                    x = np.zeros(blockSize)
                    iBlock += 1

                    block_line = f.readline()
                    nBlock = int(block_line.split(":")[1].strip())
                    _ = f.readline()  # Norm:
                    _ = f.readline()  # Column header

                    start_idx = (nBlock - 1) * blockHop + blockShift
                    end_idx = min(start_idx + blockSize, len(origSignal))
                    if start_idx < len(origSignal):
                        seg = origSignal[start_idx:end_idx]
                        x[: len(seg)] = seg

                elif string.startswith("####"):
                    continue

                elif string.startswith("99999"):
                    if initBlock <= nBlock <= finalBlock:
                        rcell[iBlock] = rmtx
                        racell[iBlock] = ramtx
                        acell[iBlock] = amtx
                        scell[iBlock] = smtx
                        dcell[iBlock] = dmtx
                        ncell[iBlock] = nmtx
                        ecell[iBlock] = emtx

                else:
                    parts = string.split()
                    if not parts:
                        continue
                    sb = np.array([float(si) for si in parts], dtype=float)
                    if (
                        sb[0] not in (99999, 88888, 77777)
                        and initBlock <= nBlock <= finalBlock
                    ):
                        struct_rows.append(sb)
                        parm = AtomClass.Atom()
                        dic_code = int(sb[9])
                        parm.setAtom(
                            rho=sb[2],
                            xi=sb[3],
                            phase=sb[4],
                            u=int(sb[5]),
                            a=int(sb[6]),
                            b=int(sb[7]),
                            eta=sb[8],
                            dicType=dic_code,
                        )
                        if dic_code == 4:
                            gabDic.setRealAtom(parm, blockSize)
                            realAtom = gabDic.getRealAtom()
                        elif dic_code == 5:
                            triangDic.setRealAtom(parm, blockSize)
                            realAtom = triangDic.getRealAtom()
                        elif dic_code == 6:
                            bateDic.setRealAtom(parm, blockSize)
                            realAtom = bateDic.getRealAtom()
                        elif dic_code == 7:
                            sigmoDic.setRealAtom(parm, blockSize)
                            realAtom = sigmoDic.getRealAtom()
                        elif dic_code == 8:
                            chiDic.setRealAtom(parm, blockSize)
                            realAtom = chiDic.getRealAtom()
                        elif dic_code == 3:
                            realAtom = np.zeros(blockSize)
                            realAtom[int(sb[5])] = 1.0
                        else:
                            print(f"Aviso: dicionário {dic_code} não reconhecido.")
                            realAtom = np.zeros(blockSize)

                        dmtx.append(sb[9])
                        if dic_code != 111:
                            rmtx.append(x.copy())
                            ramtx.append(normSignal * sb[1] * realAtom)
                            amtx.append(sb[11])
                            smtx.append(sb[16])
                            nmtx.append(sb[17] if len(sb) > 17 else 0.0)

                        # Reconstrói o átomo unitário e atualiza o resíduo x para a próxima iteração
                        x = x - (normSignal * sb[1] * realAtom)

        structBook = np.vstack(struct_rows) if struct_rows else np.empty((0, 18))
        return sbaHeader, rcell, racell, dcell, acell, scell, ncell, ecell, structBook
