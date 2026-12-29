"""Decomposição Atômica de Sinais de EDA via Matching Pursuit com Seleção de Subdicionários por RNA.

Implementação principal da dissertação:
  "Representação de Sinais de Atividade Eletrodérmica Usando Decomposições
   Atômicas com Aceleração via Redes Neurais Artificiais" (UERJ, 2023).

Exemplos de uso:
  # 1) MP padrão (sem RNA)
  python Decomp.py ../dados/sinais_eda_cvx/edaCvxBate19.wav ^
      --panel-decomp ../dados/configuracoes/panelDecomp_MP.dat ^
      --panel-block  ../dados/configuracoes/panelBlockRange_128.dat ^
      --panel-dic    ../dados/configuracoes/panelDictionary_ajustado.dat ^
      --output-dir   ./saidas_mp

  # 2) MP acelerado por RNA (Caso 97 Geral)
  python Decomp.py ../dados/sinais_eda_cvx/edaCvxBate19.wav ^
      --panel-decomp ../dados/configuracoes/panelDecomp_ML.dat ^
      --panel-block  ../dados/configuracoes/panelBlockRange_128.dat ^
      --panel-dic    ../dados/configuracoes/panelDictionary_ajustado.dat ^
      --model        ../modelos_treinados/ternarios_todos_blocos/ModelNet97_128.h5 ^
      --scaler       ../modelos_treinados/ternarios_todos_blocos/scalerParamsComp97.pkl ^
      --output-dir   ./saidas_ml_97

  # 3) MP + RNA com chaveamento para Gabor quando taxa de aproximação <= limiar (Fig. 52)
  python Decomp.py ../dados/sinais_eda_cvx/edaCvxBate19.wav ^
      --flag-ml 1 ^
      --panel-decomp ../dados/configuracoes/panelDecomp_ML.dat ^
      --panel-block  ../dados/configuracoes/panelBlockRange_128.dat ^
      --panel-dic    ../dados/configuracoes/panelDictionary_ajustado.dat ^
      --model        ../modelos_treinados/ternarios_todos_blocos/ModelNet95_128.h5 ^
      --scaler       ../modelos_treinados/ternarios_todos_blocos/scalerParamsComp95.pkl ^
      --gabor-threshold 0.81 ^
      --output-dir   ./saidas_ml_95_gabor

  # 4) Baseline Aleatório (Fig. 51 e 52)
  python Decomp.py ../dados/sinais_eda_cvx/edaCvxBate19.wav ^
      --flag-ml 1 --random-dic --seed 42 ^
      --panel-decomp ../dados/configuracoes/panelDecomp_ML.dat ^
      --panel-block  ../dados/configuracoes/panelBlockRange_128.dat ^
      --panel-dic    ../dados/configuracoes/panelDictionary_ajustado.dat ^
      --output-dir   ./saidas_aleatorio
"""

import argparse
import math
import os
import pickle
import random
import timeit
from pathlib import Path

import numpy as np
import soundfile as sf

import AtomClass
import Dictionary
import PanelFiles


def meanfilt(x, k):
    """Aplica filtro de média móvel de comprimento ímpar k em um vetor 1D."""
    assert k % 2 == 1, "Mean filter length must be odd."
    assert x.ndim == 1, "Input must be one-dimensional."

    k2 = (k - 1) // 2
    y = np.zeros((len(x), k), dtype=x.dtype)
    y[:, k2] = x
    for i in range(k2):
        j = k2 - i
        y[j:, i] = x[:-j]
        y[:j, i] = x[0]
        y[:-j, -(i + 1)] = x[j:]
        y[-j:, -(i + 1)] = x[-1]
    return np.mean(y, axis=1)


def DANNO(residue, dicSize, scaler, net):
    """Seleciona o subdicionário ideal via RNA (Seção 3.2–3.5).

    Etapas aplicadas ao resíduo corrente (comprimento N = dicSize):
      1. Filtro de média móvel (k = 5) para suavização anti-aliasing.
      2. Decimação por fator 2 (N = 128 -> 64 entradas da MLP).
      3. Normalização em norma L2 e padronização Z-score (`scaler`).
      4. Inferência na rede neural (`net`) -> mapeia classe {0, 1, 2} para dicType {4, 6, 7}.
    """
    chosenDic = 0
    chosenNet = 1

    rnorm_filt = meanfilt(residue, 5)
    res_deci = np.array([rnorm_filt[2 * x] for x in range(math.ceil(dicSize / 2))])
    norm_deci = np.linalg.norm(res_deci)
    if norm_deci == 0:
        return 4, chosenNet  # Fallback para Gabor caso o resíduo seja nulo

    res = np.array([res_deci / norm_deci])
    res = scaler.transform(res)
    predDic = int(np.argmax(net.predict(res, verbose=0), axis=1)[0])

    if predDic == 0:
        chosenDic = 4  # Gabor
    elif predDic == 1:
        chosenDic = 6  # Bateman
    elif predDic == 2:
        chosenDic = 7  # Sigmoide-Exponencial
    else:
        chosenDic = 0
        print("Aviso: classe prevista inválida na função DANNO.")

    return chosenDic, chosenNet


def matchingPursuit(
    residue,
    chosenParm,
    dicSize,
    dicData,
    decompData,
    step,
    chosenDic,
    dicAtoms,
    a0,
    b0,
    flagOMP,
    Fs,
):
    """Busca o átomo de maior módulo de produto interno com `residue` (Seção 2.2).

    Se `chosenDic == 0`, percorre todos os subdicionários do arquivo de dicionário;
    caso contrário, restringe a busca apenas ao subdicionário indicado (ex.: pela RNA).
    O melhor átomo encontrado é gravado in-place em `chosenParm`.
    """
    chosenTau = 0
    chosenOptPhase = 0.0
    maxInnerProd = 0.0
    fileName = "MPTradicional.out"

    realAtomWin = np.zeros(2 * dicSize)
    complexAtomXi = np.zeros(dicSize, dtype="complex")
    complexAtom2Xi = np.zeros(dicSize, dtype="complex")
    conv_zxi0_w2 = np.zeros(2 * dicSize)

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

    parm = AtomClass.Atom()
    chosenParm.setAtom(
        innerProd=0.0, rho=0.0, xi=0.0, phase=0.0, a=0, b=0, eta=0.0
    )

    MPType = decompData.getMPType()
    dic_entries = dicData.getDicData()
    N = dicSize

    for j in range(dicData.getNumDicBlock()):
        s = dic_entries[j][0]
        deltaTau = dic_entries[j][1]
        fdiscrType = dic_entries[j][2]
        freqi = dic_entries[j][3]
        freqf = dic_entries[j][4]
        dicType = int(dic_entries[j][5])
        decay = dic_entries[j][6]
        rise = dic_entries[j][7]

        if chosenDic != dicType and chosenDic != 0:
            continue

        if (s > dicSize) and (s != 88888):
            pass  # Escalas maiores que o bloco podem aparecer em dicionários gerais

        if (freqf == 9999999999) and (freqi == 9999999999):
            freqi = 27.5
            freqf = Fs
        elif (freqf == 9999999999) and (freqi == 0):
            freqf = Fs
            freqi = freqf / 2.0
        elif freqf == 9999999999:
            freqf = Fs
        elif freqi == 9999999999:
            freqi = freqf / s
        elif freqi == 0:
            freqi = freqf / 2.0

        if freqf > Fs:
            print("Aviso: frequência final maior que Fs.")

        if fdiscrType == 1:  # Linear
            Nfreq = max(1, int(freqf / (2 * freqi)))
            xi_vec = np.array([(2 * math.pi / Fs) * (freqi * i) for i in range(Nfreq)])
        elif fdiscrType == 2:  # Geométrica (quarter-tone)
            Nfreq = int(math.ceil(math.log10(freqf / freqi) / math.log10(2.0)) + 1)
            xi_vec = np.array(
                [
                    (2 * math.pi / Fs) * (freqi * math.pow(2.0, (i - 1) / 24))
                    for i in range(1, Nfreq)
                ]
            )
            xi_vec = np.insert(xi_vec, 0, 0.0)
        else:
            Nfreq = 1
            xi_vec = np.array([0.0])

        xi = 0.0

        if dicType == 3:  # Impulsos
            for k in range(N):
                if abs(residue[k]) > abs(maxInnerProd):
                    maxInnerProd = residue[k]
                    parm.setAtom(u=k, dicType=3)
                    setParameters(
                        chosenParm, dicType, maxInnerProd, 0, 0, chosenOptPhase, k, k, k, 0
                    )

        elif dicType == 4 and MPType == 3:  # Gabor
            parm.setAtom(rho=1.0 / s, s=s, b=N - 1, dicType=4)
            gabDic.setRealAtom(parm, N)
            gab_atom = gabDic.getRealAtom()
            for k in range(N):
                realAtomWin[k] = gab_atom[k]
                realAtomWin[2 * N - 1 - k] = gab_atom[k]

            for k in range(Nfreq):
                xi = xi_vec[k]
                if (xi == 0) or (xi >= ((2 * math.pi) / s)):
                    parm.setAtom(rho=0.0, s=s, xi=xi, b=N - 1, dicType=4)
                    gabDic.setComplexAtom(parm, N)
                    complexAtomXi = gabDic.getComplexAtom()

                    parm.setAtom(rho=0.0, s=s, xi=2 * xi, b=N - 1, dicType=4)
                    gabDic.setComplexAtom(parm, N)
                    complexAtom2Xi = gabDic.getComplexAtom()

            maxInnerProd, chosenTau, chosenOptPhase = fastMPKolasaModified(
                residue,
                maxInnerProd,
                chosenOptPhase,
                chosenTau,
                dicSize,
                1,
                deltaTau,
                xi,
                realAtomWin,
                complexAtomXi,
                complexAtom2Xi,
                conv_zxi0_w2,
                fileName,
                1.0 / decay,
            )

            if math.fabs(maxInnerProd) > math.fabs(chosenParm.innerProd):
                setParameters(
                    chosenParm,
                    dicType,
                    maxInnerProd,
                    1.0 / decay,
                    xi,
                    chosenOptPhase,
                    chosenTau,
                    chosenTau,
                    N - 1,
                    rise,
                )

        elif dicType == 5 and MPType == 3:  # Triangular
            for a in range(1, math.ceil(s / 5.0)):
                if a >= s / 8.0:
                    parm.setAtom(rho=1.0 / s, s=s, a=a, u=a, b=s - a - 1, dicType=5)
                    triangDic.setRealAtom(parm, 2 * N)
                    realAtomWin = triangDic.getRealAtom()

                    for k in range(Nfreq):
                        xi = xi_vec[k]
                        if (xi == 0) or (xi >= ((2 * math.pi) / s)):
                            parm.setAtom(rho=0.0, s=0.0, xi=xi, b=N - 1, dicType=5)
                            triangDic.setComplexAtomExp(parm, N)
                            complexAtomXi = triangDic.getComplexAtomExp()

                            parm.setAtom(rho=0.0, s=0.0, xi=2 * xi, b=N - 1, dicType=5)
                            triangDic.setComplexAtomExp(parm, N)
                            complexAtom2Xi = triangDic.getComplexAtomExp()

                    maxInnerProd, chosenTau, chosenOptPhase = fastMPKolasaModified(
                        residue,
                        maxInnerProd,
                        chosenOptPhase,
                        chosenTau,
                        dicSize,
                        1,
                        deltaTau,
                        xi,
                        realAtomWin,
                        complexAtomXi,
                        complexAtom2Xi,
                        conv_zxi0_w2,
                        fileName,
                        1.0 / decay,
                    )

                    if math.fabs(maxInnerProd) > math.fabs(chosenParm.innerProd):
                        setParameters(
                            chosenParm,
                            dicType,
                            maxInnerProd,
                            1.0 / decay,
                            xi,
                            chosenOptPhase,
                            chosenTau,
                            chosenTau,
                            N - 1,
                            rise,
                        )

        elif dicType == 6:  # Bateman
            if MPType == 1:
                for u in range(N):
                    parm.setAtom(rho=decay, eta=rise, u=u, b=N - 1, dicType=6)
                    bateDic.setComplexAtom(parm, N)
                    complexAtom = bateDic.getComplexAtom()
                    maxInnerProd, chosenOptPhase = computeOptimumPhase(
                        residue, chosenOptPhase, maxInnerProd, N, 0, complexAtom, fileName, s, u, N
                    )
                    if abs(maxInnerProd) > abs(chosenParm.innerProd):
                        setParameters(
                            chosenParm,
                            dicType,
                            maxInnerProd,
                            1.0 / decay,
                            0,
                            chosenOptPhase,
                            u,
                            u,
                            N - 1,
                            rise,
                        )
            elif MPType == 3:
                parm.setAtom(rho=decay, eta=rise, b=N - 1, dicType=6)
                bateDic.setRealAtom(parm, 2 * N)
                realAtomWin = bateDic.getRealAtom()

                for k in range(Nfreq):
                    xi = xi_vec[k]
                    if (xi == 0) or (xi >= ((2 * math.pi) / s)):
                        parm.setAtom(rho=decay, eta=rise, xi=xi, b=N - 1, dicType=6)
                        bateDic.setComplexAtom(parm, N)
                        complexAtomXi = bateDic.getComplexAtom()

                        parm.setAtom(rho=decay, eta=rise, xi=2 * xi, b=N - 1, dicType=6)
                        bateDic.setComplexAtom(parm, N)
                        complexAtom2Xi = bateDic.getComplexAtom()

                maxInnerProd, chosenTau, chosenOptPhase = fastMPKolasaModified(
                    residue,
                    maxInnerProd,
                    chosenOptPhase,
                    chosenTau,
                    dicSize,
                    1,
                    deltaTau,
                    xi,
                    realAtomWin,
                    complexAtomXi,
                    complexAtom2Xi,
                    conv_zxi0_w2,
                    fileName,
                    1.0 / decay,
                )

                if math.fabs(maxInnerProd) > math.fabs(chosenParm.innerProd):
                    setParameters(
                        chosenParm,
                        dicType,
                        maxInnerProd,
                        1.0 / decay,
                        xi,
                        chosenOptPhase,
                        chosenTau,
                        chosenTau,
                        N - 1,
                        rise,
                    )

        elif dicType == 7 and MPType == 3:  # Sigmoide-Exponencial
            parm.setAtom(rho=decay, eta=rise, b=N - 1, s=s, dicType=7)
            sigmoDic.setRealAtom(parm, 2 * N)
            realAtomWin = sigmoDic.getRealAtom()

            for k in range(Nfreq):
                xi = xi_vec[k]
                if (xi == 0) or (xi >= ((2 * math.pi) / s)):
                    parm.setAtom(rho=decay, eta=rise, xi=xi, b=N - 1, s=s, dicType=7)
                    sigmoDic.setComplexAtom(parm, N)
                    complexAtomXi = sigmoDic.getComplexAtom()

                    parm.setAtom(rho=decay, eta=rise, xi=2 * xi, b=N - 1, s=s, dicType=7)
                    sigmoDic.setComplexAtom(parm, N)
                    complexAtom2Xi = sigmoDic.getComplexAtom()

            maxInnerProd, chosenTau, chosenOptPhase = fastMPKolasaModified(
                residue,
                maxInnerProd,
                chosenOptPhase,
                chosenTau,
                dicSize,
                1,
                deltaTau,
                xi,
                realAtomWin,
                complexAtomXi,
                complexAtom2Xi,
                conv_zxi0_w2,
                fileName,
                1.0 / decay,
            )

            if math.fabs(maxInnerProd) > math.fabs(chosenParm.innerProd):
                setParameters(
                    chosenParm,
                    dicType,
                    maxInnerProd,
                    1.0 / decay,
                    xi,
                    chosenOptPhase,
                    chosenTau,
                    chosenTau,
                    N - 1,
                    rise,
                )

        elif dicType == 8 and MPType == 3:  # Chi-Quadrado
            parm.setAtom(rho=decay, eta=rise, s=s, b=N - 1, dicType=8)
            chiDic.setRealAtom(parm, 2 * N)
            realAtomWin = chiDic.getRealAtom()

            for k in range(Nfreq):
                xi = xi_vec[k]
                if (xi == 0) or (xi >= ((2 * math.pi) / s)):
                    parm.setAtom(rho=decay, eta=rise, xi=xi, b=N - 1, dicType=8)
                    chiDic.setComplexAtom(parm, N)
                    complexAtomXi = chiDic.getComplexAtom()

                    parm.setAtom(rho=decay, eta=rise, xi=2 * xi, b=N - 1, dicType=8)
                    chiDic.setComplexAtom(parm, N)
                    complexAtom2Xi = chiDic.getComplexAtom()

            maxInnerProd, chosenTau, chosenOptPhase = fastMPKolasaModified(
                residue,
                maxInnerProd,
                chosenOptPhase,
                chosenTau,
                dicSize,
                1,
                deltaTau,
                xi,
                realAtomWin,
                complexAtomXi,
                complexAtom2Xi,
                conv_zxi0_w2,
                fileName,
                s,
            )

            if math.fabs(maxInnerProd) > math.fabs(chosenParm.innerProd):
                setParameters(
                    chosenParm,
                    dicType,
                    maxInnerProd,
                    1.0 / decay,
                    xi,
                    chosenOptPhase,
                    chosenTau,
                    0,
                    N - 1,
                    rise,
                )


def fastMPKolasaModified(
    residue,
    maxInnerProd,
    chosenOptPhase,
    chosenTau,
    N,
    decincAsymmFlag,
    deltaTau,
    xi,
    realAtomWin,
    complexAtomXi,
    complexAtom2Xi,
    conv_zxi0_w2,
    fileName,
    s,
):
    """Calcula projeções para todos os deslocamentos `tau` em O(N log N) via FFT (Seção 2.2.1).

    Usa zero-padding para comprimento 2N de modo que o produto no domínio da frequência
    equivalha à correlação linear entre o resíduo e a forma de onda protótipo invertida.
    """
    w1 = np.zeros(2 * N, dtype="complex")
    w2 = np.zeros(2 * N, dtype="complex")
    z1 = np.zeros(2 * N, dtype="complex")
    z2 = np.zeros(2 * N, dtype="complex")

    # Reversão temporal da janela (w1) e de seu quadrado (w2) para correlação via convolução
    if len(realAtomWin) == len(complexAtomXi):
        rev = realAtomWin[::-1]
        w1[:N] = rev
        w2[:N] = rev * rev
        z1[:N] = residue + 1j * (complexAtomXi.imag * residue)
        z2[:N] = complexAtom2Xi
    else:
        rev = realAtomWin[::-1]
        w1[:] = rev
        w2[:] = rev * rev
        z1[:N] = residue + 1j * (complexAtomXi.imag * residue)
        z2[:N] = complexAtom2Xi

    # Convoluções lineares via FFT: <x,P>, <x,Q> em conv_zw1 e normas <P,P>, <Q,Q>, <P,Q> em conv_zw2
    conv_zw1 = np.fft.ifft(np.fft.fft(w1) * np.fft.fft(z1))
    conv_zw2 = np.fft.ifft(np.fft.fft(w2) * np.fft.fft(z2))

    if xi == 0:
        conv_zxi0_w2 = conv_zw2.real.copy()
    else:
        conv_zxi0_w2 = np.zeros(len(conv_zw2))

    step_tau = max(1, int(deltaTau))
    for tau in range(0, N, step_tau):
        idx = tau - 1
        innerProd_xp = conv_zw1[idx].real
        innerProd_xq = conv_zw1[idx].imag
        innerProd_pp = 0.5 * (conv_zxi0_w2[idx] + conv_zw2[idx].real)
        innerProd_qq = 0.5 * (conv_zxi0_w2[idx] - conv_zw2[idx].real)
        innerProd_pq = 0.5 * conv_zw2[idx].imag

        a1 = innerProd_xp * innerProd_qq - innerProd_xq * innerProd_pq
        b1 = innerProd_xq * innerProd_pp - innerProd_xp * innerProd_pq

        if (xi == 0) or ((xi * 10000) == math.pi * 10000):
            optPhase = 0.0
            if innerProd_pp > 1e-10:
                innerProd = innerProd_xp / math.sqrt(innerProd_pp)
            else:
                innerProd = 0.0
        elif a1 == 0:
            optPhase = math.pi / 2.0
            if innerProd_qq > 1e-10:
                innerProd = -innerProd_xq / math.sqrt(innerProd_qq)
            else:
                innerProd = 0.0
        else:
            optPhase = math.atan(-(b1 / a1))
            denom_sq = (
                a1 * a1 * innerProd_pp
                + b1 * b1 * innerProd_qq
                + 2 * a1 * b1 * innerProd_pq
            )
            if denom_sq > 1e-10:
                innerProd = (
                    (a1 / math.fabs(a1)) * (innerProd_xp * a1 + innerProd_xq * b1)
                ) / math.sqrt(denom_sq)
            else:
                innerProd = 0.0

        if math.fabs(innerProd) > math.fabs(maxInnerProd):
            maxInnerProd = innerProd
            chosenTau = tau
            chosenOptPhase = optPhase

    return maxInnerProd, chosenTau, chosenOptPhase


def computeOptimumPhase(
    residue, opt_phase, innerProd, signalSize, xi, complexAtom, fileName, s, tau, N
):
    """Calcula a fase ótima e o produto interno no modo MP Clássico (`MPType == 1`)."""
    innerProdReal = float(np.dot(residue[:signalSize], complexAtom[:signalSize].real))
    innerProdImag = float(np.dot(residue[:signalSize], complexAtom[:signalSize].imag))
    innerProdRealImag = float(
        np.dot(complexAtom[:signalSize].real, complexAtom[:signalSize].imag)
    )

    p = float(np.linalg.norm(complexAtom[:signalSize].real))
    q = float(np.linalg.norm(complexAtom[:signalSize].imag))

    a1 = innerProdReal * (q * q) - innerProdImag * innerProdRealImag
    b1 = innerProdImag * (p * p) - innerProdReal * innerProdRealImag

    if (xi == 0) or int(10000 * xi) == int(10000 * np.pi):
        opt_phase = 0.0
        innerProd = innerProdReal / p if p > 1e-12 else 0.0
    elif a1 == 0:
        opt_phase = np.pi / 2.0
        innerProd = -innerProdImag / q if q > 1e-12 else 0.0
    else:
        opt_phase = float(np.arctan(-(b1 / a1)))
        denom = math.sqrt(
            max(0.0, a1 * a1 * p * p + b1 * b1 * q * q + 2 * a1 * b1 * innerProdRealImag)
        )
        innerProd = (
            (a1 / abs(a1)) * (innerProdReal * a1 + innerProdImag * b1) / denom
            if denom > 1e-12
            else 0.0
        )

    return innerProd, opt_phase


def setParameters(parm, dicType, innerProd, s, xi, optPhase, tau, a, b, eta):
    """Preenche o objeto `Atom` com os parâmetros do melhor átomo encontrado na iteração."""
    if dicType == 3:
        parm.setAtom(
            rho=0, xi=xi, phase=optPhase, u=tau, a=a, b=b, eta=eta,
            innerProd=innerProd, s=s, dicType=dicType,
        )
    elif dicType in (4, 5, 6, 7, 8):
        parm.setAtom(
            rho=1.0 / s, xi=xi, phase=optPhase, u=tau, a=a, b=b, eta=eta,
            innerProd=innerProd, s=s, dicType=dicType,
        )
    else:
        print(f"DicType Inválido: {dicType}")


def adjustParameters(residue, parm):
    """Ajusta fase para [0, 2*pi) e garante coeficiente `innerProd >= 0` antes de gravar no `.sba`."""
    dic_map = {
        4: Dictionary.GabDic,
        5: Dictionary.TriangDic,
        6: Dictionary.BateDic,
        7: Dictionary.SigmoDic,
        8: Dictionary.ChiDic,
    }
    cls = dic_map.get(int(parm.dicType))
    if cls is not None:
        dic = cls()
        dic.setSignalSize(len(residue))
        dic.adjustParameters(residue, parm)
    elif int(parm.dicType) != 3:
        print(f"Invalid Dictionary Type: {parm.dicType}")


def updateResidue(residue, dicSize, parm):
    """Subtrai do resíduo atual a contribuição `innerProd * realAtom` do átomo escolhido."""
    dicType = int(parm.dicType)
    if dicType == 3:
        realAtom = np.zeros(dicSize)
        realAtom[int(parm.u)] = 1.0
    else:
        dic_map = {
            4: Dictionary.GabDic,
            5: Dictionary.TriangDic,
            6: Dictionary.BateDic,
            7: Dictionary.SigmoDic,
            8: Dictionary.ChiDic,
        }
        cls = dic_map.get(dicType)
        if cls is not None:
            dic = cls()
            dic.setSignalSize(dicSize)
            dic.setRealAtom(parm, dicSize)
            realAtom = dic.getRealAtom()
        else:
            print(f"Invalid Dictionary Type: {dicType}")
            realAtom = np.zeros(dicSize)

    return residue - realAtom * parm.innerProd


def decompEDA(
    inputFile,
    config_dir=".",
    panel_decomp=None,
    panel_block=None,
    panel_dic=None,
    output_dir=".",
    flag_ml_override=None,
    model_path=None,
    scaler_path=None,
    gabor_threshold=None,
    random_dic=False,
    seed=None,
    max_iter_override=None,
    init_block_override=None,
    final_block_override=None,
    quiet=False,
):
    """Executa a decomposição atômica de um arquivo `.wav` de sinal EDA e salva `.sba`."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    cfg_dir = Path(config_dir)
    p_decomp = Path(panel_decomp) if panel_decomp else cfg_dir / "panelDecomp.dat"
    p_block = Path(panel_block) if panel_block else cfg_dir / "panelBlockRange.dat"
    p_dic = Path(panel_dic) if panel_dic else cfg_dir / "panelDictionary.dat"

    origSignal, Fs = sf.read(str(inputFile))
    if origSignal.ndim > 1:
        origSignal = origSignal[:, 0]
    signalSize = len(origSignal)

    blockRange = PanelFiles.FileDecompBlockRange()
    blockRange.loadData(str(p_block))

    decompData = PanelFiles.FileDecomp()
    decompData.loadData(str(p_decomp))

    dicData = PanelFiles.FileDictionary()
    dicData.loadData(str(p_dic))

    flag_ml = decompData.getFlagML() if flag_ml_override is None else int(flag_ml_override)
    nMaxStep = decompData.getMaxIter() if max_iter_override is None else int(max_iter_override)

    # Carregamento tardio (lazy import) do Keras apenas quando o seletor RNA está ativo
    scaler = None
    net1 = None
    if flag_ml == 1 and not random_dic:
        if not model_path or not scaler_path:
            raise ValueError(
                "Modo ML ativado (Usa rede = 1), mas --model e/ou --scaler não foram informados."
            )
        from keras.models import load_model

        with open(scaler_path, "rb") as sf_pkl:
            scaler = pickle.load(sf_pkl)
        net1 = load_model(str(model_path))

    chosenDic = decompData.getDicType()
    chosenNet = 0

    block_hop = blockRange.getBlockHop()
    block_size = blockRange.getBlockSize()
    block_shift = blockRange.getBlockShift()

    numBlock = math.ceil(signalSize / block_hop)
    initBlock = blockRange.getInitBlock() if init_block_override is None else int(init_block_override)
    finalBlock = blockRange.getFinalBlock() if final_block_override is None else int(final_block_override)
    if finalBlock == 9999 or finalBlock > numBlock:
        finalBlock = numBlock

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(inputFile).stem
    sba_path = out_dir / f"{stem}_b{initBlock}-{finalBlock}.sba"

    nbits = math.ceil(math.log10(block_size) / math.log10(2))
    dicSize = int(math.pow(2.0, nbits))
    L = math.ceil(math.log10(dicSize) / math.log10(2))

    tolAppRatio = decompData.getApproxRatioTarget()
    snrTarget = decompData.getSNRTarget()
    orig_norm = float(np.linalg.norm(origSignal))

    with open(sba_path, "w", encoding="utf-8") as f:
        f.write(f"Sign. Type :          {decompData.getSigType():5d}\n")
        f.write(f"No. Signals:          {1:5d}\n")
        f.write(f"Signal Size:       {signalSize:8d}\n")
        f.write(f"Block Shift:          {block_shift:5d}\n")
        f.write(f"Block Hop:            {block_hop:5d}\n")
        f.write(f"Block Size:           {block_size:5d}\n")
        f.write(f"Samp. Freq :     {Fs:10.2f}\n")
        f.write(f"Init. Block:          {initBlock:5d}\n")
        f.write(f"Final Block:          {finalBlock:5d}\n")
        f.write("XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX\n")
        f.write(f"Signal:               {1:5d}\n")
        f.write(f"Norm:            {orig_norm:10.5f}\n")

        chosenParm = AtomClass.Atom()
        approxRatio = np.zeros(L)
        dicAtoms = 0

        if orig_norm != 0:
            for j in range(initBlock - 1, finalBlock):
                residue = np.zeros(dicSize)
                a0 = -1
                b0 = dicSize
                befSupInnerP = 0.0
                aftSupInnerP = 0.0
                endFlag = 0

                # Extração do bloco j com preenchimento por zeros (zero-padding) no último bloco
                start_idx = j * block_hop + block_shift
                end_idx = min(start_idx + dicSize, signalSize)
                if start_idx < signalSize:
                    seg = origSignal[start_idx:end_idx]
                    residue[: len(seg)] = seg

                initBlockNorm = float(np.linalg.norm(residue))
                # Normalização pelo sinal inteiro (convenção do formato .sba)
                residue = residue / orig_norm

                f.write("--------------------------------------------------------------\n")
                f.write(f"Block:                    {j + 1}\n")
                f.write(f"Norm:                     {initBlockNorm}\n")
                f.write(
                    "No.        Coef.           Decaying        Freq            Phase        "
                    "Tau    Ti    Tf      Rising      dicType PrevAtom  AppRatio   meanAppRat "
                    "befSup     aftSup     normRatio  SNR(dB)   chosenNet\n"
                )

                if initBlockNorm == 0:
                    f.write("99999\n")
                    if j == finalBlock - 1:
                        f.write("88888\n")
                    continue

                approxRatio.fill(0.0)
                last_app_ratio = 1.0
                switched_to_gabor = False

                for step in range(nMaxStep):
                    if flag_ml == 1:
                        if random_dic:
                            chosenDic = random.choice([4, 6, 7])
                            chosenNet = 1
                        elif gabor_threshold is not None and (
                            switched_to_gabor or (step > 0 and last_app_ratio <= gabor_threshold)
                        ):
                            # Chaveamento para Gabor quando resíduo se assemelha a ruído (Cap. 3.5)
                            switched_to_gabor = True
                            chosenDic = 4
                            chosenNet = 0
                        else:
                            chosenDic, chosenNet = DANNO(residue, dicSize, scaler, net1)
                    else:
                        chosenDic = decompData.getDicType()
                        chosenNet = 0

                    matchingPursuit(
                        residue,
                        chosenParm,
                        dicSize,
                        dicData,
                        decompData,
                        step,
                        chosenDic,
                        dicAtoms,
                        a0,
                        b0,
                        decompData.getFlagOMP(),
                        Fs,
                    )

                    # Taxa de aproximação lambda = |<r, g>| / ||r|| (Eq. 80 da dissertação)
                    res_norm_before = float(np.linalg.norm(residue))
                    cur_app_ratio = (
                        math.fabs(chosenParm.innerProd / res_norm_before)
                        if res_norm_before > 1e-15
                        else 0.0
                    )
                    approxRatio[step % L] = cur_app_ratio
                    last_app_ratio = cur_app_ratio
                    meanApproxRatio = float(np.mean(approxRatio))

                    adjustParameters(residue, chosenParm)

                    if decompData.getFlagOMP() == 0:
                        residue = updateResidue(residue, dicSize, chosenParm)
                        res_norm_after = float(np.linalg.norm(residue))
                        if res_norm_after > 1e-15:
                            SNR = 20.0 * math.log10((initBlockNorm / orig_norm) / res_norm_after)
                            # Mantém a convenção original do .sba (initBlockNorm / ||res||)
                            SNR_sba = 20.0 * math.log10(initBlockNorm / res_norm_after)
                        else:
                            SNR_sba = 999.0
                    else:
                        SNR_sba = 0.0

                    f.write(
                        f"{step + 1:5d} {chosenParm.innerProd:15.8f} {chosenParm.rho:15.8f}"
                        f" {chosenParm.xi:15.8f} {chosenParm.phase:15.8f} {int(chosenParm.u):5d}"
                        f" {int(chosenParm.a):5d} {int(chosenParm.b):5d} {chosenParm.eta:15.8f}"
                        f" {int(chosenParm.dicType):5d}    {int(chosenParm.prevAtom):5d}"
                        f"    {cur_app_ratio:15.7f} {meanApproxRatio:10.7f}"
                        f" {befSupInnerP:15.7f} {aftSupInnerP:15.7f}"
                        f" {orig_norm / initBlockNorm:15.7f} {SNR_sba:10.7f} {chosenNet:5d}\n"
                    )

                    if (
                        (meanApproxRatio <= tolAppRatio)
                        or (step >= nMaxStep - 1)
                        or (SNR_sba >= snrTarget)
                        or (math.fabs(chosenParm.innerProd) <= 1e-12)
                    ):
                        endFlag = 1

                    if endFlag == 1:
                        f.write("99999\n")
                        if j == finalBlock - 1:
                            f.write("88888\n")
                        break

                    if not quiet:
                        print(f"Bloco: {j + 1}/{finalBlock} ----- step: {step + 1}/{nMaxStep}")

    return sba_path


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Decomposição Atômica de Sinais de EDA (Matching Pursuit + RNA)."
    )
    parser.add_argument("filename", help="Caminho para o arquivo .wav de entrada")
    parser.add_argument(
        "--config-dir",
        default=".",
        help="Diretório com panelDecomp.dat, panelBlockRange.dat e panelDictionary.dat",
    )
    parser.add_argument("--panel-decomp", default=None, help="Caminho explícito para panelDecomp.dat")
    parser.add_argument("--panel-block", default=None, help="Caminho explícito para panelBlockRange.dat")
    parser.add_argument("--panel-dic", default=None, help="Caminho explícito para panelDictionary.dat")
    parser.add_argument("--output-dir", default=".", help="Diretório de saída para o arquivo .sba")
    parser.add_argument(
        "--flag-ml",
        type=int,
        choices=[0, 1],
        default=None,
        help="Sobrescreve 'Usa rede' (0=MP padrão, 1=Seletor RNA)",
    )
    parser.add_argument("--model", default=None, help="Caminho para o modelo Keras (.h5)")
    parser.add_argument("--scaler", default=None, help="Caminho para o StandardScaler (.pkl)")
    parser.add_argument(
        "--gabor-threshold",
        type=float,
        default=None,
        help="Limiar de taxa de aproximação para chavear para Gabor (ex.: 0.44, 0.66, 0.81, 0.90)",
    )
    parser.add_argument(
        "--random-dic",
        action="store_true",
        help="Seleciona aleatoriamente entre Gabor(4), Bateman(6) e Sigmoide(7) (baseline Cap. 3.5)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Semente aleatória para reprodutibilidade")
    parser.add_argument("--max-iter", type=int, default=None, help="Sobrescreve o número máximo de iterações")
    parser.add_argument("--init-block", type=int, default=None, help="Sobrescreve o bloco inicial")
    parser.add_argument("--final-block", type=int, default=None, help="Sobrescreve o bloco final")
    parser.add_argument("--quiet", action="store_true", help="Reduz saída no console")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    start = timeit.default_timer()
    out_sba = decompEDA(
        inputFile=args.filename,
        config_dir=args.config_dir,
        panel_decomp=args.panel_decomp,
        panel_block=args.panel_block,
        panel_dic=args.panel_dic,
        output_dir=args.output_dir,
        flag_ml_override=args.flag_ml,
        model_path=args.model,
        scaler_path=args.scaler,
        gabor_threshold=args.gabor_threshold,
        random_dic=args.random_dic,
        seed=args.seed,
        max_iter_override=args.max_iter,
        init_block_override=args.init_block,
        final_block_override=args.final_block,
        quiet=args.quiet,
    )
    stop = timeit.default_timer()
    print(f"Arquivo gerado: {out_sba}")
    print(f"Tempo total: {stop - start:.2f} s")
