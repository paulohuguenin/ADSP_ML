"""Subdicionários paramétricos para decomposição atômica de sinais de EDA (Capítulo 2).

Cada classe gera o átomo real (normalizado em norma L2) e o átomo complexo auxiliar
usado no cálculo rápido via FFT (`fastMPKolasaModified`).

Códigos `dicType` utilizados em `panelDictionary*.dat` e nos arquivos `.sba`:
  3 = Impulso | 4 = Gabor | 5 = Triangular | 6 = Bateman | 7 = Sigmoide-Exponencial | 8 = Chi-Quadrado
"""

import math
import numpy as np
from scipy.stats import chi2


def _default_approx_ratio(signalSize):
    """Retorna a taxa de aproximação de referência por tamanho de bloco (64 a 4096)."""
    lambda_med_ger = [0.3, 0.22, 0.18, 0.13, 0.12, 0.09, 0.065]
    mapping = {
        64: lambda_med_ger[0],
        128: lambda_med_ger[1],
        256: lambda_med_ger[2],
        512: lambda_med_ger[3],
        1024: lambda_med_ger[4],
        2048: lambda_med_ger[5],
        4096: lambda_med_ger[6],
    }
    return mapping.get(signalSize, 0.0)


def _adjust_phase_and_sign(chosenParm):
    """Normaliza a fase para [0, 2*pi) e garante coeficiente positivo (invertendo fase em +pi se negativo)."""
    if int(1e10 * chosenParm.phase) == 0:
        chosenParm.phase = 0.0
    if chosenParm.phase >= (2 * math.pi):
        chosenParm.phase -= 2 * math.pi
    if chosenParm.phase < 0:
        chosenParm.phase += 2 * math.pi
    if chosenParm.innerProd < 0.0:
        chosenParm.phase += math.pi
        chosenParm.innerProd = -chosenParm.innerProd


class Dictionary:
    """Classe base para subdicionários."""

    def __init__(self):
        self.signalSize = 0
        self.m_signalSize = 0
        self.m_complexAtom = []
        self.m_realAtom = []
        self.rAtomNorm = 0

    def setSignalSize(self, signalSize):
        self.signalSize = signalSize

    def setComplexAtom(self, parameters, N):
        raise NotImplementedError

    def setRealAtom(self, parameters, N):
        raise NotImplementedError

    def getSignalSize(self, parameters=None):
        return self.signalSize

    def getComplexAtom(self):
        return self.m_complexAtom

    def getRealAtom(self):
        return self.m_realAtom


class BateDic:
    """Subdicionário de Bateman (dicType = 6): g(n) = K * (exp(-rho*(n-u)) - exp(-eta*(n-u)))."""

    def __init__(self):
        self.rho = 0
        self.xi = 0
        self.phi = 0
        self.u = 0
        self.a = 0
        self.b = 0
        self.beta = 0
        self.signalSize = 0
        self.complexAtom = []
        self.realAtom = []
        self.normr = 0.0

    def setSignalSize(self, signalSize):
        self.signalSize = signalSize

    def getSignalSize(self, parameters=None):
        return self.signalSize

    def setComplexAtom(self, parameters, N):
        self.rho = parameters.rho
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.a = parameters.a
        self.b = parameters.b
        self.beta = parameters.eta

        self.complexAtom = np.zeros(N, dtype="complex")
        delta = 0

        if self.rho >= 0:
            self.u = self.a
            for n in range(N):
                if (n < self.u) or (n > self.b):
                    self.complexAtom[n] = complex(0.0, 0.0)
                else:
                    if self.xi != 0:
                        env = math.exp(-self.rho * (n - self.u)) - math.exp(
                            -self.beta * (n - self.u)
                        )
                        self.complexAtom[n] = complex(
                            env * math.cos((self.xi * n) + self.phi),
                            env * math.sin(self.xi * n),
                        )
                    else:
                        self.complexAtom[n] = complex(1.0, 0.0)
        else:
            self.u = N - 1 - self.b
            for n in range(N):
                idx = N - 1 - n
                self.complexAtom[idx] = 0
                if n >= self.u:
                    env = math.exp(-self.rho * (self.beta * n - self.u)) - math.exp(
                        -self.rho * (delta * n - self.u)
                    )
                    if self.xi != 0:
                        self.complexAtom[idx] = env * math.cos(
                            (self.xi * (N - 1 - n)) + self.phi
                        )
                    else:
                        self.complexAtom[idx] = env * math.cos(self.phi)

    def getComplexAtom(self):
        return self.complexAtom

    def setRealAtom(self, parameters, N):
        self.rho = parameters.rho
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.a = parameters.a
        self.b = parameters.b
        self.beta = parameters.eta

        self.realAtom = np.zeros(N)
        delta = 0
        peak = 0.0
        if self.rho > 0:
            self.u = self.a
            for n in range(N):
                if (n < self.u) or (n > self.b):
                    self.realAtom[n] = 0.0
                else:
                    env = math.exp(-self.rho * (n - self.u)) - math.exp(
                        -self.beta * (n - self.u)
                    )
                    if self.xi != 0:
                        self.realAtom[n] = env * math.cos((self.xi * n) + self.phi)
                    else:
                        self.realAtom[n] = env * math.cos(self.phi)

                if math.fabs(peak) < math.fabs(self.realAtom[n]):
                    peak = self.realAtom[n]

            if math.fabs(peak) < 1e-10:
                self.realAtom.fill(0.0)
        else:
            self.u = N - 1 - self.b
            for n in range(N):
                idx = N - 1 - n
                self.realAtom[idx] = 0.0
                if n >= self.u:
                    env = math.exp(-self.rho * (self.beta * n - self.u)) - math.exp(
                        -self.rho * (delta * n - self.u)
                    )
                    if self.xi != 0:
                        self.realAtom[idx] = env * math.cos(
                            (self.xi * (N - 1 - n)) + self.phi
                        )
                    else:
                        self.realAtom[idx] = env * math.cos(self.phi)

        norm_val = np.linalg.norm(self.realAtom)
        if norm_val != 0:
            self.normr = norm_val
            self.realAtom = self.realAtom / norm_val

    def getRealAtom(self):
        return self.realAtom

    def getAtomNorm(self):
        return self.normr

    def adjustParameters(self, residue, chosenParm):
        _adjust_phase_and_sign(chosenParm)

    def getApproxRatio(self, signalSize):
        return _default_approx_ratio(signalSize)


class GabDic:
    """Subdicionário de Gabor (dicType = 4): g(n) = K * 2^(1/4) * exp(-pi * ((n-u)/s)^2)."""

    def __init__(self):
        self.s = 0
        self.rho = 0
        self.xi = 0
        self.phi = 0
        self.u = 0
        self.a = 0
        self.b = 0
        self.beta = 0
        self.signalSize = 0
        self.complexAtom = []
        self.realAtom = []
        self.normr = 0.0

    def setSignalSize(self, signalSize):
        self.signalSize = signalSize

    def getSignalSize(self, parameters=None):
        return self.signalSize

    def setComplexAtom(self, parameters, N):
        self.rho = parameters.rho
        self.s = parameters.s
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.a = parameters.a
        self.b = parameters.b

        self.complexAtom = np.zeros(N, dtype="complex")
        c0 = math.pow(2.0, 0.25)

        if self.rho == 0:
            for n in range(N):
                if self.xi != 0:
                    self.complexAtom[n] = complex(
                        c0 * math.cos(self.xi * n), c0 * math.sin(self.xi * n)
                    )
                else:
                    self.complexAtom[n] = complex(1.0, 0.0)
        else:
            for n in range(N):
                g = c0 * math.exp(-np.pi * math.pow((n - self.u) * self.rho, 2))
                if self.xi != 0:
                    self.complexAtom[n] = complex(
                        g * math.cos(self.xi * n), g * math.sin(self.xi * n)
                    )
                else:
                    self.complexAtom[n] = complex(g, 0.0)

    def getComplexAtom(self):
        return self.complexAtom

    def setRealAtom(self, parameters, N):
        self.rho = parameters.rho
        self.s = parameters.s
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.a = parameters.a
        self.b = parameters.b
        self.beta = parameters.eta

        self.realAtom = np.zeros(N)
        c0 = math.pow(2.0, 0.25)
        peak = 0.0

        for n in range(N):
            g = c0 * math.exp(-np.pi * math.pow((n - self.u) * self.rho, 2))
            if self.xi != 0:
                self.realAtom[n] = g * math.cos((self.xi * n) + self.phi)
            else:
                self.realAtom[n] = g * math.cos(self.phi)
            if math.fabs(peak) < math.fabs(self.realAtom[n]):
                peak = self.realAtom[n]

        if math.fabs(peak) < 1e-10:
            self.realAtom.fill(0.0)

        norm_val = np.linalg.norm(self.realAtom)
        if norm_val != 0:
            self.normr = norm_val
            self.realAtom = self.realAtom / norm_val

    def getRealAtom(self):
        return self.realAtom

    def getAtomNorm(self):
        return self.normr

    def adjustParameters(self, residue, chosenParm):
        _adjust_phase_and_sign(chosenParm)

    def getApproxRatio(self, signalSize):
        return _default_approx_ratio(signalSize)


class TriangDic:
    """Subdicionário Triangular (dicType = 5): pulso triangular assimétrico (legado)."""

    def __init__(self):
        self.s = 0
        self.rho = 0
        self.xi = 0
        self.phi = 0
        self.u = 0
        self.a = 0
        self.b = 0
        self.beta = 0
        self.signalSize = 0
        self.complexAtom = []
        self.realAtom = []
        self.normr = 0.0

    def setSignalSize(self, signalSize):
        self.signalSize = signalSize

    def getSignalSize(self, parameters=None):
        return self.signalSize

    def setComplexAtomExp(self, parameters, N):
        self.rho = parameters.rho
        self.s = parameters.s
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.a = parameters.a
        self.b = parameters.b
        delta = 0

        self.complexAtom = np.zeros(N, dtype="complex")

        if self.rho >= 0:
            self.u = self.a
            for n in range(N):
                if n >= self.u:
                    env = math.exp(-self.rho * (n - self.u))
                    if self.xi != 0:
                        self.complexAtom[n] = complex(
                            env * math.cos(self.xi * n), env * math.sin(self.xi * n)
                        )
                    else:
                        self.complexAtom[n] = complex(env, 0.0)
        else:
            self.u = N - 1 - self.b
            for n in range(N):
                idx = N - 1 - n
                self.complexAtom[idx] = 0
                if n >= self.u:
                    env = math.exp(-self.rho * (self.beta * n - self.u)) - math.exp(
                        -self.rho * (delta * n - self.u)
                    )
                    if self.xi != 0:
                        self.complexAtom[idx] = env * math.cos(
                            (self.xi * (N - 1 - n)) + self.phi
                        )
                    else:
                        self.complexAtom[idx] = env * math.cos(self.phi)

        for n in range(min(int(self.a), N)):
            self.complexAtom[n] = complex(0.0, 0.0)
        for n in range(max(0, int(self.b) + 1), N):
            self.complexAtom[n] = complex(0.0, 0.0)

    def getComplexAtomExp(self):
        return self.complexAtom

    def setComplexAtom(self, parameters, N):
        self.rho = parameters.rho
        self.s = parameters.s
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.a = parameters.a
        self.b = parameters.b

        TL = self.u - self.a
        TC = self.u
        TR = self.u + self.s - 1 - self.a
        h = 2.0 / (TR - TL)

        self.complexAtom = np.zeros(N, dtype="complex")

        for n in range(N):
            if n <= TL and TC != TL:
                self.complexAtom[n] = complex(0, 0)
            elif TL < n < TC:
                self.complexAtom[n] = complex(
                    h * ((n - TL) / (TC - TL)) * math.cos(self.xi * n),
                    math.sin(self.xi * n),
                )
            elif n == TC:
                self.complexAtom[n] = complex(
                    h * math.cos(self.xi * n), math.sin(self.xi * n)
                )
            elif TC < n < TR:
                self.complexAtom[n] = complex(
                    h * ((TR - n) / (TR - TC)) * math.cos(self.xi * n),
                    math.sin(self.xi * n),
                )
            elif n >= TR and TC != TR:
                self.complexAtom[n] = complex(0, 0)

        for n in range(max(0, min(int(TL), N))):
            self.complexAtom[n] = complex(0, 0)
        for n in range(max(0, int(math.ceil(TR))), N):
            self.complexAtom[n] = complex(0, 0)

    def getComplexAtom(self):
        return self.complexAtom

    def setRealAtom(self, parameters, N):
        self.rho = parameters.rho
        self.s = parameters.s
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.a = parameters.a
        self.b = parameters.b
        self.beta = parameters.eta

        TL = self.u - self.a
        TC = self.u
        TR = self.u + self.s - 1 - self.a
        h = 2.0 / (TR - TL)

        self.realAtom = np.zeros(N)
        peak = 0.0
        for n in range(N):
            if n <= TL and TC != TL:
                self.realAtom[n] = 0.0
            elif TL < n < TC:
                self.realAtom[n] = (
                    h * ((n - TL) / (TC - TL)) * math.cos(self.xi * n + self.phi)
                )
            elif n == TC:
                self.realAtom[n] = h * math.cos(self.xi * n + self.phi)
            elif TC < n < TR:
                self.realAtom[n] = (
                    h * ((TR - n) / (TR - TC)) * math.cos(self.xi * n + self.phi)
                )
            elif n >= TR and TC != TR:
                self.realAtom[n] = 0.0

            if math.fabs(peak) < math.fabs(self.realAtom[n]):
                peak = self.realAtom[n]

        if math.fabs(peak) < 1e-10:
            self.realAtom = np.zeros(N)
        else:
            norm_val = np.linalg.norm(self.realAtom)
            if norm_val != 0:
                self.normr = norm_val
                self.realAtom = self.realAtom / norm_val

    def getRealAtom(self):
        return self.realAtom

    def getAtomNorm(self):
        return self.normr

    def adjustParameters(self, residue, chosenParm):
        _adjust_phase_and_sign(chosenParm)

    def getApproxRatio(self, signalSize):
        return _default_approx_ratio(signalSize)


class SigmoDic:
    """Subdicionário Sigmoide-Exponencial (dicType = 7): g(n) = K * exp(-rho*(n-u)) / (1 + (eta*(n-u))^-2)^2."""

    def __init__(self):
        self.s = 0
        self.rho = 0
        self.xi = 0
        self.phi = 0
        self.u = 0
        self.eta = 0
        self.beta = 0
        self.b = 0
        self.signalSize = 0
        self.complexAtom = []
        self.realAtom = []
        self.normr = 0.0

    def setSignalSize(self, signalSize):
        self.signalSize = signalSize

    def getSignalSize(self, parameters=None):
        return self.signalSize

    def _sigmo_val(self, dt):
        # Evita divisao por zero quando dt == 0 (limite matematico e 0.0)
        if dt <= 0 or self.eta == 0:
            return 0.0
        term = self.eta * dt
        denom = (1.0 + (term**-2)) ** 2
        return math.exp(-(self.rho * dt)) / denom

    def setComplexAtom(self, parameters, N):
        self.rho = parameters.rho
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.eta = parameters.eta

        self.complexAtom = np.zeros(N, dtype="complex")
        for n in range(N):
            if self.xi != 0:
                val = self._sigmo_val(n - self.u)
                self.complexAtom[n] = complex(
                    val * math.cos((n * self.xi) + self.phi),
                    val * math.sin((n * self.xi) + self.phi),
                )
            else:
                self.complexAtom[n] = complex(1.0, 0.0)

    def getComplexAtom(self):
        return self.complexAtom

    def setRealAtom(self, parameters, N):
        self.rho = parameters.rho
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.u = parameters.u
        self.eta = parameters.eta
        self.b = parameters.b
        peak = 0.0

        self.realAtom = np.zeros(N)
        for n in range(N):
            if n < self.u or n > self.b:
                self.realAtom[n] = 0.0
            else:
                val = self._sigmo_val(n - self.u)
                if self.xi != 0:
                    self.realAtom[n] = val * math.cos((n * self.xi) + self.phi)
                else:
                    self.realAtom[n] = val * math.cos(self.phi)
            if math.fabs(peak) < math.fabs(self.realAtom[n]):
                peak = self.realAtom[n]

        if math.fabs(peak) < 1e-10:
            self.realAtom.fill(0.0)

        norm_val = np.linalg.norm(self.realAtom)
        if norm_val != 0:
            self.normr = norm_val
            self.realAtom = self.realAtom / norm_val

    def getRealAtom(self):
        return self.realAtom

    def getAtomNorm(self):
        return self.normr

    def adjustParameters(self, residue, chosenParm):
        _adjust_phase_and_sign(chosenParm)

    def getApproxRatio(self, signalSize):
        return _default_approx_ratio(signalSize)


class ChiDic:
    """Subdicionário Chi-Quadrado (dicType = 8): PDF qui-quadrado com grau de liberdade `eta` e escala `1/rho`."""

    def __init__(self):
        self.rho = 0
        self.eta = 0
        self.u = 0
        self.xi = 0
        self.phi = 0
        self.b = 0
        self.signalSize = 0
        self.complexAtom = []
        self.realAtom = []
        self.normr = 0.0

    def setSignalSize(self, signalSize):
        self.signalSize = signalSize

    def getSignalSize(self, parameters=None):
        return self.signalSize

    def setComplexAtom(self, parameters, N):
        self.rho = parameters.rho  # 1/Scale
        self.u = parameters.u
        self.xi = parameters.xi
        self.phi = parameters.phase
        self.eta = parameters.eta  # Graus de liberdade
        self.b = parameters.b

        self.complexAtom = np.zeros(N, dtype="complex")
        for n in range(N):
            if n < self.u or n > self.b:
                self.complexAtom[n] = complex(0.0, 0.0)
            else:
                if self.xi != 0:
                    val = chi2.pdf(n, self.eta, self.u, 1.0 / self.rho)
                    self.complexAtom[n] = complex(
                        val * math.cos(self.xi * n + self.phi),
                        val * math.sin(self.xi * n + self.phi),
                    )
                else:
                    self.complexAtom[n] = complex(1.0, 0.0)

    def getComplexAtom(self):
        return self.complexAtom

    def setRealAtom(self, parameters, N):
        self.rho = parameters.rho
        self.eta = parameters.eta
        self.u = parameters.u
        self.xi = parameters.xi
        self.phi = parameters.phase

        n = np.arange(N)
        self.realAtom = chi2.pdf(n, self.eta, self.u, 1.0 / self.rho) * np.cos(
            self.xi * n + self.phi
        )

        norm_val = np.linalg.norm(self.realAtom)
        if norm_val != 0:
            self.normr = norm_val
            self.realAtom = self.realAtom / norm_val

    def getRealAtom(self):
        return self.realAtom

    def getAtomNorm(self):
        return self.normr

    def adjustParameters(self, residue, chosenParm):
        _adjust_phase_and_sign(chosenParm)

    def getApproxRatio(self, signalSize):
        return _default_approx_ratio(signalSize)
