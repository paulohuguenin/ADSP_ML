"""Estrutura de dados de um átomo selecionado pelo Matching Pursuit.

Módulo importado por `Decomp.py`, `Dictionary.py` e `readSBA.py` (não é executado diretamente).
"""


class Atom:
    """Armazena os parâmetros físicos e de indexação de um átomo do dicionário."""

    def __init__(self):
        self.innerProd = 0.0      # Coeficiente de projeção <resíduo, átomo>
        self.s = 0.0              # Escala (largura temporal)
        self.rho = 0.0            # Taxa de decaimento (1/s em Gabor; decaimento em Bateman/Sigmoide)
        self.xi = 0.0             # Frequência angular de modulação (0 rad/amostra para EDA)
        self.phase = 0.0          # Fase ótima em radianos (0 ou pi para átomos não modulados)
        self.u = 0                # Deslocamento temporal (tau) em amostras
        self.a = 0                # Início do suporte temporal do átomo
        self.b = 0                # Fim do suporte temporal do átomo
        self.nextAtom = 0         # Índice do átomo seguinte (compatibilidade .sba)
        self.prevAtom = 0         # Índice do átomo anterior (compatibilidade .sba)
        self.origAtomIndex = 0    # Índice original no dicionário
        self.eta = 0.0            # Taxa de subida (Bateman/Sigmoide) ou grau de liberdade (Chi2)
        self.dicType = 0          # Código do subdicionário: 3=Impulso, 4=Gabor, 5=Triang, 6=Bateman, 7=Sigmoide, 8=Chi2

    def __str__(self):
        return (
            f"innerProd={self.innerProd}, rho={self.rho}, "
            f"Tau={self.u}, eta={self.eta}, dicType={self.dicType}"
        )

    def setAtom(
        self,
        rho=0.0,
        xi=0.0,
        phase=0.0,
        u=0,
        a=0,
        b=0,
        eta=0.0,
        innerProd=0.0,
        s=0.0,
        nextAtom=0,
        prevAtom=0,
        origAtomIndex=0,
        dicType=0,
    ):
        self.innerProd = innerProd
        self.s = s
        self.rho = rho
        self.xi = xi
        self.phase = phase
        self.u = u
        self.a = a
        self.b = b
        self.nextAtom = nextAtom
        self.prevAtom = prevAtom
        self.origAtomIndex = origAtomIndex
        self.eta = eta
        self.dicType = dicType
