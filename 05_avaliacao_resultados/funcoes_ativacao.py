"""Gráficos das funções de ativação usadas na revisão teórica de RNAs (Seção 3.1.1 — Figuras 33 e 34).

Exemplos de uso:
  python funcoes_ativacao.py --func sigmoide --out sigmoide.png
  python funcoes_ativacao.py --func relu --out relu.png
  python funcoes_ativacao.py --func tanh --out tanh.png
"""

import argparse
import numpy as np
from matplotlib import pyplot as plt


def sigmoide(x, derivative=False):
    """Função Sigmoide: phi(x) = 1 / (1 + exp(-x)) e sua derivada."""
    s = 1.0 / (1.0 + np.exp(-x))
    return s * (1.0 - s) if derivative else s


def tanh(x, derivative=False):
    """Tangente hiperbólica e sua derivada."""
    t = np.tanh(x)
    return 1.0 - t**2 if derivative else t


def relu(x, derivative=False):
    """Unidade Linear Retificada (ReLU): max(0, x) e sua derivada."""
    if derivative:
        return (x >= 0).astype(np.float32)
    return np.maximum(0.0, x)


def leaky_relu(x, alpha=0.2, derivative=False):
    """Leaky ReLU com inclinação `alpha` para x < 0."""
    assert 0 < alpha < 1
    if derivative:
        return np.where(x >= 0, 1.0, alpha).astype(np.float32)
    return np.where(x >= 0, x, alpha * x)


def elu(x, alpha=1.0, derivative=False):
    """Exponential Linear Unit (ELU) e sua derivada."""
    if derivative:
        return np.where(x >= 0, 1.0, alpha * np.exp(x))
    return np.where(x >= 0, x, alpha * (np.exp(x) - 1.0))


FUNCOES = {
    "sigmoide": (sigmoide, "Sigmoide"),
    "relu": (relu, "ReLU"),
    "tanh": (tanh, "Tanh"),
    "leaky_relu": (leaky_relu, "Leaky ReLU"),
    "elu": (elu, "ELU"),
}


def plot_func_deriv(func, name, out_path=None):
    """Plota a função de ativação e sua derivada em [-5, 5]."""
    x = np.linspace(-5, 5, 500)
    y = func(x)
    dy = func(x, derivative=True)

    plt.figure(figsize=(7, 4.5))
    plt.plot(x, y, label=name, lw=2, color="blue")
    plt.plot(x, dy, label="Derivada", lw=1.5, linestyle="--", color="orange")
    plt.xlabel("x", fontsize=12)
    plt.ylabel(r"$\varphi(x)$", fontsize=12)
    plt.title(f"Função de Ativação: {name}")
    plt.legend()
    plt.grid(True, alpha=0.4)
    plt.tight_layout()

    if out_path:
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Gráfico salvo em: {out_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Gera gráficos das funções de ativação (Cap. 3.1.1).")
    parser.add_argument(
        "--func",
        default="sigmoide",
        choices=list(FUNCOES.keys()),
        help="Função de ativação a plotar (padrão: sigmoide)",
    )
    parser.add_argument("--out", default=None, help="Arquivo PNG de saída (se omitido, exibe na tela)")
    args = parser.parse_args()

    func, label = FUNCOES[args.func]
    plot_func_deriv(func, label, out_path=args.out)


if __name__ == "__main__":
    main()
