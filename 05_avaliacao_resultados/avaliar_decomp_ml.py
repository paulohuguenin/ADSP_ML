"""Avaliação comparativa do SNR médio da decomposição MP vs MP+RNA (Seção 3.5 — Fig. 51 e 52).

Lê os arquivos `.sba` gerados por `02_decomposicao_python/rodar_experimentos.py`
para cada modo (`mp_padrao`, `caso70_geral`, `caso90_geral`, `caso95_geral`,
`caso97_geral`, `caso95_gabor`, `aleatorio`, etc.) e gera o gráfico de SNR médio
por iteração do Matching Pursuit.

Exemplo de uso:
  python avaliar_decomp_ml.py --saidas-root ../saidas --sinais 19 20 --out-img ./snr_comparativo.png
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "02_decomposicao_python"))

from readSBA import ReadSBA  # noqa: E402


def compute_mean_snr_curve(mode_dir: Path, wav_dir: Path, signal_ids, max_iter=32):
    """Calcula a média de SNR (dB) por iteração do MP agregando todos os blocos dos sinais informados."""
    reader = ReadSBA()
    snr_per_iter = [[] for _ in range(max_iter)]

    for sig_id in signal_ids:
        wav_path = wav_dir / f"edaCvxBate{sig_id}.wav"
        candidates = sorted(mode_dir.glob(f"edaCvxBate{sig_id}_b*.sba"))
        if not candidates:
            continue
        _, _, _, _, _, scell, _, _, _ = reader.readsba(wav_path, candidates[0], 128)
        for blk_snrs in scell.values():
            for it, val in enumerate(blk_snrs[:max_iter]):
                if np.isfinite(val):
                    snr_per_iter[it].append(float(val))

    means = [float(np.mean(vals)) if vals else np.nan for vals in snr_per_iter]
    return np.array(means)


def main():
    """Lê os `.sba` de cada experimento disponível em `--saidas-root` e plota a comparação de SNR."""
    parser = argparse.ArgumentParser(description="Compara curvas de SNR médio (Fig. 51 e 52).")
    parser.add_argument("--saidas-root", default=str(ROOT / "saidas"))
    parser.add_argument("--wav-dir", default=str(ROOT / "dados" / "sinais_eda_cvx"))
    parser.add_argument("--sinais", type=int, nargs="+", default=[19, 20])
    parser.add_argument("--max-iter", type=int, default=32)
    parser.add_argument("--out-img", default="snr_comparativo_mp_rna.png")
    args = parser.parse_args()

    saidas_root = Path(args.saidas_root)
    wav_dir = Path(args.wav_dir)

    labels = {
        "mp_padrao": "MP Padrão (Dicionário Completo)",
        "caso70_geral": "MP-RNA (λ = 0,44)",
        "caso90_geral": "MP-RNA (λ = 0,66)",
        "caso95_geral": "MP-RNA (λ = 0,81)",
        "caso97_geral": "MP-RNA (λ = 0,90)",
        "caso95_gabor": "MP-RNA (λ = 0,81 + Chaveamento Gabor)",
        "caso97_gabor": "MP-RNA (λ = 0,90 + Chaveamento Gabor)",
        "aleatorio": "Seleção Aleatória",
    }

    plt.figure(figsize=(10, 6))
    plotted = 0
    for mode_key, label in labels.items():
        mdir = saidas_root / mode_key
        if not mdir.exists():
            continue
        curve = compute_mean_snr_curve(mdir, wav_dir, args.sinais, args.max_iter)
        if np.all(np.isnan(curve)):
            continue
        plt.plot(np.arange(1, len(curve) + 1), curve, label=label, linewidth=2)
        plotted += 1
        valid = curve[~np.isnan(curve)]
        print(f"{label:42s} | iter 1: {valid[0]:6.2f} dB | iter {len(valid)}: {valid[-1]:6.2f} dB")

    if plotted == 0:
        print(f"Nenhum arquivo .sba encontrado em {saidas_root}. Execute rodar_experimentos.py primeiro.")
        return

    plt.title("SNR Médio da Decomposição Atômica (Sinais de Teste)")
    plt.xlabel("Iterações do Matching Pursuit")
    plt.ylabel("SNR (dB)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(args.out_img, dpi=150)
    print(f"Gráfico salvo em: {args.out_img}")


if __name__ == "__main__":
    main()
