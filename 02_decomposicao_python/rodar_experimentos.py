"""Executor automatizado dos experimentos da dissertação (substitui os .bat antigos).

Exemplos:
  # Decomposição MP padrão (Cap. 2/3) nos sinais de teste 19 e 20
  python rodar_experimentos.py --modo mp_padrao --sinais 19 20

  # Decomposição MP + RNA (Cap. 3.5 — todos os casos da Fig. 51 e 52)
  python rodar_experimentos.py --modo caso97_geral --sinais 19 20
  python rodar_experimentos.py --modo caso95_gabor --sinais 19 20
  python rodar_experimentos.py --modo aleatorio --sinais 19 20

  # Teste rápido (apenas 2 blocos e 5 iterações)
  python rodar_experimentos.py --modo caso97_geral --sinais 19 --final-block 2 --max-iter 5
"""

import argparse
from pathlib import Path

from Decomp import decompEDA

ROOT = Path(__file__).resolve().parent.parent
SINAIS_DIR = ROOT / "dados" / "sinais_eda_cvx"
CFG_DIR = ROOT / "dados" / "configuracoes"
MODELS_DIR = ROOT / "modelos_treinados" / "ternarios_todos_blocos"

# Presets correspondentes aos experimentos dos Capítulos 2 e 3.5 da dissertação:
# - *_geral : RNA seleciona o subdicionário em todas as iterações (Figura 51)
# - *_gabor : usa RNA até AppRatio <= limiar e chaveia para Gabor (Figura 52)
# - aleatorio : baseline com escolha aleatória entre Gabor(4), Bateman(6) e Sigmoide(7)
MODOS = {
    "mp_padrao": {
        "flag_ml": 0,
        "panel_decomp": CFG_DIR / "panelDecomp_MP.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": None,
        "scaler": None,
        "gabor_threshold": None,
        "random_dic": False,
    },
    "mp_base_512": {
        "flag_ml": 0,
        "panel_decomp": CFG_DIR / "panelDecomp_MP.dat",
        "panel_block": CFG_DIR / "panelBlockRange_512.dat",
        "panel_dic": CFG_DIR / "panelDictionary_base.dat",
        "model": None,
        "scaler": None,
        "gabor_threshold": None,
        "random_dic": False,
    },
    "caso70_geral": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": MODELS_DIR / "ModelNet70_128.h5",
        "scaler": MODELS_DIR / "scalerParamsComp70.pkl",
        "gabor_threshold": None,
        "random_dic": False,
    },
    "caso70_gabor": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": MODELS_DIR / "ModelNet70_128.h5",
        "scaler": MODELS_DIR / "scalerParamsComp70.pkl",
        "gabor_threshold": 0.44,
        "random_dic": False,
    },
    "caso90_geral": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": MODELS_DIR / "ModelNet90_128.h5",
        "scaler": MODELS_DIR / "scalerParamsComp90.pkl",
        "gabor_threshold": None,
        "random_dic": False,
    },
    "caso90_gabor": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": MODELS_DIR / "ModelNet90_128.h5",
        "scaler": MODELS_DIR / "scalerParamsComp90.pkl",
        "gabor_threshold": 0.66,
        "random_dic": False,
    },
    "caso95_geral": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": MODELS_DIR / "ModelNet95_128.h5",
        "scaler": MODELS_DIR / "scalerParamsComp95.pkl",
        "gabor_threshold": None,
        "random_dic": False,
    },
    "caso95_gabor": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": MODELS_DIR / "ModelNet95_128.h5",
        "scaler": MODELS_DIR / "scalerParamsComp95.pkl",
        "gabor_threshold": 0.81,
        "random_dic": False,
    },
    "caso97_geral": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": MODELS_DIR / "ModelNet97_128.h5",
        "scaler": MODELS_DIR / "scalerParamsComp97.pkl",
        "gabor_threshold": None,
        "random_dic": False,
    },
    "caso97_gabor": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": MODELS_DIR / "ModelNet97_128.h5",
        "scaler": MODELS_DIR / "scalerParamsComp97.pkl",
        "gabor_threshold": 0.90,
        "random_dic": False,
    },
    "aleatorio": {
        "flag_ml": 1,
        "panel_decomp": CFG_DIR / "panelDecomp_ML.dat",
        "panel_block": CFG_DIR / "panelBlockRange_128.dat",
        "panel_dic": CFG_DIR / "panelDictionary_ajustado.dat",
        "model": None,
        "scaler": None,
        "gabor_threshold": None,
        "random_dic": True,
    },
}


def main():
    """Interpreta os argumentos CLI e executa `decompEDA` para cada sinal solicitado."""
    parser = argparse.ArgumentParser(
        description="Executa experimentos da dissertação em lote."
    )
    parser.add_argument(
        "--modo",
        required=True,
        choices=sorted(MODOS.keys()),
        help="Preset do experimento a executar",
    )
    parser.add_argument(
        "--sinais",
        type=int,
        nargs="+",
        default=[19, 20],
        help="Índices dos sinais EDA (1 a 20). Padrão: 19 20 (conjunto de teste)",
    )
    parser.add_argument(
        "--output-root",
        default=str(ROOT / "saidas"),
        help="Diretório raiz para salvar os arquivos .sba",
    )
    parser.add_argument("--max-iter", type=int, default=None)
    parser.add_argument("--init-block", type=int, default=None)
    parser.add_argument("--final-block", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    cfg = MODOS[args.modo]
    out_dir = Path(args.output_root) / args.modo

    for sig in args.sinais:
        wav_path = SINAIS_DIR / f"edaCvxBate{sig}.wav"
        if not wav_path.exists():
            print(f"[ERRO] Sinal não encontrado: {wav_path}")
            continue
        print(f"=== Executando modo '{args.modo}' no sinal {wav_path.name} ===")
        sba = decompEDA(
            inputFile=str(wav_path),
            panel_decomp=str(cfg["panel_decomp"]),
            panel_block=str(cfg["panel_block"]),
            panel_dic=str(cfg["panel_dic"]),
            output_dir=str(out_dir),
            flag_ml_override=cfg["flag_ml"],
            model_path=str(cfg["model"]) if cfg["model"] else None,
            scaler_path=str(cfg["scaler"]) if cfg["scaler"] else None,
            gabor_threshold=cfg["gabor_threshold"],
            random_dic=cfg["random_dic"],
            seed=args.seed,
            max_iter_override=args.max_iter,
            init_block_override=args.init_block,
            final_block_override=args.final_block,
            quiet=args.quiet,
        )
        print(f"Concluído: {sba}")


if __name__ == "__main__":
    main()
