"""Extração do conjunto de dados de treinamento e teste a partir dos arquivos `.sba`.

Reproduz a etapa da Seção 3.2 da dissertação (`genStructBookDF2csv.ipynb`):
  1. Lê os arquivos `.sba` dos sinais de treinamento (`eda1..eda18`) e teste (`eda19..eda20`).
  2. Aplica filtro de média móvel (k=5) e decimação por fator 2 nos resíduos (128 -> 64 amostras).
  3. Normaliza cada resíduo decimado pela norma L2.
  4. Calcula os limiares de taxa de aproximação via CDF (percentis 70%, 90%, 95%, 97%).
  5. Exporta os datasets filtrados (todos os blocos e apenas blocos com SCRs centralizados).

Exemplo de uso:
  python extrair_dataset_sba.py ^
      --sba-dir ../saidas/mp_padrao ^
      --wav-dir ../dados/sinais_eda_cvx ^
      --out-dir ./datasets_csv
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "02_decomposicao_python"))

from Decomp import meanfilt  # noqa: E402
from readSBA import ReadSBA  # noqa: E402

SB_COLUMNS = [
    "No.Atom", "Coef", "Decaying", "Freq", "Phase", "Tau", "Ti", "Tf",
    "Rising", "dicType", "PrevAtom", "AppRatio", "meanAppRat",
    "befSup", "aftSup", "normRatio", "SNR(dB)", "Net", "No.Signal",
]


def load_signals_from_sba(sba_dir: Path, wav_dir: Path, signal_ids, dic_size=128):
    """Lê arquivos `.sba` de uma lista de sinais e monta o DataFrame de resíduos decimados.

    Para cada bloco de 128 amostras:
      - Verifica se a SCR está centralizada (extremidades <= 50% do pico do bloco, Seção 3.2).
      - Normaliza cada resíduo, aplica filtro de média móvel (k=5) e decima por 2 (64 amostras).
    """
    rows_sb = []
    res_orig_list = []
    res_deci_filt_list = []
    is_centered_list = []

    reader = ReadSBA()

    for sig_id in signal_ids:
        wav_path = wav_dir / f"edaCvxBate{sig_id}.wav"
        # Aceita tanto sba direto em sba_dir quanto em subpasta eda{sig_id}/
        candidates = sorted(sba_dir.glob(f"edaCvxBate{sig_id}_b*.sba"))
        if not candidates:
            candidates = sorted((sba_dir / f"eda{sig_id}").glob(f"edaCvxBate{sig_id}_b*.sba"))
        if not candidates:
            print(f"[AVISO] Nenhum .sba encontrado para o sinal {sig_id} em {sba_dir}")
            continue

        sba_path = candidates[0]
        print(f"Lendo sinal {sig_id}: {sba_path.name}")
        _, rcell, _, _, _, _, _, _, sb = reader.readsba(wav_path, sba_path, dic_size)

        if len(sb) == 0:
            continue

        sig_col = np.full((sb.shape[0], 1), float(sig_id))
        rows_sb.append(np.hstack((sb, sig_col)))

        for blk_idx in sorted(rcell.keys()):
            blk_residues = rcell[blk_idx]
            if not blk_residues:
                continue
            # Critério de centralização de SCR (Seção 3.2): bordas da janela <= 50% do máximo do bloco
            first_res = np.asarray(blk_residues[0], dtype=float)
            max_val = np.max(first_res)
            centered = bool(
                (first_res[0] <= 0.5 * max_val) and (first_res[-1] <= 0.5 * max_val)
            )
            for r in blk_residues:
                # Normalização L2 -> filtro anti-aliasing (média móvel k=5) -> decimação M=2 -> normalização L2
                r_arr = np.asarray(r, dtype=float)
                r_norm = np.linalg.norm(r_arr)
                r_unit = r_arr / r_norm if r_norm > 0 else r_arr
                r_filt = meanfilt(r_unit, 5)
                r_deci = np.array([r_filt[2 * k] for k in range(math.ceil(dic_size / 2))])
                d_norm = np.linalg.norm(r_deci)
                r_deci_unit = r_deci / d_norm if d_norm > 0 else r_deci

                res_orig_list.append(r_unit)
                res_deci_filt_list.append(r_deci_unit)
                is_centered_list.append(centered)

    if not rows_sb:
        raise RuntimeError(f"Nenhum dado de structBook carregado de {sba_dir}")

    df = pd.DataFrame(np.vstack(rows_sb), columns=SB_COLUMNS)
    deci_mat = np.vstack(res_deci_filt_list)
    deci_cols = {f"resDeci_{i}": deci_mat[:, i] for i in range(deci_mat.shape[1])}
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(deci_cols)], axis=1)
    df["isCentered"] = is_centered_list
    df.dropna(inplace=True)
    return df


def main():
    """Executa a extração de treino (`eda1..18`) e teste (`eda19..20`) e salva os CSVs por percentil."""
    parser = argparse.ArgumentParser(description="Extrai datasets CSV a partir de arquivos .sba.")
    parser.add_argument("--sba-dir", required=True, help="Diretório contendo os arquivos .sba")
    parser.add_argument("--wav-dir", default=str(ROOT / "dados" / "sinais_eda_cvx"))
    parser.add_argument("--out-dir", default=str(Path(__file__).resolve().parent / "datasets_csv"))
    parser.add_argument("--dic-size", type=int, default=128)
    parser.add_argument("--train-signals", type=int, nargs="+", default=list(range(1, 19)))
    parser.add_argument("--test-signals", type=int, nargs="+", default=[19, 20])
    args = parser.parse_args()

    sba_dir = Path(args.sba_dir)
    wav_dir = Path(args.wav_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== Extraindo conjunto de TREINAMENTO ===")
    df_train = load_signals_from_sba(sba_dir, wav_dir, args.train_signals, args.dic_size)
    print(f"Total amostras treino (bruto): {len(df_train)}")

    print("=== Extraindo conjunto de TESTE ===")
    df_test = load_signals_from_sba(sba_dir, wav_dir, args.test_signals, args.dic_size)
    print(f"Total amostras teste (bruto): {len(df_test)}")

    # Limiares da CDF conforme Tabela 5 da dissertação
    percentis = {70: 0.44, 90: 0.66, 95: 0.81, 97: 0.90}
    for pct, limiar in percentis.items():
        tr_all = df_train[df_train["AppRatio"] >= limiar]
        te_all = df_test[df_test["AppRatio"] >= limiar]
        tr_all.to_csv(out_dir / f"dataFrame_res_filt_RedByApp{pct}_{args.dic_size}.csv", index=False)
        te_all.to_csv(out_dir / f"dataFrame_res_filt_RedByApp{pct}_{args.dic_size}_TestData.csv", index=False)

        tr_ctr = tr_all[tr_all["isCentered"]]
        te_ctr = te_all[te_all["isCentered"]]
        tr_ctr.to_csv(out_dir / f"dataFrame_res_filt_Centered_RedByApp{pct}_{args.dic_size}.csv", index=False)
        te_ctr.to_csv(out_dir / f"dataFrame_res_filt_Centered_RedByApp{pct}_{args.dic_size}_TestData.csv", index=False)

        print(
            f"Percentil {pct}% (lambda >= {limiar:.2f}): "
            f"Todos=[treino={len(tr_all)}, teste={len(te_all)}] | "
            f"Centralizado=[treino={len(tr_ctr)}, teste={len(te_ctr)}]"
        )

    print(f"CSVs salvos com sucesso em: {out_dir}")


if __name__ == "__main__":
    main()
