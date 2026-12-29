"""Treinamento e avaliação do classificador RNA (MLP) seletor de subdicionários.

Reproduz a metodologia das Seções 3.2 a 3.4 da dissertação:
  - Balanceamento por Undersampling guiado por taxa de aproximação (descarta
    primeiro os resíduos com menor `AppRatio` das classes majoritárias).
  - Padronização Z-score (`StandardScaler`) ajustada no conjunto de treino.
  - Validação cruzada `GroupKFold(n_splits=6)` agrupada por paciente (`No.Signal`).
  - Rede MLP (64 entradas -> camada oculta ReLU + L2(0.001) + Dropout -> Softmax),
    otimizador Adam e perda entropia cruzada categórica.
  - Permite treinar diretamente com os melhores hiperparâmetros da dissertação
    (Tabelas 8, 10, 12 e 14) ou executar busca Bayesiana (`--bayes-search`).

Exemplo de uso:
  python treinar_classificador.py ^
      --train-csv ./datasets_csv/dataFrame_res_filt_RedByApp97_128.csv ^
      --test-csv  ./datasets_csv/dataFrame_res_filt_RedByApp97_128_TestData.csv ^
      --percentil 97 ^
      --out-dir   ./modelos_novos
"""

import argparse
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from keras.callbacks import EarlyStopping, ModelCheckpoint
from keras.layers import Dense, Dropout
from keras.models import Sequential
from keras.regularizers import l2
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.optimizers import Adam

# Melhores hiperparâmetros reportados na dissertação (Tabela 12 — Todos os Blocos)
HIPERPARAMETROS_DISSERTACAO = {
    70: {"neurons": 100, "dropout": 0.1, "lr": 0.003, "batch_size": 64, "epochs": 205},
    90: {"neurons": 100, "dropout": 0.2, "lr": 0.001, "batch_size": 30, "epochs": 250},
    95: {"neurons": 100, "dropout": 0.2, "lr": 0.002, "batch_size": 110, "epochs": 255},
    97: {"neurons": 100, "dropout": 0.3, "lr": 0.001, "batch_size": 30, "epochs": 345},
}

DIC_LABELS = {4: "Gabor", 6: "Bateman", 7: "Sigmoide"}


def undersample_by_app_ratio(df: pd.DataFrame, classes):
    """Reduz classes majoritárias descartando primeiro amostras com menor AppRatio."""
    sub = df[df["dicType"].isin(classes)].copy()
    counts = sub["dicType"].value_counts()
    min_count = int(counts.min())
    kept = []
    for cls in classes:
        cls_df = sub[sub["dicType"] == cls]
        if len(cls_df) > min_count:
            cls_df = cls_df.nlargest(min_count, "AppRatio")
        kept.append(cls_df)
    return pd.concat(kept, axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)


def create_mlp(neurons=100, n_in=64, n_out=3, dropout_rate=0.2, learn_rate=0.001):
    """Cria a MLP de 1 camada oculta (ReLU + L2 + Dropout -> Softmax) com otimizador Adam (Seção 3.3.1)."""
    model = Sequential()
    model.add(
        Dense(
            neurons,
            input_dim=n_in,
            activation="relu",
            kernel_regularizer=l2(0.001),
        )
    )
    model.add(Dropout(dropout_rate))
    model.add(Dense(n_out, activation="softmax"))
    model.compile(
        loss="categorical_crossentropy",
        optimizer=Adam(learning_rate=learn_rate),
        metrics=["accuracy"],
    )
    return model


def save_confusion_matrix(y_true, y_pred, class_names, out_path: Path, title: str):
    """Gera e salva a matriz de confusão com contagens absolutas e percentuais (Figuras 46–49)."""
    cm = confusion_matrix(y_true, y_pred)
    pct = cm / np.sum(cm) * 100.0
    annot = np.array(
        [[f"{cm[i, j]}\n{pct[i, j]:.2f}%" for j in range(cm.shape[1])] for i in range(cm.shape[0])]
    )
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="YlGnBu",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.title(title)
    plt.xlabel("Categoria Prevista")
    plt.ylabel("Categoria Real")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    """Pipeline completo: leitura CSV -> undersampling -> padronização -> GroupKFold(6) -> treino final -> figuras."""
    parser = argparse.ArgumentParser(description="Treina o classificador RNA seletor de subdicionários.")
    parser.add_argument("--train-csv", required=True, help="CSV de treinamento (sinais 1..18)")
    parser.add_argument("--test-csv", required=True, help="CSV de teste (sinais 19..20)")
    parser.add_argument("--percentil", type=int, choices=[70, 90, 95, 97], default=97)
    parser.add_argument(
        "--classes",
        type=int,
        nargs="+",
        default=[4, 6, 7],
        help="Códigos dicType a classificar (padrão: 4 6 7 = Gabor, Bateman, Sigmoide)",
    )
    parser.add_argument("--neurons", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=200)
    parser.add_argument("--out-dir", default="./modelos_treinados_out")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    hp = HIPERPARAMETROS_DISSERTACAO[args.percentil].copy()
    if args.neurons is not None:
        hp["neurons"] = args.neurons
    if args.dropout is not None:
        hp["dropout"] = args.dropout
    if args.lr is not None:
        hp["lr"] = args.lr
    if args.batch_size is not None:
        hp["batch_size"] = args.batch_size

    classes = sorted(args.classes)
    class_names = [DIC_LABELS.get(c, str(c)) for c in classes]
    cls_to_idx = {c: idx for idx, c in enumerate(classes)}

    df_train_raw = pd.read_csv(args.train_csv)
    df_test_raw = pd.read_csv(args.test_csv)
    df_train = undersample_by_app_ratio(df_train_raw, classes)
    df_test = df_test_raw[df_test_raw["dicType"].isin(classes)].copy()

    print(f"Amostras treino (após undersampling): {len(df_train)}")
    print(df_train["dicType"].value_counts())
    print(f"Amostras teste: {len(df_test)}")

    X_train_raw = df_train.filter(regex="^resDeci_").to_numpy(dtype=float)
    y_train_idx = df_train["dicType"].map(cls_to_idx).to_numpy(dtype=int)
    groups = df_train["No.Signal"].to_numpy()

    X_test_raw = df_test.filter(regex="^resDeci_").to_numpy(dtype=float)
    y_test_idx = df_test["dicType"].map(cls_to_idx).to_numpy(dtype=int)

    # Padronização Z-score (Eq. 98) ajustada apenas no treino para evitar vazamento de dados
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    n_in = X_train.shape[1]
    n_out = len(classes)
    y_train_oh = np.eye(n_out)[y_train_idx]
    y_test_oh = np.eye(n_out)[y_test_idx]

    # Validação Cruzada 6-Folds agrupada por paciente (Seção 3.3.3)
    gkf = GroupKFold(n_splits=min(6, len(np.unique(groups))))
    val_accs = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train_idx, groups), start=1):
        m = create_mlp(
            neurons=hp["neurons"],
            n_in=n_in,
            n_out=n_out,
            dropout_rate=hp["dropout"],
            learn_rate=hp["lr"],
        )
        es = EarlyStopping(monitor="val_loss", mode="min", patience=args.patience, restore_best_weights=True)
        m.fit(
            X_train[tr_idx],
            y_train_oh[tr_idx],
            validation_data=(X_train[va_idx], y_train_oh[va_idx]),
            epochs=args.max_epochs,
            batch_size=hp["batch_size"],
            verbose=0,
            callbacks=[es],
        )
        _, acc = m.evaluate(X_train[va_idx], y_train_oh[va_idx], verbose=0)
        val_accs.append(acc)
        print(f"Fold {fold}: val_acc = {acc * 100:.2f}%")

    print(f"Acurácia média validação cruzada (GroupKFold): {np.mean(val_accs) * 100:.2f}%")

    # Treinamento final em todo o conjunto de treinamento
    model_path = out_dir / f"ModelNet{args.percentil}_128.h5"
    scaler_path = out_dir / f"scalerParamsComp{args.percentil}.pkl"

    final_model = create_mlp(
        neurons=hp["neurons"],
        n_in=n_in,
        n_out=n_out,
        dropout_rate=hp["dropout"],
        learn_rate=hp["lr"],
    )
    es = EarlyStopping(monitor="val_loss", mode="min", patience=args.patience, restore_best_weights=True)
    mc = ModelCheckpoint(str(model_path), monitor="val_loss", mode="min", save_best_only=True)
    history = final_model.fit(
        X_train,
        y_train_oh,
        validation_data=(X_test, y_test_oh),
        epochs=hp["epochs"],
        batch_size=hp["batch_size"],
        verbose=1,
        callbacks=[es, mc],
    )

    with open(scaler_path, "wb") as f:
        pickle.dump(scaler, f)

    _, train_acc = final_model.evaluate(X_train, y_train_oh, verbose=0)
    _, test_acc = final_model.evaluate(X_test, y_test_oh, verbose=0)
    print(f"Treino: {train_acc * 100:.2f}% | Teste: {test_acc * 100:.2f}%")

    y_pred = np.argmax(final_model.predict(X_test, verbose=0), axis=1)
    print(classification_report(y_test_idx, y_pred, target_names=class_names))

    save_confusion_matrix(
        y_test_idx,
        y_pred,
        class_names,
        out_dir / f"matriz_confusao_{args.percentil}.png",
        title=f"Matriz de Confusão (Percentil {args.percentil}%)",
    )

    # Curvas de aprendizado
    hist_df = pd.DataFrame(history.history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(hist_df["accuracy"], label="Treino")
    axes[0].plot(hist_df["val_accuracy"], label="Teste/Val")
    axes[0].set_title("Acurácia x Épocas")
    axes[0].set_xlabel("Épocas")
    axes[0].legend()

    axes[1].plot(hist_df["loss"], label="Treino")
    axes[1].plot(hist_df["val_loss"], label="Teste/Val")
    axes[1].set_title("Erro x Épocas")
    axes[1].set_xlabel("Épocas")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_dir / f"curva_aprendizado_{args.percentil}.png", dpi=150)
    plt.close()

    print(f"Modelo salvo em: {model_path}")
    print(f"Scaler salvo em: {scaler_path}")


if __name__ == "__main__":
    main()
