"""
Benchmark Comparativo de Modelos para Detecção Binária de Vazamentos (Aracaju/SE)
Ponto 3 (branch feature/comparacao-modelos)

Compara lado a lado, sob o mesmo protocolo Leave-One-Event-Out (LOEO) com embargo
de 14 dias e sem vazamento de dados:
  1. Regressão Logística — Baseline Original (56 atributos, com nós individuais)
  2. Regressão Logística — Invariante Otimizada (37 atributos, C=0.01 - Ponto 1)
  3. SVC RBF Otimizado (kernel='rbf', C=1.0, gamma=0.01 - Ponto 2)
  4. SVC Linear Otimizado (kernel='linear', C=0.1 - Ponto 2)
  5. SVC Sigmoid Melhor (kernel='sigmoid', C=0.1, gamma=0.01 - Ponto 2)
  6. Random Forest (RandomForestClassifier)
  7. Extra Trees (ExtraTreesClassifier)
  8. HistGradientBoosting (HistGradientBoostingClassifier)
  9. Rede Neural Rasa (MLPClassifier)
"""
import os
import sys
import tempfile
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from evaluation import (
    DATA_PROCESSED_DIR,
    carregar_dados,
    selecionar_conjuntos_features,
    splits_por_evento,
    escore_para_probabilidade,
    resumir_fold,
)

SVM_STRIDE_TREINO = int(os.environ.get("SVM_STRIDE_TREINO", "24"))
K_PERSIST_BENCHMARK = 3


def definir_modelos():
    """
    Retorna lista de especificações de modelos para o benchmark padronizado.
    Cada entrada define:
      - nome: identificador único no relatório
      - familia: categoria do algoritmo
      - conjunto: chave em selecionar_conjuntos_features()
      - precisa_scaler: se requer StandardScaler ajustado no treino
      - usa_sample_weight: se utiliza sample_weight balanceado no .fit()
      - stride_treino: passo de subamostragem aplicado apenas no treino (1 = completo)
      - factory: função que instancia um novo estimador limpo por fold
    """
    return [
        {
            "nome": "LogisticRegression_Baseline56",
            "familia": "Linear (Baseline)",
            "conjunto": "baseline_com_nos",
            "precisa_scaler": True,
            "usa_sample_weight": False,
            "stride_treino": 1,
            "factory": lambda: LogisticRegression(
                C=1.0, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=42
            ),
        },
        {
            "nome": "LogisticRegression_Invariante",
            "familia": "Linear (Ponto 1)",
            "conjunto": "invariantes_expandidas",
            "precisa_scaler": True,
            "usa_sample_weight": False,
            "stride_treino": 1,
            "factory": lambda: LogisticRegression(
                C=0.01, class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=42
            ),
        },
        {
            "nome": "SVC_RBF_Otimizado",
            "familia": "SVM (Ponto 2)",
            "conjunto": "invariantes_expandidas",
            "precisa_scaler": True,
            "usa_sample_weight": False,
            "stride_treino": SVM_STRIDE_TREINO,
            "factory": lambda: SVC(
                kernel="rbf",
                C=1.0,
                gamma=0.01,
                class_weight="balanced",
                cache_size=1000,
                max_iter=5000,
                random_state=42,
            ),
        },
        {
            "nome": "SVC_Linear_Otimizado",
            "familia": "SVM (Ponto 2)",
            "conjunto": "invariantes_expandidas",
            "precisa_scaler": True,
            "usa_sample_weight": False,
            "stride_treino": SVM_STRIDE_TREINO,
            "factory": lambda: SVC(
                kernel="linear",
                C=0.1,
                class_weight="balanced",
                cache_size=1000,
                max_iter=5000,
                random_state=42,
            ),
        },
        {
            "nome": "SVC_Sigmoid_Melhor",
            "familia": "SVM (Ponto 2)",
            "conjunto": "invariantes_expandidas",
            "precisa_scaler": True,
            "usa_sample_weight": False,
            "stride_treino": SVM_STRIDE_TREINO,
            "factory": lambda: SVC(
                kernel="sigmoid",
                C=0.1,
                gamma=0.01,
                coef0=0.0,
                class_weight="balanced",
                cache_size=1000,
                max_iter=5000,
                random_state=42,
            ),
        },
        {
            "nome": "RandomForest",
            "familia": "Árvores (Bagging)",
            "conjunto": "invariantes_expandidas",
            "precisa_scaler": False,
            "usa_sample_weight": False,
            "stride_treino": 1,
            "factory": lambda: RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
        },
        {
            "nome": "ExtraTrees",
            "familia": "Árvores (Bagging)",
            "conjunto": "invariantes_expandidas",
            "precisa_scaler": False,
            "usa_sample_weight": False,
            "stride_treino": 1,
            "factory": lambda: ExtraTreesClassifier(
                n_estimators=200,
                max_depth=14,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=42,
            ),
        },
        {
            "nome": "HistGradientBoosting",
            "familia": "Gradient Boosting",
            "conjunto": "invariantes_expandidas",
            "precisa_scaler": False,
            "usa_sample_weight": True,
            "stride_treino": 1,
            "factory": lambda: HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=6,
                learning_rate=0.05,
                min_samples_leaf=50,
                l2_regularization=1.0,
                random_state=42,
            ),
        },
        {
            "nome": "MLP_NeuralNet",
            "familia": "Rede Neural",
            "conjunto": "invariantes_expandidas",
            "precisa_scaler": True,
            "usa_sample_weight": False,
            "stride_treino": 1,
            "factory": lambda: MLPClassifier(
                hidden_layer_sizes=(64, 32),
                alpha=1e-2,
                batch_size=256,
                max_iter=60,
                early_stopping=True,
                n_iter_no_change=8,
                random_state=42,
            ),
        },
    ]


def prever_probabilidades(clf, X_test):
    """Obtém probabilidades [0, 1] de forma uniforme para qualquer classificador."""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X_test)[:, 1]
    if hasattr(clf, "decision_function"):
        return escore_para_probabilidade(clf.decision_function(X_test))
    return clf.predict(X_test).astype(np.float64)


def avaliar_modelo(spec, X_df, y_bin, grupos, ev_df, conjuntos):
    cols = conjuntos[spec["conjunto"]]
    X_vals = X_df[cols].to_numpy(dtype=np.float32)
    timestamps = X_df.index

    folds_res = []
    t0 = time.perf_counter()

    for gid, idx_train, idx_test in splits_por_evento(grupos):
        stride = spec["stride_treino"]
        idx_tr = idx_train[::stride] if stride > 1 else idx_train

        y_train = y_bin[idx_tr]
        y_test = y_bin[idx_test]
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        X_tr = X_vals[idx_tr]
        X_te = X_vals[idx_test]

        if spec["precisa_scaler"]:
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X_tr)
            X_te = scaler.transform(X_te)

        clf = spec["factory"]()
        if spec["usa_sample_weight"]:
            sw = compute_sample_weight("balanced", y_train)
            clf.fit(X_tr, y_train, sample_weight=sw)
        else:
            clf.fit(X_tr, y_train)

        prob_test = prever_probabilidades(clf, X_te)
        fold_dict = resumir_fold(
            gid, idx_tr, idx_test, y_test, prob_test, timestamps[idx_test], ev_df,
            k_persist=K_PERSIST_BENCHMARK,
        )
        fold_dict["modelo"] = spec["nome"]
        fold_dict["familia"] = spec["familia"]
        folds_res.append(fold_dict)

    tempo_s = time.perf_counter() - t0
    df_folds = pd.DataFrame(folds_res)
    lat_med = df_folds["latencia_horas"].dropna().median()

    resumo = {
        "modelo": spec["nome"],
        "familia": spec["familia"],
        "conjunto_features": spec["conjunto"],
        "n_features": len(cols),
        "stride_treino": spec["stride_treino"],
        "roc_auc_medio": df_folds["roc_auc"].mean(),
        "roc_auc_std": df_folds["roc_auc"].std(),
        "pr_auc_medio": df_folds["pr_auc"].mean(),
        "precisao_tau05": df_folds["prec_tau05"].mean(),
        "recall_tau05": df_folds["rec_tau05"].mean(),
        "f1_tau05": df_folds["f1_tau05"].mean(),
        "fa_semana_tau05": df_folds["fa_semana_tau05"].mean(),
        "precisao_persist_k3": df_folds["prec_persist"].mean(),
        "recall_persist_k3": df_folds["rec_persist"].mean(),
        "f1_persist_k3": df_folds["f1_persist"].mean(),
        "fa_semana_persist_k3": df_folds["fa_semana_persist"].mean(),
        "latencia_mediana_h": lat_med,
        "tempo_s": tempo_s,
    }
    return resumo, df_folds


def gerar_grafico_comparativo(df_resumo, caminho_png):
    """Gera gráfico comparativo de ROC-AUC, F1 (k=3) e Falsos Alarmes/Semana."""
    os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_ia_cache"))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df_plot = df_resumo.sort_values("roc_auc_medio", ascending=True)
    nomes = df_plot["modelo"].tolist()
    y_pos = np.arange(len(nomes))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)

    axes[0].barh(y_pos, df_plot["roc_auc_medio"], color="#1f77b4", alpha=0.9)
    axes[0].set_title("ROC-AUC Médio (LOEO 14d)")
    axes[0].set_xlim(0.4, 1.0)
    axes[0].axvline(0.5, color="red", linestyle="--", linewidth=1, alpha=0.6)
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(y_pos, df_plot["f1_persist_k3"], color="#2ca02c", alpha=0.9)
    axes[1].set_title("F1-Score (τ=0.5, k=3 / 15 min)")
    axes[1].set_xlim(0.4, 1.0)
    axes[1].grid(axis="x", alpha=0.3)

    axes[2].barh(y_pos, df_plot["fa_semana_persist_k3"], color="#d62728", alpha=0.85)
    axes[2].set_title("Falsos Alarmes / Semana (k=3, menor = melhor)")
    axes[2].grid(axis="x", alpha=0.3)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(nomes, fontsize=9)

    for ax, col, fmt in zip(
        axes,
        ["roc_auc_medio", "f1_persist_k3", "fa_semana_persist_k3"],
        ["{:.3f}", "{:.3f}", "{:.0f}"],
    ):
        for idx, val in enumerate(df_plot[col]):
            ax.text(val, idx, f" {fmt.format(val)}", va="center", fontsize=8)

    fig.suptitle("Comparativo de Modelos — Detecção de Vazamentos (LOEO com Embargo 14d)", fontsize=12)
    plt.tight_layout()
    fig.savefig(caminho_png, dpi=150)
    plt.close(fig)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    X_df, _, y_bin, grupos, ev_df = carregar_dados()
    conjuntos = selecionar_conjuntos_features(X_df.columns)
    modelos = definir_modelos()

    print(f"\n2) Executando Benchmark Comparativo ({len(modelos)} modelos | LOEO 14d)...")
    resumos = []
    todos_folds = []

    for i, spec in enumerate(modelos, start=1):
        res, df_f = avaliar_modelo(spec, X_df, y_bin, grupos, ev_df, conjuntos)
        resumos.append(res)
        todos_folds.append(df_f)
        print(
            f"   [{i:02d}/{len(modelos):02d}] {spec['nome']:<30s} -> "
            f"ROC-AUC={res['roc_auc_medio']:.3f} | PR-AUC={res['pr_auc_medio']:.3f} | "
            f"Prec={res['precisao_tau05']:.3f} | Rec={res['recall_tau05']:.3f} | "
            f"F1(k=3)={res['f1_persist_k3']:.3f} | FA/sem(k=3)={res['fa_semana_persist_k3']:.1f} "
            f"({res['tempo_s']:.1f}s)",
            flush=True,
        )

    df_resumo = pd.DataFrame(resumos).sort_values(
        by=["roc_auc_medio", "pr_auc_medio", "f1_persist_k3"], ascending=False
    ).reset_index(drop=True)
    df_folds_all = pd.concat(todos_folds, ignore_index=True)

    print("\n" + "=" * 96)
    print("             BENCHMARK COMPARATIVO DE MODELOS (LOEO COM EMBARGO 14 DIAS)")
    print("=" * 96)
    cols_exibir = [
        "modelo",
        "familia",
        "n_features",
        "roc_auc_medio",
        "pr_auc_medio",
        "precisao_tau05",
        "recall_tau05",
        "f1_tau05",
        "f1_persist_k3",
        "fa_semana_persist_k3",
        "latencia_mediana_h",
        "tempo_s",
    ]
    print(df_resumo[cols_exibir].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    arq_resumo = os.path.join(DATA_PROCESSED_DIR, "comparativo_modelos.csv")
    arq_folds = os.path.join(DATA_PROCESSED_DIR, "comparativo_modelos_folds.csv")
    arq_png = os.path.join(DATA_PROCESSED_DIR, "comparativo_modelos.png")

    df_resumo.to_csv(arq_resumo, index=False)
    df_folds_all.to_csv(arq_folds, index=False)
    gerar_grafico_comparativo(df_resumo, arq_png)

    print(f"\nComparativo consolidado salvo em: {arq_resumo}")
    print(f"Resultados por fold salvos em:    {arq_folds}")
    print(f"Gráfico comparativo salvo em:     {arq_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
