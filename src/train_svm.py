"""
Experimentos de Ajuste de Hiperparâmetros e Kernels com SVM (SVC)
Problema: Detecção Binária de Vazamentos em Redes de Abastecimento (Aracaju/SE)

Objetivo (Ponto 2 - Orientação do Professor):
  * Testar sistematicamente o classificador SVC (Support Vector Classification)
  * Comparar kernels: 'rbf', 'sigmoid' e 'linear' (referência)
  * Variar hiperparâmetros: C, gamma e coef0 (para sigmoid) com class_weight='balanced'
  * Utilizar validação Leave-One-Event-Out (LOEO) com embargo de 14 dias
  * Utilizar atributos físicos invariantes à localização (anti-memorização de tubulações)
    e validar comparativamente contra o conjunto com nós individuais
"""
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from evaluation import (
    DATA_PROCESSED_DIR,
    LIMIARES_PERSISTENCIA,
    K_PASSOS_GRID,
    carregar_dados,
    selecionar_conjuntos_features,
    splits_por_evento,
    identificar_evento_fold,
    avaliar_grade_persistencia_fold,
    consolidar_comparativo_persistencia,
    escore_para_probabilidade,
    resumir_fold,
)

# Subamostragem temporal regular aplicada APENAS no treino do SVC (O(n^2)-O(n^3)).
# Stride 24 = 1 amostra a cada 2h (~3.2k-3.6k amostras/fold), mantendo 100% do teste em 5 min.
STRIDE_TREINO = int(os.environ.get("SVM_STRIDE_TREINO", "24"))
SVC_MAX_ITER = int(os.environ.get("SVM_MAX_ITER", "5000"))
SVC_CACHE_MB = 1000


def construir_grade_svc():
    """Define a grade controlada de kernels e hiperparâmetros para o SVC."""
    grade = []

    # 1. Kernel RBF
    for c_val in [0.1, 1.0, 10.0]:
        for gamma_val in ["scale", 0.01, 0.1]:
            grade.append({
                "kernel": "rbf",
                "C": c_val,
                "gamma": gamma_val,
                "coef0": 0.0,
            })

    # 2. Kernel Sigmoid
    for c_val in [0.1, 1.0, 10.0]:
        for gamma_val in ["scale", 0.01, 0.1]:
            grade.append({
                "kernel": "sigmoid",
                "C": c_val,
                "gamma": gamma_val,
                "coef0": 0.0,
            })
    # Variações adicionais de coef0 para o kernel sigmoid
    for coef0_val in [-1.0, 1.0]:
        grade.append({
            "kernel": "sigmoid",
            "C": 1.0,
            "gamma": "scale",
            "coef0": coef0_val,
        })

    # 3. Kernel Linear (referência direta frente à Regressão Logística)
    for c_val in [0.1, 1.0, 10.0]:
        grade.append({
            "kernel": "linear",
            "C": c_val,
            "gamma": "scale",
            "coef0": 0.0,
        })

    return grade


def avaliar_config_svc(
    X_df,
    y_bin,
    grupos,
    ev_df,
    config,
    stride_treino=STRIDE_TREINO,
    calcular_persistencia=False,
):
    """Avalia uma configuração específica de SVC na validação LOEO com embargo de 14 dias."""
    X_vals = X_df.to_numpy(dtype=np.float32)
    timestamps = X_df.index

    folds_res = []
    persist_folds_res = []
    t0 = time.perf_counter()

    for gid, idx_train, idx_test in splits_por_evento(grupos):
        idx_train_sub = idx_train[::stride_treino]
        y_train = y_bin[idx_train_sub]
        y_test = y_bin[idx_test]

        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_vals[idx_train_sub])
        X_test_s = scaler.transform(X_vals[idx_test])

        clf = SVC(
            kernel=config["kernel"],
            C=config["C"],
            gamma=config["gamma"],
            coef0=config["coef0"],
            class_weight="balanced",
            cache_size=SVC_CACHE_MB,
            max_iter=SVC_MAX_ITER,
            random_state=42,
        )
        clf.fit(X_train_s, y_train)

        scores_test = clf.decision_function(X_test_s)
        prob_test = escore_para_probabilidade(scores_test)
        ts_fold = timestamps[idx_test]

        folds_res.append(
            resumir_fold(gid, idx_train_sub, idx_test, y_test, prob_test, ts_fold, ev_df, k_persist=3)
        )

        if calcular_persistencia:
            t_inicio, _ = identificar_evento_fold(ts_fold, y_test, ev_df)
            persist_folds_res.extend(
                avaliar_grade_persistencia_fold(
                    y_true=y_test,
                    y_prob=prob_test,
                    timestamps_fold=ts_fold,
                    t_inicio_evento=t_inicio,
                    gid=gid,
                    limiares=LIMIARES_PERSISTENCIA,
                    k_grid=K_PASSOS_GRID,
                )
            )

    tempo_s = time.perf_counter() - t0
    df_folds = pd.DataFrame(folds_res)
    df_persist = (
        consolidar_comparativo_persistencia(pd.DataFrame(persist_folds_res))
        if calcular_persistencia and persist_folds_res
        else None
    )
    return df_folds, df_persist, tempo_s


def executar_experimentos_svc(X_df, y_bin, grupos, ev_df):
    conjuntos = selecionar_conjuntos_features(X_df.columns)
    cols_inv = conjuntos["invariantes_expandidas"]
    cols_base = conjuntos["baseline_com_nos"]

    grade = construir_grade_svc()
    print(
        f"\n2) Executando varredura SVC ({len(grade)} configurações | "
        f"{len(cols_inv)} atributos invariantes | stride treino={STRIDE_TREINO})..."
    )

    registros = []
    detalhes = {}

    for i, cfg in enumerate(grade, start=1):
        X_sub = X_df[cols_inv]
        df_folds, _, tempo_s = avaliar_config_svc(
            X_sub, y_bin, grupos, ev_df, cfg, calcular_persistencia=False
        )
        chave = (
            f"invariantes_expandidas|{cfg['kernel']}|C={cfg['C']}|"
            f"gamma={cfg['gamma']}|coef0={cfg['coef0']}"
        )
        detalhes[chave] = (cfg, cols_inv, df_folds)
        lat_med = df_folds["latencia_horas"].dropna().median()
        reg = {
            "conjunto_features": "invariantes_expandidas",
            "n_features": len(cols_inv),
            "kernel": cfg["kernel"],
            "C": cfg["C"],
            "gamma": str(cfg["gamma"]),
            "coef0": cfg["coef0"],
            "roc_auc_medio": df_folds["roc_auc"].mean(),
            "roc_auc_std": df_folds["roc_auc"].std(),
            "pr_auc_medio": df_folds["pr_auc"].mean(),
            "precisao_tau05": df_folds["prec_tau05"].mean(),
            "recall_tau05": df_folds["rec_tau05"].mean(),
            "f1_tau05": df_folds["f1_tau05"].mean(),
            "fa_semana_tau05": df_folds["fa_semana_tau05"].mean(),
            "f1_persist_k3": df_folds["f1_persist"].mean(),
            "fa_semana_persist_k3": df_folds["fa_semana_persist"].mean(),
            "latencia_mediana_h": lat_med,
            "tempo_s": tempo_s,
            "_chave": chave,
        }
        registros.append(reg)
        print(
            f"   [{i:02d}/{len(grade):02d}] kernel={cfg['kernel']:<7s} C={cfg['C']:<4} "
            f"gamma={str(cfg['gamma']):<5s} coef0={cfg['coef0']:<4} -> "
            f"ROC-AUC={reg['roc_auc_medio']:.3f} | PR-AUC={reg['pr_auc_medio']:.3f} | "
            f"F1={reg['f1_tau05']:.3f} | FA/sem={reg['fa_semana_tau05']:.1f} ({tempo_s:.1f}s)"
        )

    df_inv = pd.DataFrame(registros).sort_values(
        by=["roc_auc_medio", "pr_auc_medio", "f1_tau05"], ascending=False
    ).reset_index(drop=True)

    # Checagem anti-memorização: testa o melhor RBF e o melhor Sigmoid no conjunto COM nós individuais
    print("\n3) Checagem anti-memorização no SVC (melhores RBF/Sigmoid com nós individuais)...")
    for kernel_alvo in ("rbf", "sigmoid"):
        sub_k = df_inv[df_inv["kernel"] == kernel_alvo]
        if sub_k.empty:
            continue
        melhor_k_chave = sub_k.iloc[0]["_chave"]
        cfg_k = detalhes[melhor_k_chave][0]
        df_folds_b, _, tempo_b = avaliar_config_svc(
            X_df[cols_base], y_bin, grupos, ev_df, cfg_k, calcular_persistencia=False
        )
        lat_med_b = df_folds_b["latencia_horas"].dropna().median()
        reg_b = {
            "conjunto_features": "baseline_com_nos",
            "n_features": len(cols_base),
            "kernel": cfg_k["kernel"],
            "C": cfg_k["C"],
            "gamma": str(cfg_k["gamma"]),
            "coef0": cfg_k["coef0"],
            "roc_auc_medio": df_folds_b["roc_auc"].mean(),
            "roc_auc_std": df_folds_b["roc_auc"].std(),
            "pr_auc_medio": df_folds_b["pr_auc"].mean(),
            "precisao_tau05": df_folds_b["prec_tau05"].mean(),
            "recall_tau05": df_folds_b["rec_tau05"].mean(),
            "f1_tau05": df_folds_b["f1_tau05"].mean(),
            "fa_semana_tau05": df_folds_b["fa_semana_tau05"].mean(),
            "f1_persist_k3": df_folds_b["f1_persist"].mean(),
            "fa_semana_persist_k3": df_folds_b["fa_semana_persist"].mean(),
            "latencia_mediana_h": lat_med_b,
            "tempo_s": tempo_b,
            "_chave": f"baseline_com_nos|{kernel_alvo}",
        }
        registros.append(reg_b)
        print(
            f"   [baseline_com_nos] kernel={kernel_alvo:<7s} C={cfg_k['C']} gamma={cfg_k['gamma']} -> "
            f"ROC-AUC={reg_b['roc_auc_medio']:.3f} | F1={reg_b['f1_tau05']:.3f} | "
            f"FA/sem={reg_b['fa_semana_tau05']:.1f} ({tempo_b:.1f}s)"
        )

    # Reavalia o melhor SVC invariante com a grade completa de persistência
    melhor_chave = df_inv.iloc[0]["_chave"]
    melhor_cfg, melhor_cols, _ = detalhes[melhor_chave]
    df_melhor_folds, df_melhor_persist, _ = avaliar_config_svc(
        X_df[melhor_cols], y_bin, grupos, ev_df, melhor_cfg, calcular_persistencia=True
    )

    df_todos = (
        pd.DataFrame(registros)
        .drop(columns=["_chave"])
        .sort_values(by=["roc_auc_medio", "pr_auc_medio", "f1_tau05"], ascending=False)
        .reset_index(drop=True)
    )
    return df_todos, melhor_cfg, df_melhor_folds, df_melhor_persist


def exibir_e_salvar_resultados(df_todos, melhor_cfg, df_melhor_folds, df_melhor_persist):
    print("\n" + "=" * 84)
    print("        RELATÓRIO DE EXPERIMENTOS - SVM (SVC: KERNELS E HIPERPARÂMETROS)")
    print("=" * 84)

    cols_resumo = [
        "conjunto_features",
        "kernel",
        "C",
        "gamma",
        "coef0",
        "roc_auc_medio",
        "pr_auc_medio",
        "precisao_tau05",
        "recall_tau05",
        "f1_tau05",
        "fa_semana_tau05",
        "tempo_s",
    ]
    print("\n--- 1. TOP 10 CONFIGURAÇÕES DE SVC ---")
    print(df_todos[cols_resumo].head(10).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n--- 2. MELHOR CONFIGURAÇÃO POR KERNEL (ATRIBUTOS INVARIANTES) ---")
    inv_only = df_todos[df_todos["conjunto_features"] == "invariantes_expandidas"]
    melhor_por_kernel = inv_only.groupby("kernel", as_index=False).first()
    print(melhor_por_kernel[cols_resumo].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print(
        f"\n--- 3. DESEMPENHO POR FOLD DO MELHOR SVC "
        f"(kernel={melhor_cfg['kernel']}, C={melhor_cfg['C']}, "
        f"gamma={melhor_cfg['gamma']}, coef0={melhor_cfg['coef0']}) ---"
    )
    cols_fold = [
        "grupo_evento",
        "n_treino",
        "n_teste",
        "roc_auc",
        "pr_auc",
        "prec_tau05",
        "rec_tau05",
        "f1_tau05",
        "fa_semana_tau05",
        "fa_semana_persist",
        "latencia_horas",
    ]
    print(df_melhor_folds[cols_fold].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    arq_exp = os.path.join(DATA_PROCESSED_DIR, "relatorio_svm_experimentos.csv")
    arq_folds = os.path.join(DATA_PROCESSED_DIR, "relatorio_svm_melhor_folds.csv")
    df_todos.to_csv(arq_exp, index=False)
    df_melhor_folds.to_csv(arq_folds, index=False)
    print(f"\nExperimentos SVC salvos em: {arq_exp}")
    print(f"Folds do melhor SVC salvos em: {arq_folds}")

    if df_melhor_persist is not None and not df_melhor_persist.empty:
        arq_persist = os.path.join(DATA_PROCESSED_DIR, "comparativo_persistencia_svm.csv")
        df_melhor_persist.to_csv(arq_persist, index=False)
        print(f"Persistência do melhor SVC salva em: {arq_persist}")


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    X_df, _, y_bin, grupos, ev_df = carregar_dados()
    df_todos, melhor_cfg, df_melhor_folds, df_melhor_persist = executar_experimentos_svc(
        X_df, y_bin, grupos, ev_df
    )
    exibir_e_salvar_resultados(df_todos, melhor_cfg, df_melhor_folds, df_melhor_persist)
    return 0


if __name__ == "__main__":
    sys.exit(main())
