"""
Treinamento, Validação Temporal e Inferência Estatística da Regressão Logística
Problema: Detecção Binária de Vazamentos em Redes de Abastecimento (Aracaju/SE)
Alvo: 0 (Operação Normal / Okay), 1 (Vazamento / Anomalia Ativa)

Metodologia:
  * Validação Leave-One-Event-Out (LOEO) com Embargo temporal de 14 dias
  * StandardScaler ajustado estritamente no fold de treino (sem vazamento de dados)
  * Estudo de ablação anti-memorização espacial (com vs. sem nós/tubulações individuais)
  * Modelagem Preditiva via Scikit-learn (LogisticRegression com class_weight='balanced')
  * Inferência Estatística e Explicabilidade via Statsmodels (Logit: coeficientes, p-valores e Odds Ratios)
  * Avaliação por múltiplos limiares de decisão e filtro de persistência temporal
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
import statsmodels.api as sm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from evaluation import (
    DATA_PROCESSED_DIR,
    LIMIARES,
    LIMIARES_PERSISTENCIA,
    K_PASSOS_GRID,
    carregar_dados,
    selecionar_conjuntos_features,
    splits_por_evento,
    avaliar_thresholds,
    identificar_evento_fold,
    calcular_latencia_evento,
    avaliar_grade_persistencia_fold,
    consolidar_comparativo_persistencia,
)

GRADE_C_LOGISTICA = [0.01, 0.1, 1.0, 10.0]


def executar_validacao_cruzada(
    X_df,
    y_bin,
    grupos,
    ev_df,
    c_reg=1.0,
    silencioso=False,
):
    if not silencioso:
        print(
            f"\n2) Executando Validação Cruzada por Evento (LOEO com Embargo 14d | "
            f"{X_df.shape[1]} atributos | C={c_reg})..."
        )
    feature_names = list(X_df.columns)
    X_vals = X_df.to_numpy(dtype=np.float32)
    timestamps = X_df.index

    folds_res = []
    persist_folds_res = []
    threshold_agregado = {tau: [] for tau in LIMIARES}
    coeficientes_folds = []

    for gid, idx_train, idx_test in splits_por_evento(grupos):
        y_train, y_test = y_bin[idx_train], y_bin[idx_test]
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_vals[idx_train])
        X_test_s = scaler.transform(X_vals[idx_test])

        clf = LogisticRegression(
            C=c_reg,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        )
        clf.fit(X_train_s, y_train)
        coeficientes_folds.append(clf.coef_[0])

        prob_test = clf.predict_proba(X_test_s)[:, 1]

        roc_auc = roc_auc_score(y_test, prob_test)
        pr_auc = average_precision_score(y_test, prob_test)
        t_metrics = avaliar_thresholds(y_test, prob_test, LIMIARES)

        for tau in LIMIARES:
            threshold_agregado[tau].append(t_metrics[tau])

        ts_fold = timestamps[idx_test]
        t_inicio, duracao_evento_h = identificar_evento_fold(ts_fold, y_test, ev_df)
        latencia_h = (
            calcular_latencia_evento(ts_fold, prob_test, t_inicio, tau=0.5, k_persist=3)
            if t_inicio is not None
            else np.nan
        )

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

        folds_res.append({
            "grupo_evento": gid,
            "n_treino": len(idx_train),
            "n_teste": len(idx_test),
            "n_pos_teste": int(y_test.sum()),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "f1_tau05": t_metrics[0.5]["f1"],
            "prec_tau05": t_metrics[0.5]["precisao"],
            "rec_tau05": t_metrics[0.5]["recall"],
            "fa_semana_tau05": t_metrics[0.5]["fa_por_semana"],
            "latencia_horas": latencia_h,
            "duracao_evento_h": duracao_evento_h,
        })

    df_folds = pd.DataFrame(folds_res)
    df_persist_folds = pd.DataFrame(persist_folds_res)
    df_comparativo_persist = consolidar_comparativo_persistencia(df_persist_folds)

    coef_medio = np.mean(coeficientes_folds, axis=0)
    df_coef_cv = pd.DataFrame({
        "feature": feature_names,
        "coef_medio": coef_medio,
        "coef_abs": np.abs(coef_medio),
    }).sort_values(by="coef_abs", ascending=False)

    return df_folds, threshold_agregado, df_coef_cv, df_comparativo_persist


def executar_ablacao_anti_memorizacao(X_df, y_bin, grupos, ev_df):
    """
    Compara cenários controlados para medir o impacto de remover sensores individuais
    (evitando memorização de tubulações/nós) e ajustar a regularização C.
    """
    print("\n2) Executando Estudo de Ablação Anti-Memorização Espacial (LOEO 14d)...")
    conjuntos = selecionar_conjuntos_features(X_df.columns)

    experimentos = [
        ("baseline_com_nos", conjuntos["baseline_com_nos"], 1.0),
        ("invariantes_originais", conjuntos["invariantes_originais"], 1.0),
    ]
    for c_val in GRADE_C_LOGISTICA:
        experimentos.append(
            (f"invariantes_expandidas_C{c_val}", conjuntos["invariantes_expandidas"], c_val)
        )

    resumo = []
    resultados_detalhados = {}

    for nome, cols, c_val in experimentos:
        if not cols:
            continue
        X_sub = X_df[cols]
        df_folds, threshold_agregado, df_coef_cv, df_persist = executar_validacao_cruzada(
            X_sub, y_bin, grupos, ev_df, c_reg=c_val, silencioso=True
        )
        resultados_detalhados[nome] = {
            "cols": cols,
            "c_reg": c_val,
            "df_folds": df_folds,
            "threshold_agregado": threshold_agregado,
            "df_coef_cv": df_coef_cv,
            "df_persist": df_persist,
        }
        lat_med = df_folds["latencia_horas"].dropna().median()
        resumo.append({
            "cenario": nome,
            "usa_nos_individuais": nome == "baseline_com_nos",
            "n_features": len(cols),
            "C": c_val,
            "roc_auc_medio": df_folds["roc_auc"].mean(),
            "roc_auc_std": df_folds["roc_auc"].std(),
            "pr_auc_medio": df_folds["pr_auc"].mean(),
            "precisao_tau05": df_folds["prec_tau05"].mean(),
            "recall_tau05": df_folds["rec_tau05"].mean(),
            "f1_tau05": df_folds["f1_tau05"].mean(),
            "fa_semana_tau05": df_folds["fa_semana_tau05"].mean(),
            "latencia_mediana_h": lat_med,
        })

    df_ablacao = pd.DataFrame(resumo).sort_values(
        by=["roc_auc_medio", "pr_auc_medio", "f1_tau05"], ascending=False
    ).reset_index(drop=True)

    candidatos_inv = df_ablacao[~df_ablacao["usa_nos_individuais"]]
    melhor_nome = (
        candidatos_inv.iloc[0]["cenario"]
        if not candidatos_inv.empty
        else df_ablacao.iloc[0]["cenario"]
    )
    return df_ablacao, melhor_nome, resultados_detalhados[melhor_nome]


def executar_inferencia_statsmodels(X_df, y_bin):
    """
    Ajusta modelo Logit interpretável com variáveis físicas agregadas invariantes à localização
    para obter p-valores e intervalos de confiança sem multicolinearidade dos 33 nós.
    """
    print("\n3) Executando Inferência Estatística via Statsmodels...")

    features_fisicas = [
        "res_p_media",
        "res_p_disp",
        "res_p_assimetria_inf",
        "res_p_frac_neg_05",
        "dp1h_media_z",
        "dp1h_disp",
        "concordancia_pq",
        "concordancia_res_pq",
        "dq1h_media",
        "res_q_total",
        "qmin24h_delta7d_total",
        "indice_vazamento_pq",
        "bomba_on",
        "manobra_flag",
        "min_desde_manobra",
        "hora_sin",
        "hora_cos",
    ]
    features_presentes = [f for f in features_fisicas if f in X_df.columns]

    X_sub = X_df[features_presentes].copy()
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_sub), index=X_sub.index, columns=X_sub.columns)
    X_sm = sm.add_constant(X_scaled)

    try:
        model = sm.Logit(y_bin, X_sm)
        res = model.fit(disp=False, method="lbfgs", maxiter=500)
    except Exception as e:
        print(f"   [AVISO] Ajuste LBFGS direto falhou ({e}). Tentando com regularização L1 suave...")
        model = sm.Logit(y_bin, X_sm)
        res = model.fit_regularized(method="l1", alpha=1e-3, disp=False)

    params = res.params
    if hasattr(res, "bse"):
        bse = res.bse
        pvalues = res.pvalues
        ci = res.conf_int()
    else:
        bse = pd.Series(np.nan, index=params.index)
        pvalues = pd.Series(np.nan, index=params.index)
        ci = pd.DataFrame(np.nan, index=params.index, columns=[0, 1])

    odds_ratios = np.exp(params)
    or_lower = np.exp(ci[0]) if not ci.isna().all().all() else pd.Series(np.nan, index=params.index)
    or_upper = np.exp(ci[1]) if not ci.isna().all().all() else pd.Series(np.nan, index=params.index)

    df_stats = pd.DataFrame({
        "coeficiente": params,
        "std_err": bse,
        "z_stat": params / bse if not bse.isna().all() else np.nan,
        "p_valor": pvalues,
        "odds_ratio": odds_ratios,
        "ci_95_inf": or_lower,
        "ci_95_sup": or_upper,
    })

    metricas_modelo = {
        "pseudo_r2_mcfadden": getattr(res, "prsquared", np.nan),
        "log_likelihood": getattr(res, "llf", np.nan),
        "aic": getattr(res, "aic", np.nan),
        "n_obs": len(y_bin),
    }

    return df_stats, metricas_modelo


def exibir_relatorio(
    df_folds,
    threshold_agregado,
    df_coef_cv,
    df_stats,
    metricas_sm,
    df_comparativo_persist=None,
    df_ablacao=None,
    melhor_cenario=None,
):
    print("\n" + "=" * 80)
    print("           RELATÓRIO DE MODELAGEM - REGRESSÃO LOGÍSTICA BINÁRIA")
    print("=" * 80)

    if df_ablacao is not None and not df_ablacao.empty:
        print("\n--- 0. ABLAÇÃO ANTI-MEMORIZAÇÃO ESPACIAL (COM vs. SEM NÓS INDIVIDUAIS) ---")
        cols_ab = [
            "cenario",
            "n_features",
            "C",
            "roc_auc_medio",
            "pr_auc_medio",
            "precisao_tau05",
            "recall_tau05",
            "f1_tau05",
            "fa_semana_tau05",
            "latencia_mediana_h",
        ]
        print(df_ablacao[cols_ab].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
        if melhor_cenario:
            print(f"\n  >> Configuração selecionada (sem memorização de tubulações): {melhor_cenario}")

    print("\n--- 1. DESEMPENHO NA VALIDAÇÃO TEMPORAL (LEAVE-ONE-EVENT-OUT COM EMBARGO 14d) ---")
    cols_folds = [
        "grupo_evento", "n_teste", "n_pos_teste", "roc_auc", "pr_auc",
        "prec_tau05", "rec_tau05", "f1_tau05", "fa_semana_tau05", "latencia_horas",
    ]
    cols_existentes = [c for c in cols_folds if c in df_folds.columns]
    print(df_folds[cols_existentes].to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\nResumo das Métricas nos Folds (Média ± Desvio):")
    print(f"  * ROC-AUC Médio:        {df_folds['roc_auc'].mean():.3f} ± {df_folds['roc_auc'].std():.3f}")
    print(f"  * PR-AUC Médio:         {df_folds['pr_auc'].mean():.3f} ± {df_folds['pr_auc'].std():.3f}")
    print(f"  * F1-Score Médio (t=0.5): {df_folds['f1_tau05'].mean():.3f} ± {df_folds['f1_tau05'].std():.3f}")
    print(f"  * Precisão Média (t=0.5): {df_folds['prec_tau05'].mean():.3f} ± {df_folds['prec_tau05'].std():.3f}")
    print(f"  * Recall Médio (t=0.5):   {df_folds['rec_tau05'].mean():.3f} ± {df_folds['rec_tau05'].std():.3f}")
    print(f"  * Falsos Alarmes/Semana:  {df_folds['fa_semana_tau05'].mean():.1f} alertas/semana (em regime Okay)")

    lat_validas = df_folds["latencia_horas"].dropna()
    if len(lat_validas) > 0:
        print(f"  * Latência de Detecção:  {lat_validas.median():.1f} h (mediana pós início de rampa)")

    print("\n--- 2. TRADE-OFF DE LIMIARES OPERACIONAIS (CALIBRAÇÃO DE ALARME SEM FILTRO, k=1) ---")
    linhas_t = []
    for tau in LIMIARES:
        lista_m = threshold_agregado[tau]
        linhas_t.append({
            "Limiar (tau)": f"{tau:.1f}",
            "Precisão": f"{np.mean([m['precisao'] for m in lista_m]):.3f}",
            "Recall": f"{np.mean([m['recall'] for m in lista_m]):.3f}",
            "F1-Score": f"{np.mean([m['f1'] for m in lista_m]):.3f}",
            "FPR (%)": f"{np.mean([m['fpr'] for m in lista_m]) * 100:.2f}%",
            "Falsos Alarmes/Semana": f"{np.mean([m['fa_por_semana'] for m in lista_m]):.1f}",
        })
    print(pd.DataFrame(linhas_t).to_string(index=False))

    if df_comparativo_persist is not None and not df_comparativo_persist.empty:
        print("\n--- 3. AVALIAÇÃO DO FILTRO DE PERSISTÊNCIA TEMPORAL (GRADE PARAMÉTRICA tau x k) ---")
        linhas_p = []
        for _, r in df_comparativo_persist.iterrows():
            linhas_p.append({
                "tau": f"{r['limiar_tau']:.1f}",
                "k (min)": f"{int(r['k_passos'])} ({int(r['janela_minutos'])}m)",
                "Precisão": f"{r['precisao_media']:.3f}",
                "Recall": f"{r['recall_medio']:.3f} ({r['delta_recall_pct']:+.1f}%)",
                "F1-Score": f"{r['f1_medio']:.3f} ({r['delta_f1']:+.3f})",
                "FA/Sem (Okay)": f"{r['fa_por_semana_medio']:.1f}",
                "Redução FA": f"-{r['reducao_fa_semana_pct']:.1f}% (-{r['reducao_fa_semana_abs']:.1f}/sem)",
                "Latência Méd": f"{r['latencia_media_horas']:.2f}h",
                "Atraso Adicional (vs k=1)": f"+{r['atraso_medio_minutos']:.1f} min (+{r['atraso_medio_horas']:.2f}h)",
            })
        print(pd.DataFrame(linhas_p).to_string(index=False))

    print("\n--- 4. TOP 12 ATRIBUTOS PREDITIVOS (COEFICIENTES SCIKIT-LEARN - LOGISTIC REGRESSION) ---")
    print(df_coef_cv.head(12).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- 5. INFERÊNCIA ESTATÍSTICA (STATSMODELS LOGIT: COEFICIENTES, P-VALORES E ODDS RATIOS) ---")
    print(
        f"Ajuste Global: McFadden Pseudo-R² = {metricas_sm['pseudo_r2_mcfadden']:.4f} | "
        f"Log-Likelihood = {metricas_sm['log_likelihood']:,.1f} | N = {metricas_sm['n_obs']:,}"
    )
    print(df_stats.to_string(float_format=lambda x: f"{x:.4f}"))

    caminho_relatorio = os.path.join(DATA_PROCESSED_DIR, "relatorio_regressao_logistica.csv")
    df_folds.to_csv(caminho_relatorio, index=False)
    print(f"\nResultados detalhados dos folds salvos em: {caminho_relatorio}")

    if df_comparativo_persist is not None and not df_comparativo_persist.empty:
        caminho_persist = os.path.join(DATA_PROCESSED_DIR, "comparativo_persistencia.csv")
        df_comparativo_persist.to_csv(caminho_persist, index=False)
        print(f"Comparativo de persistência temporal salvo em: {caminho_persist}")

    if df_ablacao is not None and not df_ablacao.empty:
        caminho_ablacao = os.path.join(DATA_PROCESSED_DIR, "comparativo_ablacao_logistica.csv")
        df_ablacao.to_csv(caminho_ablacao, index=False)
        print(f"Comparativo de ablação anti-memorização salvo em: {caminho_ablacao}")


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    X_df, _, y_bin, grupos, ev_df = carregar_dados()
    df_ablacao, melhor_cenario, melhor_res = executar_ablacao_anti_memorizacao(
        X_df, y_bin, grupos, ev_df
    )
    df_stats, metricas_sm = executar_inferencia_statsmodels(X_df, y_bin)
    exibir_relatorio(
        melhor_res["df_folds"],
        melhor_res["threshold_agregado"],
        melhor_res["df_coef_cv"],
        df_stats,
        metricas_sm,
        melhor_res["df_persist"],
        df_ablacao=df_ablacao,
        melhor_cenario=melhor_cenario,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
