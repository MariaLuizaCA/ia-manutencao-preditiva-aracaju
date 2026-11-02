"""
Treinamento, Validação Temporal e Inferência Estatística da Regressão Logística
Problema: Detecção Binária de Vazamentos em Redes de Abastecimento (Aracaju/SE)
Alvo: 0 (Operação Normal / Okay), 1 (Vazamento / Anomalia Ativa)

Metodologia:
  * Validação Leave-One-Event-Out (LOEO) com Embargo temporal de 14 dias
  * StandardScaler ajustado estritamente no fold de treino (sem vazamento de dados)
  * Modelagem Preditiva via Scikit-learn (LogisticRegression com class_weight='balanced')
  * Inferência Estatística e Explicabilidade via Statsmodels (Logit: coeficientes, p-valores e Odds Ratios)
  * Avaliação por múltiplos limiares de decisão (taxa de falsos alarmes, PR-AUC, F1-score)
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_fscore_support,
    confusion_matrix,
)
import statsmodels.api as sm


DATA_PROCESSED_DIR = os.environ.get("DATA_PROCESSED_DIR", os.path.join("data", "processed"))
ARQ_FEATURES = os.path.join(DATA_PROCESSED_DIR, "features.csv")
ARQ_TARGETS = os.path.join(DATA_PROCESSED_DIR, "targets.csv")
ARQ_EVENTOS = os.path.join(DATA_PROCESSED_DIR, "eventos.csv")

PASSO_MIN = 5
PASSOS_HORA = 60 // PASSO_MIN      # 12
PASSOS_DIA = 24 * PASSOS_HORA      # 288
PAD_TESTE_DIAS = 7
EMBARGO_DIAS = 14
LIMIARES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]



# 1. CARREGAMENTO E ALINHAMENTO
def carregar_dados():
    print("1) Carregando matrizes processadas...")
    if not os.path.exists(ARQ_FEATURES) or not os.path.exists(ARQ_TARGETS):
        raise FileNotFoundError(f"Arquivos ausentes em {DATA_PROCESSED_DIR}. Execute src/data_processing.py primeiro.")

    X_df = pd.read_csv(ARQ_FEATURES)
    y_df = pd.read_csv(ARQ_TARGETS)
    ev_df = pd.read_csv(ARQ_EVENTOS) if os.path.exists(ARQ_EVENTOS) else None

    X_df["timestamp"] = pd.to_datetime(X_df["timestamp"])
    y_df["timestamp"] = pd.to_datetime(y_df["timestamp"])

    X_df = X_df.set_index("timestamp").sort_index()
    y_df = y_df.set_index("timestamp").sort_index()

    idx_comum = X_df.index.intersection(y_df.index)
    X_df = X_df.loc[idx_comum]
    y_df = y_df.loc[idx_comum]

    # Alvo binário: 0 (Normal) vs 1 (Vazamento)
    y_bin = (y_df["estado"] > 0).astype(int).to_numpy()
    grupos = y_df["grupo_evento"].to_numpy()

    print(f"   Amostras carregadas: {len(X_df):,} | Atributos causais: {X_df.shape[1]}")
    print(f"   Distribuição: Classe 0 = {(y_bin == 0).sum():,} ({np.mean(y_bin == 0):.2%}) | "
          f"Classe 1 = {(y_bin == 1).sum():,} ({np.mean(y_bin == 1):.2%})")
    print(f"   Grupos de eventos distintos: {len(np.unique(grupos[grupos >= 0]))}")

    return X_df, y_df, y_bin, grupos, ev_df



# 2. GERADOR DE SPLITS TEMPORAIS COM EMBARGO

def splits_por_evento(grupo_evento, pad_dias=PAD_TESTE_DIAS, embargo_dias=EMBARGO_DIAS):
    """
    Gera (id_grupo, idx_treino, idx_teste) tipo leave-one-event-out.
    Teste = bloco do evento +- pad_dias (contém exemplos 'Okay' vizinhos).
    Treino = dados restantes excluindo o teste e a margem de embargo nos dois lados.
    """
    g = np.asarray(grupo_evento)
    n = len(g)
    pad = pad_dias * PASSOS_DIA
    emb = embargo_dias * PASSOS_DIA
    gids = [gid for gid in np.unique(g[g >= 0]) if (g == gid).sum() > 10]  # filtra ruídos pontuais

    for gid in gids:
        pos = np.where(g == gid)[0]
        ta, tb = max(0, pos[0] - pad), min(n - 1, pos[-1] + pad)
        ea, eb = max(0, ta - emb), min(n - 1, tb + emb)
        teste = np.arange(ta, tb + 1)
        treino = np.r_[0:ea, eb + 1:n]
        # Garante que o treino tenha ambas as classes
        if len(treino) > 0 and len(teste) > 0:
            yield int(gid), treino, teste



# 3. VALIDAÇÃO CRUZADA TEMPORAL (SCIKIT-LEARN)

def avaliar_thresholds(y_true, y_prob, limiares=LIMIARES):
    res = {}
    n_neg = int((y_true == 0).sum())
    n_pos = int((y_true == 1).sum())
    dias_neg = (n_neg * PASSO_MIN) / 1440.0

    for tau in limiares:
        y_pred = (y_prob >= tau).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        falsos_alarmes_semana = (fp / dias_neg * 7.0) if dias_neg > 0 else 0.0

        res[tau] = {
            "precisao": prec,
            "recall": rec,
            "f1": f1,
            "fpr": fpr,
            "fp_total": fp,
            "fn_total": fn,
            "tp_total": tp,
            "tn_total": tn,
            "fa_por_semana": falsos_alarmes_semana,
        }
    return res


def calcular_latencia_evento(timestamps, y_prob, t_inicio, tau=0.5, k_persist=3):
    """
    Calcula o tempo (em horas) entre t_inicio e o primeiro alarme sustentado
    por pelo menos k_persist passos consecutivos.
    """
    pos_depois = np.where(timestamps >= pd.to_datetime(t_inicio))[0]
    if len(pos_depois) == 0:
        return np.nan

    prob_seg = y_prob[pos_depois]
    ts_seg = timestamps[pos_depois]
    acima = prob_seg >= tau

    # Detecção sustentada (janela móvel de k passos)
    janela_ativa = pd.Series(acima).rolling(k_persist).sum() >= k_persist
    if janela_ativa.any():
        idx_primeiro = int(janela_ativa.to_numpy().argmax())
        t_detect = ts_seg[idx_primeiro]
        latencia_horas = (t_detect - pd.to_datetime(t_inicio)).total_seconds() / 3600.0
        return max(0.0, latencia_horas)
    return np.nan


def executar_validacao_cruzada(X_df, y_bin, grupos, ev_df):
    print("\n2) Executando Validação Cruzada por Evento (LOEO com Embargo 14d)...")
    feature_names = list(X_df.columns)
    X_vals = X_df.to_numpy(dtype=np.float32)
    timestamps = X_df.index

    folds_res = []
    threshold_agregado = {tau: [] for tau in LIMIARES}
    coeficientes_folds = []

    for gid, idx_train, idx_test in splits_por_evento(grupos):
        y_train, y_test = y_bin[idx_train], y_bin[idx_test]
        if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
            continue

        # Normalização estritamente ajustada no fold de treino
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_vals[idx_train])
        X_test_s = scaler.transform(X_vals[idx_test])

        # Regressão Logística com ponderação balanceada de classes
        clf = LogisticRegression(
            penalty="l2",
            C=1.0,
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        )
        clf.fit(X_train_s, y_train)
        coeficientes_folds.append(clf.coef_[0])

        prob_test = clf.predict_proba(X_test_s)[:, 1]

        # Métricas globais do fold
        roc_auc = roc_auc_score(y_test, prob_test)
        pr_auc = average_precision_score(y_test, prob_test)
        t_metrics = avaliar_thresholds(y_test, prob_test, LIMIARES)

        for tau in LIMIARES:
            threshold_agregado[tau].append(t_metrics[tau])

        # Avaliação de latência se houver metadados de evento
        latencia_h = np.nan
        duracao_evento_h = np.nan
        if ev_df is not None:
            # Encontra evento associado ao grupo
            t_min_teste = timestamps[idx_test].min()
            t_max_teste = timestamps[idx_test].max()
            ev_cand = ev_df[(pd.to_datetime(ev_df["t_inicio"]) >= t_min_teste) &
                            (pd.to_datetime(ev_df["t_inicio"]) <= t_max_teste)]
            if len(ev_cand) > 0:
                ev_row = ev_cand.iloc[0]
                t_inicio = ev_row["t_inicio"]
                duracao_evento_h = ev_row["duracao_dias"] * 24.0
                latencia_h = calcular_latencia_evento(timestamps[idx_test], prob_test, t_inicio, tau=0.5)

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
    coef_medio = np.mean(coeficientes_folds, axis=0)
    df_coef_cv = pd.DataFrame({
        "feature": feature_names,
        "coef_medio": coef_medio,
        "coef_abs": np.abs(coef_medio)
    }).sort_values(by="coef_abs", ascending=False)

    return df_folds, threshold_agregado, df_coef_cv



# 4. INFERÊNCIA ESTATÍSTICA (STATSMODELS LOGIT)

def executar_inferencia_statsmodels(X_df, y_bin):
    """
    Ajusta modelo Logit interpretável com variáveis agregadas e físicas essenciais
    para evitar multicolinearidade perfeita de 33 nós de pressão e obter
    p-valores e intervalos de confiança exatos para o relatório acadêmico.
    """
    print("\n3) Executando Inferência Estatística via Statsmodels...")

    # Seleção de variáveis físicas agregadas chave + nós representativos
    features_fisicas = [
        "res_p_media",
        "res_p_disp",
        "dp1h_media_z",
        "concordancia_pq",
        "dq1h_media",
        "qmin24h_delta7d_Q_p227",
        "qmin24h_delta7d_Q_p235",
        "bomba_on",
        "manobra_flag",
        "min_desde_manobra",
        "hora_sin",
        "hora_cos",
        "res_P_n1",
        "res_P_n188",
        "res_P_n469",
        "res_P_n769",
    ]
    features_presentes = [f for f in features_fisicas if f in X_df.columns]

    X_sub = X_df[features_presentes].copy()
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X_sub), index=X_sub.index, columns=X_sub.columns)
    X_sm = sm.add_constant(X_scaled)

    # Ajuste Logit
    try:
        model = sm.Logit(y_bin, X_sm)
        # Usamos lbfgs com leve regularização se Newton apresentar singularidade
        res = model.fit(disp=False, method="lbfgs", maxiter=500)
    except Exception as e:
        print(f"   [AVISO] Ajuste Newton direto falhou ({e}). Tentando com regularização L1 suave...")
        model = sm.Logit(y_bin, X_sm)
        res = model.fit_regularized(method="l1", alpha=1e-3, disp=False)

    params = res.params
    # Erros-padrão assintóticos (se disponíveis no resultado)
    if hasattr(res, "bse"):
        bse = res.bse
        pvalues = res.pvalues
        ci = res.conf_int()
    else:
        # Fallback para regularizado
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

    pseudo_r2 = getattr(res, "prsquared", np.nan)
    llf = getattr(res, "llf", np.nan)
    aic = getattr(res, "aic", np.nan)

    metricas_modelo = {
        "pseudo_r2_mcfadden": pseudo_r2,
        "log_likelihood": llf,
        "aic": aic,
        "n_obs": len(y_bin),
    }

    return df_stats, metricas_modelo



# 5. RELATÓRIO E EXIBIÇÃO DE RESULTADOS

def exibir_relatorio(df_folds, threshold_agregado, df_coef_cv, df_stats, metricas_sm):
    print("\n" + "=" * 80)
    print("           RELATÓRIO DE MODELAGEM - REGRESSÃO LOGÍSTICA BINÁRIA")
    print("=" * 80)

    print("\n--- 1. DESEMPENHO NA VALIDAÇÃO TEMPORAL (LEAVE-ONE-EVENT-OUT COM EMBARGO 14d) ---")
    cols_folds = ["grupo_evento", "n_teste", "n_pos_teste", "roc_auc", "pr_auc",
                  "prec_tau05", "rec_tau05", "f1_tau05", "fa_semana_tau05", "latencia_horas"]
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

    print("\n--- 2. TRADE-OFF DE LIMIARES OPERACIONAIS (CALIBRAÇÃO DE ALARME) ---")
    linhas_t = []
    for tau in LIMIARES:
        lista_m = threshold_agregado[tau]
        prec_m = np.mean([m["precisao"] for m in lista_m])
        rec_m = np.mean([m["recall"] for m in lista_m])
        f1_m = np.mean([m["f1"] for m in lista_m])
        fa_m = np.mean([m["fa_por_semana"] for m in lista_m])
        fpr_m = np.mean([m["fpr"] for m in lista_m])
        linhas_t.append({
            "Limiar (tau)": f"{tau:.1f}",
            "Precisão": f"{prec_m:.3f}",
            "Recall": f"{rec_m:.3f}",
            "F1-Score": f"{f1_m:.3f}",
            "FPR (%)": f"{fpr_m * 100:.2f}%",
            "Falsos Alarmes/Semana": f"{fa_m:.1f}"
        })
    print(pd.DataFrame(linhas_t).to_string(index=False))

    print("\n--- 3. TOP 12 ATRIBUTOS PREDITIVOS (COEFICIENTES SCIKIT-LEARN - LOGISTIC REGRESSION) ---")
    print(df_coef_cv.head(12).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n--- 4. INFERÊNCIA ESTATÍSTICA (STATSMODELS LOGIT: COEFICIENTES, P-VALORES E ODDS RATIOS) ---")
    print(f"Ajuste Global: McFadden Pseudo-R² = {metricas_sm['pseudo_r2_mcfadden']:.4f} | "
          f"Log-Likelihood = {metricas_sm['log_likelihood']:,.1f} | N = {metricas_sm['n_obs']:,}")
    print(df_stats.to_string(float_format=lambda x: f"{x:.4f}"))

    # Salva relatório em disco
    caminho_relatorio = os.path.join(DATA_PROCESSED_DIR, "relatorio_regressao_logistica.csv")
    df_folds.to_csv(caminho_relatorio, index=False)
    print(f"\nResultados detalhados salvos em: {caminho_relatorio}")


# MAIN

def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    X_df, y_df, y_bin, grupos, ev_df = carregar_dados()
    df_folds, threshold_agregado, df_coef_cv = executar_validacao_cruzada(X_df, y_bin, grupos, ev_df)
    df_stats, metricas_sm = executar_inferencia_statsmodels(X_df, y_bin)
    exibir_relatorio(df_folds, threshold_agregado, df_coef_cv, df_stats, metricas_sm)
    return 0


if __name__ == "__main__":
    sys.exit(main())
