"""
Módulo compartilhado de carregamento, seleção de atributos, validação temporal LOEO
e métricas operacionais para detecção de vazamentos (Aracaju/SE - BattLeDIM 2018).

Garante que todos os modelos (Regressão Logística, SVC e comparativos) utilizem:
  * Exatamente os mesmos folds Leave-One-Event-Out (LOEO) com embargo de 14 dias
  * A mesma separação de atributos invariantes à localização (anti-memorização)
  * As mesmas métricas de classificação, taxa de falsos alarmes/semana e latência
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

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
LIMIARES_PERSISTENCIA = [0.4, 0.5, 0.6, 0.7]
K_PASSOS_GRID = [1, 2, 3, 4, 5, 6]

PREFIXOS_SENSORES_INDIVIDUAIS = (
    "res_P_",
    "res_Q_",
    "d1h_Q_",
    "qmin24h_Q_",
    "qmin24h_delta7d_Q_",
)

FEATURES_INVARIANTES_ORIGINAIS = [
    "res_p_media",
    "res_p_min",
    "res_p_max",
    "res_p_disp",
    "dp1h_media",
    "dp1h_min",
    "dp1h_max",
    "dp1h_media_z",
    "concordancia_pq",
    "dq1h_media",
    "bomba_on",
    "manobra_flag",
    "min_desde_manobra",
    "hora_sin",
    "hora_cos",
]


def eh_sensor_individual(nome_coluna):
    """Identifica colunas amarradas a um nó de pressão ou tubulação específica."""
    return nome_coluna.startswith(PREFIXOS_SENSORES_INDIVIDUAIS)


def selecionar_conjuntos_features(colunas):
    """
    Constrói conjuntos controlados para ablação anti-memorização espacial:
      - baseline_com_nos: colunas originais incluindo nós/tubos individuais
      - invariantes_originais: apenas agregados originais sem nós/tubos individuais
      - invariantes_expandidas: todos os atributos físicos/espaciais invariantes à localização
    """
    colunas = list(colunas)
    individuais = [c for c in colunas if eh_sensor_individual(c)]
    invariantes_orig = [c for c in FEATURES_INVARIANTES_ORIGINAIS if c in colunas]
    invariantes_exp = [c for c in colunas if not eh_sensor_individual(c)]
    baseline_orig = individuais + invariantes_orig

    return {
        "baseline_com_nos": baseline_orig,
        "invariantes_originais": invariantes_orig,
        "invariantes_expandidas": invariantes_exp,
    }


def carregar_dados(silencioso=False):
    if not silencioso:
        print("1) Carregando matrizes processadas...")
    if not os.path.exists(ARQ_FEATURES) or not os.path.exists(ARQ_TARGETS):
        raise FileNotFoundError(
            f"Arquivos ausentes em {DATA_PROCESSED_DIR}. Execute src/data_processing.py primeiro."
        )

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

    y_bin = (y_df["estado"] > 0).astype(int).to_numpy()
    grupos = y_df["grupo_evento"].to_numpy()

    if not silencioso:
        print(f"   Amostras carregadas: {len(X_df):,} | Atributos causais: {X_df.shape[1]}")
        print(
            f"   Distribuição: Classe 0 = {(y_bin == 0).sum():,} ({np.mean(y_bin == 0):.2%}) | "
            f"Classe 1 = {(y_bin == 1).sum():,} ({np.mean(y_bin == 1):.2%})"
        )
        print(f"   Grupos de eventos distintos: {len(np.unique(grupos[grupos >= 0]))}")

    return X_df, y_df, y_bin, grupos, ev_df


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
    gids = [gid for gid in np.unique(g[g >= 0]) if (g == gid).sum() > 10]

    for gid in gids:
        pos = np.where(g == gid)[0]
        ta, tb = max(0, pos[0] - pad), min(n - 1, pos[-1] + pad)
        ea, eb = max(0, ta - emb), min(n - 1, tb + emb)
        teste = np.arange(ta, tb + 1)
        treino = np.r_[0:ea, eb + 1:n]
        if len(treino) > 0 and len(teste) > 0:
            yield int(gid), treino, teste


def aplicar_persistencia(probabilidades, limiar_tau, k_passos):
    if k_passos < 1:
        raise ValueError("k_passos deve ser um inteiro >= 1.")

    probs = np.asarray(probabilidades, dtype=np.float64)
    acima = (probs >= limiar_tau).astype(int)
    if k_passos == 1:
        return acima

    soma_movel = (
        pd.Series(acima)
        .rolling(window=k_passos, min_periods=k_passos)
        .sum()
        .to_numpy()
    )
    return (soma_movel >= k_passos).astype(int)


def calcular_metricas_predicao(y_true, y_pred):
    """Calcula métricas operacionais e de classificação a partir de predições binárias."""
    n_neg = int((y_true == 0).sum())
    dias_neg = (n_neg * PASSO_MIN) / 1440.0

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    falsos_alarmes_semana = (fp / dias_neg * 7.0) if dias_neg > 0 else 0.0

    return {
        "precisao": prec,
        "recall": rec,
        "f1": f1,
        "fpr": fpr,
        "fp_total": int(fp),
        "fn_total": int(fn),
        "tp_total": int(tp),
        "tn_total": int(tn),
        "fa_por_semana": falsos_alarmes_semana,
    }


def avaliar_thresholds(y_true, y_prob, limiares=LIMIARES):
    res = {}
    for tau in limiares:
        y_pred = aplicar_persistencia(y_prob, tau, k_passos=1)
        res[tau] = calcular_metricas_predicao(y_true, y_pred)
    return res


def identificar_evento_fold(ts_fold, y_test, ev_df):
    """Identifica o instante de início e duração do evento principal dentro de um fold."""
    t_inicio = None
    duracao_evento_h = np.nan

    if ev_df is not None:
        t_min_teste = ts_fold.min()
        t_max_teste = ts_fold.max()
        ev_cand = ev_df[
            (pd.to_datetime(ev_df["t_inicio"]) >= t_min_teste)
            & (pd.to_datetime(ev_df["t_inicio"]) <= t_max_teste)
        ]
        if len(ev_cand) > 0:
            ev_row = ev_cand.iloc[0]
            t_inicio = ev_row["t_inicio"]
            duracao_evento_h = ev_row["duracao_dias"] * 24.0

    if t_inicio is None and (y_test == 1).any():
        t_inicio = ts_fold[np.where(y_test == 1)[0][0]]

    return t_inicio, duracao_evento_h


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

    janela_ativa = aplicar_persistencia(prob_seg, tau, k_persist)
    if janela_ativa.any():
        idx_primeiro = int(np.argmax(janela_ativa))
        t_detect = ts_seg[idx_primeiro]
        latencia_horas = (t_detect - pd.to_datetime(t_inicio)).total_seconds() / 3600.0
        return max(0.0, latencia_horas)
    return np.nan


def avaliar_grade_persistencia_fold(
    y_true,
    y_prob,
    timestamps_fold,
    t_inicio_evento,
    gid,
    limiares=LIMIARES_PERSISTENCIA,
    k_grid=K_PASSOS_GRID,
):
    """
    Avalia a grade paramétrica (tau, k) em um único fold temporal, incluindo
    a latência de detecção e o atraso adicional em relação ao baseline (k=1).
    """
    registros_fold = []
    for tau in limiares:
        lat_base_h = (
            calcular_latencia_evento(timestamps_fold, y_prob, t_inicio_evento, tau=tau, k_persist=1)
            if t_inicio_evento is not None
            else np.nan
        )
        for k in k_grid:
            y_pred = aplicar_persistencia(y_prob, tau, k_passos=k)
            m = calcular_metricas_predicao(y_true, y_pred)
            lat_h = (
                calcular_latencia_evento(timestamps_fold, y_prob, t_inicio_evento, tau=tau, k_persist=k)
                if t_inicio_evento is not None
                else np.nan
            )
            atraso_h = (
                lat_h - lat_base_h
                if (not np.isnan(lat_h) and not np.isnan(lat_base_h))
                else np.nan
            )
            registros_fold.append({
                "grupo_evento": gid,
                "limiar_tau": tau,
                "k_passos": k,
                "janela_minutos": k * PASSO_MIN,
                "precisao": m["precisao"],
                "recall": m["recall"],
                "f1": m["f1"],
                "fpr": m["fpr"],
                "fa_por_semana": m["fa_por_semana"],
                "fp_total": m["fp_total"],
                "tp_total": m["tp_total"],
                "fn_total": m["fn_total"],
                "tn_total": m["tn_total"],
                "latencia_horas": lat_h,
                "latencia_minutos": lat_h * 60.0 if not np.isnan(lat_h) else np.nan,
                "atraso_deteccao_horas": atraso_h,
                "atraso_deteccao_minutos": atraso_h * 60.0 if not np.isnan(atraso_h) else np.nan,
            })
    return registros_fold


def consolidar_comparativo_persistencia(df_persist_folds):
    """
    Agrega os resultados da grade (tau, k) entre todos os folds LOEO e calcula
    as variações percentuais/absolutas frente ao baseline sem filtro (k=1).
    """
    agrupado = (
        df_persist_folds.groupby(["limiar_tau", "k_passos", "janela_minutos"], as_index=False)
        .agg(
            precisao_media=("precisao", "mean"),
            recall_medio=("recall", "mean"),
            f1_medio=("f1", "mean"),
            fpr_medio=("fpr", "mean"),
            fa_por_semana_medio=("fa_por_semana", "mean"),
            latencia_media_horas=("latencia_horas", "mean"),
            latencia_mediana_horas=("latencia_horas", "median"),
            atraso_medio_horas=("atraso_deteccao_horas", "mean"),
            atraso_medio_minutos=("atraso_deteccao_minutos", "mean"),
            atraso_mediano_minutos=("atraso_deteccao_minutos", "median"),
            eventos_detectados=("latencia_horas", lambda s: int(s.notna().sum())),
        )
        .sort_values(["limiar_tau", "k_passos"])
        .reset_index(drop=True)
    )

    baselines = agrupado[agrupado["k_passos"] == 1].set_index("limiar_tau")

    reducao_fa_abs = []
    reducao_fa_pct = []
    delta_recall_pct = []
    delta_f1 = []

    for _, row in agrupado.iterrows():
        tau = row["limiar_tau"]
        base = baselines.loc[tau]

        fa_b = base["fa_por_semana_medio"]
        fa_k = row["fa_por_semana_medio"]
        red_abs = fa_b - fa_k
        red_pct = ((fa_b - fa_k) / fa_b * 100.0) if fa_b > 0 else 0.0

        rec_b = base["recall_medio"]
        rec_k = row["recall_medio"]
        d_rec_pct = ((rec_k - rec_b) / rec_b * 100.0) if rec_b > 0 else 0.0

        f1_b = base["f1_medio"]
        f1_k = row["f1_medio"]
        d_f1 = f1_k - f1_b

        reducao_fa_abs.append(red_abs)
        reducao_fa_pct.append(red_pct)
        delta_recall_pct.append(d_rec_pct)
        delta_f1.append(d_f1)

    agrupado["reducao_fa_semana_abs"] = reducao_fa_abs
    agrupado["reducao_fa_semana_pct"] = reducao_fa_pct
    agrupado["delta_recall_pct"] = delta_recall_pct
    agrupado["delta_f1"] = delta_f1

    return agrupado


def escore_para_probabilidade(scores):
    """
    Mapeia decision_function (margem assinada, 0 = fronteira) para [0, 1]
    via sigmoide monotônica, preservando integralmente ROC-AUC, PR-AUC e
    o limiar nativo tau=0.5 <-> margem >= 0.
    """
    s = np.clip(np.asarray(scores, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-s))


def resumir_fold(gid, idx_train, idx_test, y_test, prob_test, ts_fold, ev_df, k_persist=3):
    """Calcula dicionário padronizado de métricas de um fold LOEO."""
    roc_auc = roc_auc_score(y_test, prob_test)
    pr_auc = average_precision_score(y_test, prob_test)
    m_k1 = calcular_metricas_predicao(y_test, aplicar_persistencia(prob_test, 0.5, k_passos=1))
    m_kp = calcular_metricas_predicao(y_test, aplicar_persistencia(prob_test, 0.5, k_passos=k_persist))

    t_inicio, duracao_evento_h = identificar_evento_fold(ts_fold, y_test, ev_df)
    latencia_h = (
        calcular_latencia_evento(ts_fold, prob_test, t_inicio, tau=0.5, k_persist=k_persist)
        if t_inicio is not None
        else np.nan
    )

    return {
        "grupo_evento": gid,
        "n_treino": len(idx_train),
        "n_teste": len(idx_test),
        "n_pos_teste": int(y_test.sum()),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "prec_tau05": m_k1["precisao"],
        "rec_tau05": m_k1["recall"],
        "f1_tau05": m_k1["f1"],
        "fpr_tau05": m_k1["fpr"],
        "fa_semana_tau05": m_k1["fa_por_semana"],
        "prec_persist": m_kp["precisao"],
        "rec_persist": m_kp["recall"],
        "f1_persist": m_kp["f1"],
        "fa_semana_persist": m_kp["fa_por_semana"],
        "latencia_horas": latencia_h,
        "duracao_evento_h": duracao_evento_h,
    }
