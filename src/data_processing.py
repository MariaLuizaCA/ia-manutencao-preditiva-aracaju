"""
Pipeline de tratamento, engenharia de atributos e rotulagem
Detecção precoce de vazamentos - calibração RMA/Aracaju (dados BattLeDIM 2018 como benchmark)

Saídas (data/processed/):
  features.csv  -> timestamp + atributos causais (só usam dados do passado)
  targets.csv   -> timestamp + estado (0/1/2), vazões de vazamento e grupo_evento (p/ split)
  eventos.csv   -> metadados dos vazamentos (início, fim, rampa, pico, tipo)

Correções em relação à versão anterior:
  * merge/validação por timestamp (não por posição); leitura com sep=';' e decimal=','
  * asserts de unidade/ordem de grandeza (conversão configurável para m.c.a. e m³/h)
  * TODOS os sensores de pressão e vazão (inclui PUMP_1 como marcador de manobra)
  * sem vibração sintética e sem colunas duplicadas
  * atributos causais: resíduo vs. mesmo horário dos 7 dias anteriores, ΔP, gradiente
    espacial, vazão mínima 24 h, concordância pressão-vazão, flag de manobra
  * rótulo por evento (fase incipiente/franca), com limiar mínimo de vazão detectável
  * alvo (leak_flag/estado) separado da matriz X; sem timestamp em X
  * splits por evento com embargo + auditoria de integridade (causalidade, leakage, balanço)
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd

# =============================================================================
# CONFIGURAÇÃO
# =============================================================================
DATA_RAW_DIR = os.environ.get("DATA_RAW_DIR", os.path.join("data", "raw"))
DATA_PROCESSED_DIR = os.environ.get("DATA_PROCESSED_DIR", os.path.join("data", "processed"))

ARQ_PRESSAO = "2018_SCADA_Pressures.csv"
ARQ_VAZAO = "2018_SCADA_Flows.csv"
ARQ_VAZAMENTO = "2018_Leakages.csv"

# Unidades de ENTRADA (ajuste ao trocar de fonte de dados, ex.: SCADA da operadora)
UNIDADE_PRESSAO = "mca"   # 'mca' | 'bar' | 'kpa' | 'psi'
UNIDADE_VAZAO = "m3h"     # 'm3h' | 'ls' | 'm3s'
FATOR_PRESSAO_PARA_MCA = {"mca": 1.0, "bar": 10.1972, "kpa": 0.101972, "psi": 0.70307}
FATOR_VAZAO_PARA_M3H = {"m3h": 1.0, "ls": 3.6, "m3s": 3600.0}

# Faixa operacional esperada (m.c.a.) para distribuição; apenas gera aviso
PRESSAO_FAIXA_OPERACAO = (10.0, 50.0)
# Faixa larga: fora dela a unidade está certamente errada -> erro
PRESSAO_MEDIANA_VALIDA = (5.0, 100.0)
# Abaixo disso a escala é de setor/DMC, não de grande adutora (DN1000 ~ 2.800+ m³/h)
VAZAO_ESCALA_ADUTORA_M3H = 1000.0

PASSO_MIN = 5
PASSOS_HORA = 60 // PASSO_MIN          # 12
PASSOS_DIA = 24 * PASSOS_HORA          # 288

COL_BOMBA = "PUMP_1"                   # nome original da coluna da bomba (tabela de vazões)
LIMIAR_BOMBA_LIGADA_M3H = 5.0

# Atributos
DIAS_BASELINE = 7                      # baseline = mediana do mesmo horário nos N dias anteriores
JANELA_SUAVIZACAO = PASSOS_HORA        # 1 h (trailing)
JANELA_MANOBRA = 6                     # 30 min após troca de estado da bomba
DIAS_JANELA_Z = 7
LOOKBACK_MAX_DIAS = DIAS_BASELINE + DIAS_JANELA_Z

# Rotulagem
VAZAO_MIN_DETECTAVEL_M3H = 2.0         # abaixo disso o vazamento é tratado como "Okay"
PICO_MIN_EVENTO_M3H = 10.0             # eventos com pico menor = vazamento crônico de fundo
                                       # (não rotulados; ficam em leak_cronico_m3h). Use 0 p/ rotular todos.
RAMPA_MIN_H = 6.0                      # rampa menor que isso => vazamento abrupto
FRACAO_PLATO = 0.9                     # "pleno" = 90% do pico de referência (P95 do evento)
MODO_ROTULAGEM = os.environ.get("MODO_ROTULAGEM", "binario")  # 'binario' (0=Normal, 1=Vazamento) ou '3estados'
if MODO_ROTULAGEM == "binario":
    NOMES_ESTADO = {0: "Operacao Normal (Okay)", 1: "Vazamento / Anomalia Ativa"}
else:
    NOMES_ESTADO = {0: "Okay", 1: "Prestes a Vazar (incipiente)", 2: "Vazando (franco)"}

# Split por evento
PAD_TESTE_DIAS = 7                     # dias de "Okay" incluídos em volta de cada evento no teste
EMBARGO_DIAS = LOOKBACK_MAX_DIAS       # buffer entre treino e teste (>= lookback das features)


def aviso(msg):
    print(f"  [AVISO] {msg}")

# 1. LEITURA E VALIDAÇÃO
def ler_tabela(caminho):
    df = pd.read_csv(caminho, sep=";", decimal=",")
    df.columns = df.columns.str.strip()
    tcols = [c for c in df.columns if c.lower() in ("timestamp", "time", "date", "datetime")]
    if len(tcols) != 1:
        raise ValueError(f"{caminho}: coluna de tempo não identificada ({list(df.columns[:3])}...)")
    df[tcols[0]] = pd.to_datetime(df[tcols[0]], format="%Y-%m-%d %H:%M:%S")
    df = df.rename(columns={tcols[0]: "timestamp"}).set_index("timestamp").sort_index()
    nao_num = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if nao_num:
        raise ValueError(f"{caminho}: colunas não numéricas após parsing: {nao_num}")
    return df


def validar_temporal(nome, df):
    if not df.index.is_unique:
        raise ValueError(f"{nome}: timestamps duplicados")
    passos = df.index.to_series().diff().dropna().unique()
    if len(passos) != 1 or passos[0] != pd.Timedelta(minutes=PASSO_MIN):
        raise ValueError(f"{nome}: passo irregular {passos[:5]} (esperado {PASSO_MIN} min)")


def tratar_faltantes(nome, df, limite_ffill=6, tol=0.001):
    """Preenche lacunas curtas (<=30 min) só nos SINAIS; o restante é reportado."""
    n_nan = int(df.isna().sum().sum())
    if n_nan:
        df = df.ffill(limit=limite_ffill)
        restante = int(df.isna().sum().sum())
        frac = restante / df.size
        aviso(f"{nome}: {n_nan} NaN; após ffill curto restam {restante} ({frac:.4%})")
        if frac > tol:
            raise ValueError(f"{nome}: excesso de faltantes ({frac:.2%})")
    return df


def detectar_flatline(nome, df, dias=1):
    plano = (df.diff() == 0).rolling(dias * PASSOS_DIA).sum() >= dias * PASSOS_DIA
    ruins = plano.any()
    ruins = list(ruins[ruins].index)
    if ruins:
        aviso(f"{nome}: sensores travados (flatline > {dias} dia): {ruins}")


def carregar():
    P = ler_tabela(os.path.join(DATA_RAW_DIR, ARQ_PRESSAO))
    F = ler_tabela(os.path.join(DATA_RAW_DIR, ARQ_VAZAO))
    L = ler_tabela(os.path.join(DATA_RAW_DIR, ARQ_VAZAMENTO))
    for nome, df in (("pressões", P), ("vazões", F), ("vazamentos", L)):
        validar_temporal(nome, df)

    # Alinhamento por timestamp
    idx = P.index.intersection(F.index).intersection(L.index)
    for nome, df in (("pressões", P), ("vazões", F), ("vazamentos", L)):
        if len(idx) != len(df):
            aviso(f"{nome}: {len(df) - len(idx)} timestamps sem correspondência nas outras tabelas")
    P, F, L = P.loc[idx], F.loc[idx], L.loc[idx]
    validar_temporal("tabelas alinhadas", P)

    # Rótulo nunca é preenchido com 0 silenciosamente
    if L.isna().any().any():
        raise ValueError("Tabela de vazamentos contém NaN: corrija a origem, não use fillna(0).")
    if (L < 0).any().any():
        raise ValueError("Tabela de vazamentos contém valores negativos.")

    P = tratar_faltantes("pressões", P)
    F = tratar_faltantes("vazões", F)
    detectar_flatline("pressões", P)

    # Conversão para m.c.a. e m³/h
    P = P * FATOR_PRESSAO_PARA_MCA[UNIDADE_PRESSAO.lower()]
    F = F * FATOR_VAZAO_PARA_M3H[UNIDADE_VAZAO.lower()]
    L = L * FATOR_VAZAO_PARA_M3H[UNIDADE_VAZAO.lower()]

    if COL_BOMBA not in F.columns:
        raise ValueError(f"Coluna {COL_BOMBA} ausente na tabela de vazões: {list(F.columns)}")
    P.columns = "P_" + P.columns
    F.columns = "Q_" + F.columns
    L.columns = L.columns.astype(str)
    return P, F, L


def validar_fisica(P, F):
    med = P.median()
    ruins = med[(med < PRESSAO_MEDIANA_VALIDA[0]) | (med > PRESSAO_MEDIANA_VALIDA[1])]
    if len(ruins):
        raise ValueError(f"Unidade de pressão suspeita (mediana fora de {PRESSAO_MEDIANA_VALIDA} m.c.a.): "
                         f"{ruins.round(1).to_dict()}")
    if (P <= 0).any().any():
        aviso(f"{int((P <= 0).sum().sum())} leituras de pressão <= 0 (falha de sensor ou transiente)")
    fora = ((P < PRESSAO_FAIXA_OPERACAO[0]) | (P > PRESSAO_FAIXA_OPERACAO[1])).to_numpy().mean()
    aviso(f"pressão: mediana geral {np.median(P.to_numpy()):.1f} m.c.a.; "
          f"{fora:.1%} das leituras fora de {PRESSAO_FAIXA_OPERACAO} m.c.a.") if fora > 0.05 else None
    if (F < 0).any().any():
        raise ValueError("Vazões negativas nas tabelas de vazão.")
    q_max = F.drop(columns=["Q_" + COL_BOMBA]).max().max()
    if q_max < VAZAO_ESCALA_ADUTORA_M3H:
        aviso(f"vazão máxima de {q_max:.0f} m³/h: escala de setor/DMC, NÃO de grande adutora "
              f"(DN1000 a 1-2 m/s ~ 2.800-5.700 m³/h). Não misture regimes sem normalização.")



# 2. ATRIBUTOS CAUSAIS (usam apenas t e o passado)
def baseline_mesmo_horario(df, dias=DIAS_BASELINE):
    """Mediana do mesmo horário nos `dias` anteriores. NaN até haver histórico completo."""
    pilha = np.stack([df.shift(PASSOS_DIA * k).to_numpy(np.float32) for k in range(1, dias + 1)])
    return pd.DataFrame(np.median(pilha, axis=0), index=df.index, columns=df.columns)


def construir_features(P, F):
    col_bomba = "Q_" + COL_BOMBA
    Q = F.drop(columns=[col_bomba])
    bomba = F[col_bomba]

    # Resíduo vs. perfil diário (remove padrão de demanda), suavizado com janela trailing
    res_p = (P - baseline_mesmo_horario(P)).rolling(JANELA_SUAVIZACAO, min_periods=JANELA_SUAVIZACAO).mean()
    res_q = (Q - baseline_mesmo_horario(Q)).rolling(JANELA_SUAVIZACAO, min_periods=JANELA_SUAVIZACAO).mean()
    res_p.columns = "res_" + res_p.columns
    res_q.columns = "res_" + res_q.columns

    # ΔP e ΔQ em 1 h
    dp = P - P.shift(PASSOS_HORA)
    dq = Q - Q.shift(PASSOS_HORA)

    agg = pd.DataFrame(index=P.index)
    agg["res_p_media"] = res_p.mean(axis=1)
    agg["res_p_mediana"] = res_p.median(axis=1)
    agg["res_p_min"] = res_p.min(axis=1)
    agg["res_p_max"] = res_p.max(axis=1)
    agg["res_p_disp"] = res_p.std(axis=1)            # gradiente espacial entre nós
    agg["res_p_p10"] = res_p.quantile(0.10, axis=1)
    agg["res_p_p90"] = res_p.quantile(0.90, axis=1)
    agg["res_p_iqr"] = res_p.quantile(0.75, axis=1) - res_p.quantile(0.25, axis=1)
    agg["res_p_amplitude"] = agg["res_p_max"] - agg["res_p_min"]
    agg["res_p_assimetria_inf"] = agg["res_p_min"] - agg["res_p_mediana"]
    agg["res_p_frac_neg_05"] = (res_p < -0.5).mean(axis=1)
    agg["res_p_frac_neg_10"] = (res_p < -1.0).mean(axis=1)

    agg["dp1h_media"] = dp.mean(axis=1)
    agg["dp1h_min"] = dp.min(axis=1)
    agg["dp1h_max"] = dp.max(axis=1)
    agg["dp1h_disp"] = dp.std(axis=1)
    agg["dp1h_assimetria_inf"] = agg["dp1h_min"] - dp.median(axis=1)

    w = DIAS_JANELA_Z * PASSOS_DIA
    mu = agg["dp1h_media"].rolling(w, min_periods=PASSOS_DIA).mean()
    sd = agg["dp1h_media"].rolling(w, min_periods=PASSOS_DIA).std().replace(0, np.nan)
    agg["dp1h_media_z"] = (agg["dp1h_media"] - mu) / sd  # anomalia de gradiente (z-score móvel passado)

    mu_rp = agg["res_p_media"].rolling(w, min_periods=PASSOS_DIA).mean()
    sd_rp = agg["res_p_media"].rolling(w, min_periods=PASSOS_DIA).std().clip(lower=1e-6)
    agg["res_p_media_z"] = (agg["res_p_media"] - mu_rp) / sd_rp

    mu_rp_min = agg["res_p_min"].rolling(w, min_periods=PASSOS_DIA).mean()
    sd_rp_min = agg["res_p_min"].rolling(w, min_periods=PASSOS_DIA).std().clip(lower=1e-6)
    agg["res_p_min_z"] = (agg["res_p_min"] - mu_rp_min) / sd_rp_min

    # Vazão: variação 1 h, mínima 24 h (proxy da vazão mínima noturna) e sua variação em 7 dias
    dq.columns = "d1h_" + dq.columns
    qmin = Q.rolling(PASSOS_DIA, min_periods=PASSOS_DIA).min()
    mnf_delta = qmin - qmin.shift(DIAS_BASELINE * PASSOS_DIA)
    qmin.columns = "qmin24h_" + qmin.columns
    mnf_delta.columns = "qmin24h_delta7d_" + mnf_delta.columns

    # Agregações de vazão invariantes à tubulação individual
    agg["res_q_total"] = res_q.sum(axis=1)
    agg["res_q_media"] = res_q.mean(axis=1)
    agg["res_q_max"] = res_q.max(axis=1)
    mu_rq = agg["res_q_total"].rolling(w, min_periods=PASSOS_DIA).mean()
    sd_rq = agg["res_q_total"].rolling(w, min_periods=PASSOS_DIA).std().clip(lower=1e-6)
    agg["res_q_total_z"] = (agg["res_q_total"] - mu_rq) / sd_rq

    agg["dq1h_total"] = dq.sum(axis=1)
    agg["qmin24h_total"] = qmin.sum(axis=1)
    agg["qmin24h_delta7d_total"] = mnf_delta.sum(axis=1)
    agg["qmin24h_delta7d_max"] = mnf_delta.max(axis=1)

    # Concordância pressão-vazão: vazamento => P↓ e Q↑ (-1); fechamento => P↑ Q↓ (-1 tb, mas ΔQ<0);
    # partida de bomba => ambos ↑ (+1). Sinal separa os regimes junto com os flags de manobra.
    dq_medio = dq.mean(axis=1)
    agg["concordancia_pq"] = np.sign(agg["dp1h_media"]) * np.sign(dq_medio)
    agg["dq1h_media"] = dq_medio
    agg["concordancia_res_pq"] = np.sign(agg["res_p_media"]) * np.sign(agg["res_q_total"])
    agg["indice_vazamento_pq"] = (-agg["res_p_min"]).clip(lower=0.0) * agg["res_q_total"].clip(lower=0.0)

    # Manobra operacional (bomba): flag, e minutos desde a última troca de estado
    bomba_on = (bomba > LIMIAR_BOMBA_LIGADA_M3H).astype(np.int8)
    troca = bomba_on.diff().abs().fillna(0)
    manobra = pd.DataFrame(index=P.index)
    manobra["bomba_on"] = bomba_on
    manobra["manobra_flag"] = troca.rolling(JANELA_MANOBRA, min_periods=1).max().astype(np.int8)
    pos = np.arange(len(troca))
    ultimo = pd.Series(np.where(troca.to_numpy() > 0, pos, np.nan), index=troca.index).ffill()
    manobra["min_desde_manobra"] = ((pos - ultimo) * PASSO_MIN).clip(upper=24 * 60).fillna(24 * 60)

    # Calendário (hora do dia); não inclui mês/dia do ano para não induzir memorização temporal
    hora = P.index.hour + P.index.minute / 60.0
    cal = pd.DataFrame({"hora_sin": np.sin(2 * np.pi * hora / 24),
                        "hora_cos": np.cos(2 * np.pi * hora / 24)}, index=P.index)

    X = pd.concat([res_p, res_q, agg, dq, qmin, mnf_delta, manobra, cal], axis=1)
    return X.astype(np.float32)


# 3. ROTULAGEM POR EVENTO (usa o futuro; permitido só no ALVO)

def extrair_eventos(L):
    linhas = []
    for c in L.columns:
        ativo = (L[c] > 0).to_numpy()
        if not ativo.any():
            continue
        i0 = int(ativo.argmax())
        i1 = len(ativo) - 1 - int(ativo[::-1].argmax())
        seg = L[c].iloc[i0:i1 + 1]
        pico = float(seg.quantile(0.95))
        suav = seg.rolling(PASSOS_HORA, center=True, min_periods=1).median()
        i_pleno = int((suav >= FRACAO_PLATO * pico).to_numpy().argmax())
        rampa_h = i_pleno * PASSO_MIN / 60.0
        if rampa_h < RAMPA_MIN_H:
            i_pleno, rampa_h = 0, 0.0
        linhas.append({
            "coluna": c, "t_inicio": seg.index[0], "t_pleno": seg.index[i_pleno], "t_fim": seg.index[-1],
            "duracao_dias": round(len(seg) * PASSO_MIN / 1440, 1), "pico_ref_m3h": round(pico, 2),
            "rampa_horas": round(rampa_h, 1), "tipo": "abrupto" if i_pleno == 0 else "incipiente",
            "rotulado": bool(pico >= PICO_MIN_EVENTO_M3H),
        })
    return pd.DataFrame(linhas)


def rotular(L, eventos, modo=MODO_ROTULAGEM):
    """
    Classificação Binária (padrão) ou 3 Estados:
    Se binario:
      estado 0: Operação Normal (Okay, inclui vazamentos crônicos < limiar)
      estado 1: Vazamento / Anomalia Ativa (unifica rampa incipiente e platô franco)
    Se 3estados:
      estado 2 (franco):    evento rotulado em regime pleno e vazão >= limiar detectável
      estado 1 (incipiente): evento rotulado em fase de rampa e vazão >= limiar detectável
      estado 0 (okay):       demais casos
    """
    idx = L.index
    n = len(idx)
    franco = np.zeros(n, bool)
    incip = np.zeros(n, bool)
    q_evento = np.zeros(n)
    q_cronico = np.zeros(n)
    for _, e in eventos.iterrows():
        s = L[e["coluna"]].to_numpy()
        detectavel = s >= VAZAO_MIN_DETECTAVEL_M3H
        if e["rotulado"]:
            incip |= (idx >= e["t_inicio"]) & (idx < e["t_pleno"]) & detectavel
            franco |= (idx >= e["t_pleno"]) & (idx <= e["t_fim"]) & detectavel
            q_evento += s
        else:
            q_cronico += s

    fase_3estados = np.where(franco, 2, np.where(incip, 1, 0)).astype(np.int8)
    if modo == "binario":
        estado = np.where(franco | incip, 1, 0).astype(np.int8)
    else:
        estado = fase_3estados

    positivo = estado > 0
    # grupo_evento: id de cada bloco contíguo de estado>0 (eventos sobrepostos ficam no mesmo grupo)
    bloco = (pd.Series(positivo).ne(pd.Series(positivo).shift()).cumsum()).to_numpy()
    grupo = np.where(positivo, pd.Series(bloco).rank(method="dense").to_numpy(), -1)
    if positivo.any():
        ids = np.unique(bloco[positivo])
        mapa = {b: i for i, b in enumerate(ids)}
        grupo = np.where(positivo, [mapa.get(b, -1) for b in bloco], -1)

    y = pd.DataFrame({
        "estado": estado,
        "estado_nome": pd.Series(estado, index=idx).map(NOMES_ESTADO).to_numpy(),
        "fase_3estados": fase_3estados,
        "leak_total_m3h": L.sum(axis=1).to_numpy(),
        "leak_evento_m3h": q_evento,
        "leak_cronico_m3h": q_cronico,
        "grupo_evento": grupo.astype(int),
    }, index=idx)
    return y



# 4. SPLIT POR EVENTO COM EMBARGO (para uso no treino)

def splits_por_evento(grupo_evento, pad_dias=PAD_TESTE_DIAS, embargo_dias=EMBARGO_DIAS):
    """
    Gera (id_grupo, idx_treino, idx_teste) tipo leave-one-event-out.
    Teste = bloco do evento +- pad (traz exemplos 'Okay' vizinhos); treino exclui o teste
    e um embargo dos dois lados. Ajuste scaler/imputação SOMENTE em idx_treino.
    """
    g = np.asarray(grupo_evento)
    n = len(g)
    pad = pad_dias * PASSOS_DIA
    emb = embargo_dias * PASSOS_DIA
    for gid in np.unique(g[g >= 0]):
        pos = np.where(g == gid)[0]
        ta, tb = max(0, pos[0] - pad), min(n - 1, pos[-1] + pad)
        ea, eb = max(0, ta - emb), min(n - 1, tb + emb)
        teste = np.arange(ta, tb + 1)
        treino = np.r_[0:ea, eb + 1:n]
        yield int(gid), treino, teste


# 5. AUDITORIA DE INTEGRIDADE DA MATRIZ FINAL

def auc_rank(score, y):
    r = pd.Series(np.asarray(score)).rank().to_numpy()
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def auditar_matriz(X, y, P, F):
    print("\n=== AUDITORIA DA MATRIZ FINAL ===")
    ok = True

    # (a) Alvo/identificadores fora de X
    proibidos = ("leak", "estado", "grupo", "cronico", "timestamp", "evento")
    vazados = [c for c in X.columns if any(p in c.lower() for p in proibidos)]
    if vazados:
        raise AssertionError(f"Colunas de alvo/identificação em X: {vazados}")
    print(f"[ok] X sem colunas de alvo/identificação ({X.shape[1]} atributos)")

    # (b) Alinhamento e valores válidos
    assert X.index.equals(y.index), "X e y desalinhados"
    assert np.isfinite(X.to_numpy()).all(), "X contém NaN/inf após warm-up"
    print(f"[ok] X e y alinhados; {len(X)} linhas sem NaN/inf")
    const = list(X.columns[X.std() == 0])
    if const:
        aviso(f"atributos constantes: {const}")

    # (c) Causalidade: features de t não podem mudar se o futuro for removido
    corte = int(len(P) * 0.6)
    Xc = construir_features(P.iloc[:corte], F.iloc[:corte])
    comum = X.index.intersection(Xc.index)
    a = X.loc[comum].to_numpy()
    b = Xc.loc[comum].dropna().to_numpy()
    b_idx = Xc.loc[comum].dropna().index
    a = X.loc[b_idx].to_numpy()
    if not np.allclose(a, b, rtol=1e-4, atol=1e-4, equal_nan=True):
        raise AssertionError("Teste de causalidade FALHOU: atributos dependem do futuro")
    print(f"[ok] teste de causalidade: {len(b_idx)} linhas idênticas com o futuro truncado")

    # (d) Balanço de classes
    dist = y["estado"].value_counts().sort_index()
    print("\nDistribuição dos estados:")
    for k, v in dist.items():
        print(f"  {k} {NOMES_ESTADO[k]:<32s} {v:>7d}  ({v / len(y):.2%})")
    for k in NOMES_ESTADO:
        frac = dist.get(k, 0) / len(y)
        if frac < 0.01:
            aviso(f"classe {k} ({NOMES_ESTADO[k]}) com {frac:.2%} das amostras")
        if frac > 0.90:
            aviso(f"classe {k} domina ({frac:.2%}): rótulo degenerado")
    n_grupos = int((y["grupo_evento"].unique() >= 0).sum())
    print(f"Grupos de evento p/ split: {n_grupos}")
    if n_grupos < 4:
        aviso("poucos grupos de evento: a validação terá alta variância")

    # (e) Separabilidade artificial por tempo
    yb = (y["estado"] > 0).astype(int).to_numpy()
    auc_t = auc_rank(np.arange(len(yb)), yb)
    print(f"\nAUC do índice temporal vs. (estado>0): {auc_t:.3f}")
    if not np.isnan(auc_t) and abs(auc_t - 0.5) > 0.3:
        aviso("o tempo sozinho separa demais as classes: risco de memorizar o calendário")

    # (f) Atributos mais 'suspeitos' (AUC muito alto merece checagem manual)
    aucs = {c: auc_rank(X[c].to_numpy(), yb) for c in X.columns}
    top = sorted(((abs(v - 0.5), c, v) for c, v in aucs.items() if not np.isnan(v)), reverse=True)[:5]
    print("Atributos com maior |AUC-0,5| (checar se refletem demanda/sazonalidade):")
    for _, c, v in top:
        print(f"  {c:<28s} AUC={v:.3f}")
    return ok


# MAIN
def main():
    os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)
    print("1) Carregando e validando...")
    P, F, L = carregar()
    validar_fisica(P, F)
    print(f"   {len(P)} amostras | {P.index.min()} -> {P.index.max()} | "
          f"{P.shape[1]} sensores de pressão, {F.shape[1]} de vazão")

    print("2) Construindo atributos causais...")
    X = construir_features(P, F)

    print("3) Rotulando por evento...")
    eventos = extrair_eventos(L)
    y = rotular(L, eventos)
    print(eventos.to_string(index=False))

    # Remove warm-up (janelas sem histórico completo); deve ser um prefixo contíguo
    validos = np.isfinite(X.to_numpy()).all(axis=1)
    if not validos[validos.argmax():].all():
        aviso("linhas inválidas fora do warm-up inicial (lacunas de SCADA)")
    print(f"   warm-up removido: {int((~validos).sum())} linhas "
          f"({(~validos).sum() / PASSOS_DIA:.1f} dias)")
    Xv, yv = X[validos], y[validos]
    Pv, Fv = P, F

    auditar_matriz(Xv, yv, Pv, Fv)

    print("\n4) Salvando em", DATA_PROCESSED_DIR)
    Xv.reset_index().to_csv(os.path.join(DATA_PROCESSED_DIR, "features.csv"),
                            index=False, float_format="%.5g")
    yv.reset_index().to_csv(os.path.join(DATA_PROCESSED_DIR, "targets.csv"), index=False)
    eventos.to_csv(os.path.join(DATA_PROCESSED_DIR, "eventos.csv"), index=False)

    n_splits = sum(1 for _ in splits_por_evento(yv["grupo_evento"].to_numpy()))
    print(f"Concluído. {n_splits} folds leave-one-event-out disponíveis via splits_por_evento().")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    sys.exit(main())