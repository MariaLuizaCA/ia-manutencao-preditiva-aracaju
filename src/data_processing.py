import os
import numpy as np
import pandas as pd

# 1. Definir caminhos relativos de leitura e escrita
DATA_RAW_DIR = os.path.join("data", "raw")
DATA_PROCESSED_DIR = os.path.join("data", "processed")

# Criar pasta processed se não existir
os.makedirs(DATA_PROCESSED_DIR, exist_ok=True)

path_pressures = os.path.join(DATA_RAW_DIR, "2018_SCADA_Pressures.csv")
path_flows = os.path.join(DATA_RAW_DIR, "2018_SCADA_Flows.csv")
path_leakages = os.path.join(DATA_RAW_DIR, "2018_Leakages.csv")

# 2. Carregar os arquivos
pressures = pd.read_csv(path_pressures, sep=None, engine="python")
flows = pd.read_csv(path_flows, sep=None, engine="python")
leakages = pd.read_csv(path_leakages, sep=None, engine="python")

# Limpar espaços nos cabeçalhos
pressures.columns = pressures.columns.str.strip()
flows.columns = flows.columns.str.strip()
leakages.columns = leakages.columns.str.strip()

# Identificar a coluna de tempo
time_col = [
    col
    for col in pressures.columns
    if col.lower() in ["timestamp", "time", "date", "datetime"]
][0]

pressures[time_col] = pd.to_datetime(pressures[time_col])
flows[time_col] = pd.to_datetime(flows[time_col])
leakages[time_col] = pd.to_datetime(leakages[time_col])

# Convertendo colunas de vazamento para tipo numérico
leak_columns = [col for col in leakages.columns if col != time_col]
for col in leak_columns:
    if leakages[col].dtype == "object":
        leakages[col] = leakages[col].astype(str).str.replace(",", ".")
    leakages[col] = pd.to_numeric(leakages[col], errors="coerce").fillna(0)

# 3. Consolidar os dados
df = pd.DataFrame()
df["timestamp"] = pressures[time_col]

df["pressure_raw"] = pd.to_numeric(
    pressures.iloc[:, 1].astype(str).str.replace(",", "."), errors="coerce"
)
df["flow_raw"] = pd.to_numeric(
    flows.iloc[:, 1].astype(str).str.replace(",", "."), errors="coerce"
)

# Flag binária de vazamento
df["leak_flag"] = (leakages[leak_columns].sum(axis=1) > 0).astype(int)

# 4. Adaptação para o cenário de Aracaju (Sergipe)
df["pressao_mca"] = df["pressure_raw"]
df["vazao_m3h"] = df["flow_raw"]

# Simulação do sinal de vibração RMS (mm/s)
noise = np.random.normal(0, 0.1, len(df))
df["vibracao_rmss"] = 1.0 + (df["pressao_mca"].diff().abs().fillna(0) * 0.1) + noise

# 5. Lógica dos 3 Estados (0 = Okay, 1 = Prestes a Vazar, 2 = Vazando)
df["estado"] = 0

df["vazamento_inicio"] = (df["leak_flag"] == 1) & (
    df["leak_flag"].shift(1, fill_value=0) == 0
)

janela_pre_falha = pd.Timedelta(minutes=60)

for idx in df[df["vazamento_inicio"]].index:
    tempo_inicio = df.loc[idx, "timestamp"]
    tempo_limite_inferior = tempo_inicio - janela_pre_falha

    mascara_pre_falha = (df["timestamp"] >= tempo_limite_inferior) & (
        df["timestamp"] < tempo_inicio
    )
    df.loc[mascara_pre_falha, "estado"] = 1

df.loc[df["leak_flag"] == 1, "estado"] = 2

# Limpar coluna auxiliar
df.drop(columns=["vazamento_inicio"], inplace=True)

# 6. Salvar dataset processado na pasta data/processed/
output_path = os.path.join(DATA_PROCESSED_DIR, "dataset_aracaju_3estados.csv")
df.to_csv(output_path, index=False)

print("Processamento concluído com sucesso!")
print(f"Arquivo gerado em: {output_path}\n")
print("Distribuição dos Estados:")
print(
    df["estado"].value_counts().rename({0: "Okay", 1: "Prestes a Vazar", 2: "Vazando"})
)