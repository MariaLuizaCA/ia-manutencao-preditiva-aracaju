import pandas as pd
import requests
import time
import random
from datetime import datetime, timezone

N8N_WEBHOOK_URL = "https://luizcouto04.app.n8n.cloud/webhook/dados-aracaju"

# um sensor de pressao do BattLeDIM por bairro (atribuicao nossa, so pra simular)
sensor_do_bairro = {
    "Jabotiana": "n1",
    "Atalaia": "n4",
    "13 de Julho": "n31",
    "Augusto Franco": "n54",
    "Farolândia": "n105",
    "Siqueira Campos": "n114",
    "Coroa do Meio": "n163",
    "Inácio Barbosa": "n188",
    "Grageru": "n215",
    "Jardins": "n229",
    "Centro": "n288",
    "São José": "n296",
    "Getúlio Vargas": "n332",
    "Salgado Filho": "n342",
    "Suíssa": "n410",
    "Luzia": "n415",
    "São Conrado": "n429",
    "Santa Maria": "n458",
    "Aeroporto": "n469",
    "Olaria": "n495",
    "Industrial": "n506",
    "Santos Dumont": "n516",
    "Soledade": "n519",
    "Capucho": "n549",
    "Lamarão": "n613",
    "América": "n636",
    "Santo Antônio": "n644",
    "Ponto Novo": "n679",
    "Bugio": "n722",
    "Cidade Nova": "n726",
    "Dezoito do Forte": "n740",
    "Pereira Lobo": "n752",
    "Cirurgia": "n769",
}
bairros = list(sensor_do_bairro)
N_CRITICOS = 6

# saida do data_processing.py. a coluna fase_3estados (0/1/2) existe nos dois modos, binario ou 3estados
alvos = pd.read_csv("data/processed/targets.csv", parse_dates=["timestamp"]).set_index("timestamp")

# pressao e vazao em mca e m3/h, direto dos brutos (as features sao residuos, nao o valor)
P = pd.read_csv("data/raw/2018_SCADA_Pressures.csv", sep=";", decimal=",", parse_dates=["Timestamp"]).set_index("Timestamp")
F = pd.read_csv("data/raw/2018_SCADA_Flows.csv", sep=";", decimal=",", parse_dates=["Timestamp"]).set_index("Timestamp")

dados = alvos[["fase_3estados"]].join(P[list(sensor_do_bairro.values())]).join(F[["p227"]]).dropna()

# o site so mostra estado 0 e 2
normais = dados[dados["fase_3estados"] == 0]
criticos = dados[dados["fase_3estados"] == 2]

# cada bairro sorteia um instante proprio, entao a leitura de um nao depende da do outro
em_vazamento = random.sample(bairros, N_CRITICOS)

print("Iniciando simulacao...")
print("destino:", N8N_WEBHOOK_URL)

for bairro in bairros:
    if bairro in em_vazamento:
        row = criticos.sample(1).iloc[0]
    else:
        row = normais.sample(1).iloc[0]

    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "bairro": bairro,
        "pressao_mca": round(float(row[sensor_do_bairro[bairro]]), 2),
        "vazao_m3h": round(float(row["p227"]), 2),
        "estado": str(int(row["fase_3estados"])),
    }

    try:
        r = requests.post(N8N_WEBHOOK_URL, json=payload)
        print(r.status_code, bairro, "| estado", payload["estado"], "| pressao", payload["pressao_mca"])
        if r.status_code != 200:
            print("n8n nao aceitou o envio:", r.text[:200])
            break
    except Exception as e:
        print("erro ao enviar:", e)
        break

    time.sleep(0.5)