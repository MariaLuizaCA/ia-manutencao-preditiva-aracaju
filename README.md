# Sistema Inteligente de Detecção Precoce de Anomalias e Rompimentos em Adutoras (Cenário: Aracaju/SE)

Este repositório contém o projeto de Inteligência Artificial voltado à **manutenção preditiva e detecção de anomalias hidráulicas** no sistema de abastecimento de água potável operado na Grande Aracaju (Sergipe).

---

## 📌 Contexto e Problema
O abastecimento de água na região metropolitana de Aracaju depende criticamente de adutoras e sistemas de bombeamento (ex.: Adutoras do São Francisco, Agreste e Socorro). Desabastecimentos frequentes decorrentes do rompimento de adutoras e vazamentos críticos na rede de distribuição geram impacto social e operacional significativo.

---

## 💡 Solução Proposta
Desenvolvimento de um sistema preditivo baseado em Aprendizado de Máquina para a **identificação precoce de anomalias** através da correlação contínua de sinais telemetrados:
* **Pressão Hidráulica (MCA)**
* **Vazão ($m^3/h$)**
* **Vibração em Estações de Bombeamento (RMS - $mm/s$)**

---

## 🚦 Classificação Multiclasse (3 Estados)
Ao contrário do padrão binário tradicional (*Normal* vs *Vazamento*), o modelo reclassifica o comportamento operacional em 3 estados distintos:

1. **`0 - Okay`**: Operação estável dentro dos parâmetros normais.
2. **`1 - Prestes a Vazar`**: Alerta precoce ativado em uma janela retroativa antes do rompimento, identificando assinaturas de transientes hidráulicos e instabilidades.
3. **`2 - Vazando`**: Evento de rupturas ou vazamentos ativos no sistema.

---

## 🛠️ Base de Dados Utilizada
O projeto utiliza a base adaptada do **BattLeDIM 2020 (Battle of Leakage Detection and Isolation Methods)**:
* `2018_SCADA_Pressures.csv` (Telemetria de Pressão)
* `2018_SCADA_Flows.csv` (Telemetria de Vazão)
* `2018_Leakages.csv` (Gabarito Histórico de Vazamentos)

Os dados passam por um pipeline de tratamento e reescalonamento para simular o comportamento topográfico e operacional das zonas de pressão e adutoras de Aracaju.

---

## 🚀 Como Executar o Projeto

1. **Clonar o repositório:**
   ```bash
   git clone [https://github.com/SEU-USUARIO/nome-do-repositorio.git](https://github.com/SEU-USUARIO/nome-do-repositorio.git)
   cd nome-do-repositorio
   ```

2. **Criar e ativar o ambiente virtual:**
   ```bash
   python -m venv venv
   # No Windows:
   .\venv\Scripts\activate
   ```

3. **Instalar as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Executar o script de tratamento de dados:**
   Coloque os arquivos do BattLeDIM na pasta `data/raw/` e execute:
   ```bash
   python src/data_processing.py
   ```

5. **Executar treinamento, ablação anti-memorização e experimentos de SVM (`SVC`):**
   ```bash
   python src/train_logistic.py
   python src/train_svm.py
   ```

6. **Executar o benchmark comparativo entre modelos (branch `feature/comparacao-modelos`):**
   ```bash
   python src/compare_models.py
   ```

   Os resultados detalhados estão documentados em [`docs/MELHORIAS_MODELO.md`](docs/MELHORIAS_MODELO.md) (Pontos 1 e 2) e [`docs/COMPARATIVO_MODELOS.md`](docs/COMPARATIVO_MODELOS.md) (Ponto 3).