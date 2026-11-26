# Comparativo de Modelos — Detecção de Vazamentos (Ponto 3)

Este documento apresenta o benchmark padronizado implementado na branch `feature/comparacao-modelos` (`src/compare_models.py`), comparando o modelo atual (baseline e versões melhoradas dos Pontos 1 e 2) com outras famílias de aprendizado de máquina sob exatamente o mesmo protocolo **Leave-One-Event-Out (LOEO) com embargo temporal de 14 dias**, `StandardScaler` ajustado estritamente no treino e avaliação integral na resolução de 5 minutos.

---

## Tabela Comparativa Geral (Média nos 5 Folds LOEO)

Fonte: `data/processed/comparativo_modelos.csv` (detalhes por fold em `data/processed/comparativo_modelos_folds.csv` e visualização em `data/processed/comparativo_modelos.png`).

| Pos. | Modelo | Família | Feat. | ROC-AUC | PR-AUC | Precisão (τ=0.5) | Recall (τ=0.5) | F1 (k=1) | F1 (k=3) | FA/Sem (k=3) | Latência Mediana | Tempo |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | **`SVC_RBF_Otimizado`** | SVM (Ponto 2) | 37 | **0.865** | 0.940 | 0.918 | 0.781 | 0.824 | 0.811 | 394.0 | 0.17h | 16.3s |
| **2** | **`SVC_Linear_Otimizado`** | SVM (Ponto 2) | 37 | 0.859 | 0.944 | **0.919** | 0.783 | 0.823 | 0.816 | 396.0 | 0.17h | 4.4s |
| **3** | **`LogisticRegression_Invariante`** | Linear (Ponto 1) | 37 | 0.859 | **0.946** | 0.901 | 0.800 | 0.824 | 0.820 | 500.3 | 0.17h | **2.2s** |
| 4 | `ExtraTrees` | Árvores (Bagging) | 37 | 0.835 | 0.907 | 0.909 | 0.750 | 0.808 | 0.799 | 392.8 | 0.17h | 18.5s |
| 5 | `MLP_NeuralNet` | Rede Neural | 37 | 0.806 | 0.894 | 0.878 | **0.849** | **0.852** | **0.844** | 622.1 | 3.17h | 92.5s |
| 6 | `HistGradientBoosting` | Gradient Boosting | 37 | 0.805 | 0.900 | 0.879 | 0.723 | 0.770 | 0.766 | 571.2 | 0.17h | 71.8s |
| 7 | `RandomForest` | Árvores (Bagging) | 37 | 0.802 | 0.891 | 0.869 | 0.803 | 0.813 | 0.810 | 683.2 | 0.17h | 38.1s |
| 8 | `SVC_Sigmoid_Melhor` | SVM (Ponto 2) | 37 | 0.797 | 0.891 | 0.907 | 0.649 | 0.743 | 0.733 | **371.6** | 0.17h | 10.1s |
| 9 | `LogisticRegression_Baseline56` | Linear (Baseline) | 56 | 0.528 | 0.743 | 0.779 | 0.543 | 0.618 | 0.592 | 844.6 | 0.17h | 28.7s |

---

## Principais Conclusões

1. **Impacto dominante da engenharia de atributos anti-memorização:**
   - Todos os 8 modelos treinados sobre os **37 atributos físicos invariantes à localização** superaram amplamente o baseline com nós individuais (`ROC-AUC 0.797–0.865` vs. `0.528`), confirmando que eliminar a memorização de tubulações foi o fator decisivo de generalização.
2. **Melhor desempenho global e operacional (`SVC_RBF_Otimizado` e `SVC_Linear_Otimizado`):**
   - O **`SVC(kernel='rbf', C=1.0, gamma=0.01)`** liderou em **ROC-AUC (`0.865`)** com alta precisão (`0.918`) e redução de **53.3%** nos falsos alarmes/semana com persistência `k=3` (`394.0` vs. `844.6` no baseline).
   - O **`SVC(kernel='linear', C=0.1)`** entregou desempenho praticamente idêntico (`ROC-AUC 0.859`, maior Precisão `0.919`, `396.0 FA/sem`) sendo quase **4× mais rápido** (`4.4s` vs. `16.3s`).
3. **Melhor interpretabilidade e PR-AUC (`LogisticRegression_Invariante`):**
   - A Regressão Logística com regularização forte (`C=0.01`) empatou no 2º lugar em ROC-AUC (`0.859`), liderou em **PR-AUC (`0.946`)** e tempo de execução (`2.2s`), mantendo interpretabilidade direta via coeficientes e *Odds Ratios* (`statsmodels`).
4. **Por que modelos de margem/lineares superaram árvores e MLP em ROC-AUC:**
   - Com apenas 5 blocos de eventos distintos na validação LOEO, modelos de maior capacidade não linear (`RandomForest`, `HistGradientBoosting`, `MLP`) tendem a ajustar peculiaridades dos eventos do treino, gerando mais falsos alarmes em regimes normais novos (`571–683 FA/sem`).
   - Entre os ensembles de árvores, **`ExtraTrees`** (`ROC-AUC 0.835`, `392.8 FA/sem`) generalizou melhor que `RandomForest` (`0.802`) e `HistGradientBoosting` (`0.805`) devido à maior aleatorização dos cortes.
   - O **`MLP_NeuralNet`** obteve o maior Recall (`0.849`) e F1 (`0.844` com `k=3`), mas ao custo de maior latência mediana (`3.17h` vs. `0.17h`) e mais falsos alarmes (`622.1/sem`).

---

## Como Reproduzir

```bash
python -m py_compile src/data_processing.py src/evaluation.py src/train_logistic.py src/train_svm.py src/compare_models.py
python src/compare_models.py
```
