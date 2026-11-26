# Documentação de Melhorias do Modelo (Pontos 1 e 2)

Este documento registra as melhorias implementadas e validadas sobre o pipeline de detecção binária de vazamentos (BattLeDIM 2018 / calibração Aracaju-SE) na branch `feature/pos-processamento-persistencia`, preservando integralmente a causalidade temporal e o protocolo de validação **Leave-One-Event-Out (LOEO) com embargo de 14 dias**.

---

## Resumo Executivo dos Ganhos

| Etapa / Modelo | Atributos | ROC-AUC | PR-AUC | Precisão (τ=0.5) | Recall (τ=0.5) | F1 (τ=0.5) | Falsos Alarmes/Sem |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Anterior (Logística `C=1.0`, com nós individuais) | 56 | 0.528 | 0.743 | 0.779 | 0.543 | 0.618 | 906.8 |
| **Melhoria 1 — Logística Anti-Memorização (`C=0.01`, invariantes)** | **37** | **0.859** | **0.946** | **0.901** | **0.800** | **0.824** | **539.1** |
| **Melhoria 2 — `SVC(kernel='rbf', C=1.0, gamma=0.01)` (invariantes)** | **37** | **0.865** | **0.940** | **0.918** | **0.781** | **0.824** | **428.4** |

- **Ganho acumulado em ROC-AUC:** `+0.337` (`0.528 → 0.865`).
- **Ganho acumulado em Precisão (τ=0.5):** `+0.139` (`0.779 → 0.918`).
- **Redução de Falsos Alarmes/Semana (k=1):** `-52.8%` (`906.8 → 428.4` alertas/semana em regime normal).

---

## Melhoria 1 — Remoção da Memorização de Tubulações (Overfitting Espacial)

### Diagnóstico do Problema
Na versão anterior, a matriz de entrada (`features.csv`) expunha **33 resíduos individuais de nós de pressão** (`res_P_n1` … `res_P_n769`) e **8 séries de vazão por tubulação específica** (`Q_p227`, `Q_p235`). Como cada vazamento no conjunto de treino ocorre em um trecho específico da rede, o modelo atribuía pesos elevados aos nós onde houve eventos passados e falhava ao generalizar para vazamentos em regiões inéditas no fold de teste (chegando a ROC-AUC de `0.450` e `0.457` nos folds 4 e 5).

### Alterações Implementadas
1. **Engenharia de atributos espaciais invariantes à localização (`src/data_processing.py`):**
   - Mantida 100% da causalidade (confirmada pelo teste de truncamento futuro em `auditar_matriz`: 60.758 linhas idênticas e 0 `NaN`/`inf` após warm-up).
   - Adicionadas estatísticas de distribuição espacial independentes da identidade do nó:
     - Pressão: `res_p_mediana`, `res_p_p10`, `res_p_p90`, `res_p_iqr`, `res_p_amplitude`, `res_p_assimetria_inf` (`min - mediana`), `res_p_frac_neg_05`, `res_p_frac_neg_10`, `dp1h_disp`, `dp1h_assimetria_inf`, `res_p_media_z`, `res_p_min_z`.
     - Vazão e acoplamento hidráulico: `res_q_total`, `res_q_media`, `res_q_max`, `res_q_total_z`, `dq1h_total`, `qmin24h_total`, `qmin24h_delta7d_total`, `qmin24h_delta7d_max`, `concordancia_res_pq`, `indice_vazamento_pq`.
2. **Estudo de ablação controlada e regularização (`src/train_logistic.py` e `src/evaluation.py`):**
   - Criada filtragem explícita de sensores individuais (`PREFIXOS_SENSORES_INDIVIDUAIS`) para comparar diretamente cenários **com** vs. **sem** identificação de tubulações/nós e variar a regularização L2 (`C ∈ {0.01, 0.1, 1.0, 10.0}`).

### Resultados da Ablação (Regressão Logística — LOEO 14d)

Fonte: `data/processed/comparativo_ablacao_logistica.csv`

| Cenário | Nós Individuais? | Nº Features | `C` | ROC-AUC | PR-AUC | Precisão | Recall | F1 | FA/Sem |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `invariantes_expandidas_C0.01` | Não | 37 | 0.01 | **0.859** | **0.946** | **0.901** | **0.800** | **0.824** | **539.1** |
| `invariantes_expandidas_C0.1` | Não | 37 | 0.10 | 0.845 | 0.927 | 0.893 | 0.797 | 0.820 | 579.3 |
| `invariantes_expandidas_C1.0` | Não | 37 | 1.00 | 0.830 | 0.913 | 0.891 | 0.795 | 0.819 | 587.0 |
| `invariantes_expandidas_C10.0` | Não | 37 | 10.0 | 0.827 | 0.910 | 0.890 | 0.794 | 0.819 | 589.6 |
| `baseline_com_nos` | Sim | 56 | 1.00 | 0.528 | 0.743 | 0.779 | 0.543 | 0.618 | 906.8 |
| `invariantes_originais` | Não | 15 | 1.00 | 0.505 | 0.738 | 0.725 | 0.386 | 0.496 | 768.4 |

**Conclusão do Ponto 1:** Remover os sensores individuais *sem* repor agregados hidráulicos de vazão e quantis espaciais (`invariantes_originais`) não é suficiente (`ROC-AUC = 0.505`), mas substituí-los pelos 37 atributos físicos invariantes + regularização mais forte (`C=0.01`) elevou o ROC-AUC médio em **+0.331** e corrigiu os folds críticos (Fold 4: `0.450 → 0.977`; Fold 5: `0.457 → 0.912`).

---

## Melhoria 2 — Ajuste de SVM (`SVC`): Kernels (`rbf`, `sigmoid`, `linear`) e Hiperparâmetros

### Alterações Implementadas
1. **Módulo compartilhado de avaliação (`src/evaluation.py`):**
   - Centraliza leitura de dados, seleção de conjuntos de atributos, splits LOEO com embargo de 14 dias, métricas operacionais, latência e grade de persistência temporal, garantindo comparação justa entre modelos e evitando duplicação de código.
2. **Varredura sistemática do `SVC` (`src/train_svm.py`):**
   - Avaliadas **23 configurações** sobre os 37 atributos invariantes (`rbf`, `sigmoid` e `linear`, variando `C ∈ {0.1, 1.0, 10.0}`, `gamma ∈ {"scale", 0.01, 0.1}` e `coef0 ∈ {-1.0, 0.0, 1.0}` para `sigmoid`), com `StandardScaler` ajustado estritamente no treino e `class_weight="balanced"`.
   - **Viabilidade computacional sem viés de teste:** Aplicada subamostragem temporal regular apenas no conjunto de treino (`SVM_STRIDE_TREINO=24`, 1 amostra a cada 2h, ~3.0k–3.6k pontos/fold), mantendo **100% do conjunto de teste em resolução original de 5 minutos**.
   - **Checagem anti-memorização no `SVC`:** Reavaliados os melhores `rbf` e `sigmoid` também no conjunto com nós individuais (`baseline_com_nos`).

### Melhor Configuração por Kernel (LOEO 14d — Atributos Invariantes)

Fonte: `data/processed/relatorio_svm_experimentos.csv`

| Kernel | `C` | `gamma` | `coef0` | ROC-AUC | PR-AUC | Precisão | Recall | F1 | FA/Sem | Tempo (5 folds) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`rbf`** | **1.0** | **0.01** | **0.0** | **0.865** | **0.940** | **0.918** | **0.781** | **0.824** | **428.4** | **15.8s** |
| `linear` | 0.1 | `scale` | 0.0 | 0.859 | 0.944 | 0.919 | 0.783 | 0.823 | 420.8 | 4.0s |
| `sigmoid` | 0.1 | 0.01 | 0.0 | 0.797 | 0.891 | 0.907 | 0.649 | 0.743 | 394.1 | 9.9s |

### Confirmação Anti-Memorização no `SVC`

| Modelo `SVC` | Com Nós Individuais (`56 feat`) | Sem Nós Individuais (`37 invariantes`) | Ganho em ROC-AUC |
| :--- | :---: | :---: | :---: |
| `rbf (C=1.0, gamma=0.01)` | ROC-AUC `0.759` \| F1 `0.727` \| FA/sem `472.1` | **ROC-AUC `0.865` \| F1 `0.824` \| FA/sem `428.4`** | **+0.106** |
| `sigmoid (C=0.1, gamma=0.01)` | ROC-AUC `0.635` \| F1 `0.659` \| FA/sem `787.6` | **ROC-AUC `0.797` \| F1 `0.743` \| FA/sem `394.1`** | **+0.162** |

### Análise Técnica dos Kernels
- **`rbf` (`C=1.0, gamma=0.01`):** Obteve o melhor ROC-AUC (`0.865`) e excelente equilíbrio entre precisão (`0.918`) e redução de falsos alarmes (`428.4/sem`, caindo ainda mais com persistência `k=3`). Um `gamma` menor (`0.01`) suaviza a fronteira radial e evita overfitting local nos eventos de treino.
- **`linear` (`C=0.1`):** Desempenho praticamente equivalente ao `rbf` (`ROC-AUC = 0.859`, `PR-AUC = 0.944`, `FA/sem = 420.8`) e 4× mais rápido; confirma que os atributos físicos invariantes tornaram o problema fortemente separável. Note que `C=10.0` degradou o `linear` (`ROC-AUC = 0.587`), reforçando a importância da regularização.
- **`sigmoid`:** Apresentou a maior instabilidade paramétrica (`ROC-AUC` entre `0.557` e `0.797`). Com `gamma` alto (`0.1`) ou `C` elevado (`10.0`), a função hiperbólica satura e perde poder discriminativo; apenas com regularização forte (`C=0.1`) e `gamma=0.01` atingiu resultado razoável (`0.797`), ainda abaixo de `rbf` e `linear`.

---

## Como Reproduzir

```bash
python -m py_compile src/data_processing.py src/evaluation.py src/train_logistic.py src/train_svm.py
python src/data_processing.py
python src/train_logistic.py
python src/train_svm.py
```

Arquivos gerados em `data/processed/`:
- `comparativo_ablacao_logistica.csv`
- `relatorio_regressao_logistica.csv`
- `comparativo_persistencia.csv`
- `relatorio_svm_experimentos.csv`
- `relatorio_svm_melhor_folds.csv`
- `comparativo_persistencia_svm.csv`
