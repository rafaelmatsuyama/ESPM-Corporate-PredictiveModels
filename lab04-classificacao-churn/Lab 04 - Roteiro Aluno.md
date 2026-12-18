# Lab 04 - Propensão a Churn B2B com Classificação, ROC-AUC e Threshold por ROI

* **Curso / Disciplina:** MBA em Inteligência de Dados Aplicada aos Negócios — Modelos Preditivos para a Tomada de Decisão
* **Ambiente / Plataforma:** Google Colab (Parte 1 guiada + Parte 2 em *Breakout Rooms* no Zoom)
* **Linguagem / Stack:** Python 3, `pandas`, `numpy`, `scikit-learn`, `matplotlib`
* **Duração:** 60 min (25 min Parte 1 guiada + 35 min Parte 2 em grupos)

---

## 🎯 Objetivo do Lab

Construir, comparar e calibrar modelos de **Classificação** para prever o risco binário `churn_90d` (probabilidade de uma conta B2B cancelar/parar de comprar em 90 dias), superando o **Paradoxo da Acurácia** e otimizando o **ponto de corte (*threshold*)** pelo retorno financeiro líquido.

Ao concluir este laboratório, o grupo será capaz de:
1. Remover variáveis de **vazamento temporal (*Data Leakage*)** antes de treinar um classificador (`demanda_prox_mes`).
2. Diagnosticar o **Paradoxo da Acurácia** comparando um `DummyClassifier` contra `LogisticRegression`.
3. Comparar **Regressão Logística**, **Logística com `class_weight="balanced"`**, **KNN (`StandardScaler`)** e **Árvore de Decisão** via `Precision`, `Recall`, `F1-Score` e `ROC-AUC` em **Split Temporal**.
4. Calibrar o **Threshold de decisão** (`0.10` a `0.70`) para maximizar o lucro líquido da operação comercial diante de custos assimétricos.

---

## 📋 Pré-requisitos & Materiais

* Base saneada `msd_pedidos_limpo.csv` (carregada automaticamente via GitHub na Célula 1 do notebook).
* Notebook do laboratório: `Lab 04 - Colab Notebook.ipynb`.

---

## 🚀 Passo a Passo Guiado

### Parte 1 (Guiada em Plenária — 25 min)

#### Passo 1: Carga da Base, Features do Lab 02 e Auditoria de Leakage
Execute a Célula 1 no Google Colab para carregar `msd_pedidos_limpo.csv`, recalcular `dias_desde_ultimo_pedido`, `is_campanha_vacinal` e `valor_por_dose` e verificar a taxa real de `churn_90d` (`~11%` na base completa).

#### Passo 2: One-Hot Encoding (Sem Leakage) e Split Temporal
Transforme `canal`, `regiao` e `categoria_produto` com `pd.get_dummies(..., drop_first=True)`, garantindo explicitamente que `demanda_prox_mes` (dado futuro) fique fora de `X_t`, e separe os pedidos a partir de `2026-09-01` para o teste temporal.

#### Passo 3: Paradoxo da Acurácia e Regressão Logística
Compare `DummyClassifier(strategy="most_frequent")` contra `Pipeline([StandardScaler(), LogisticRegression()])`, observando a Matriz de Confusão e os principais coeficientes padronizados de risco (`reclamacoes_90d` vs. `desconto_pct`).

---

### Parte 2 (*Breakout Rooms* em Grupos — 35 min)

#### Passo 4: Comparação Multi-Modelos & Curvas ROC
No mesmo corte temporal, treine e compare na tabela e no gráfico ROC:
1. `DummyClassifier(strategy="most_frequent")`
2. `LogisticRegression` (padronizada)
3. `LogisticRegression(class_weight="balanced")`
4. `KNeighborsClassifier(n_neighbors=11)` (padronizado)
5. `DecisionTreeClassifier(max_depth=4, random_state=42)`

#### Passo 5: Otimização de Threshold por ROI Líquido
Simule pontos de corte de `0.10` a `0.70` sobre os scores da Regressão Logística considerando:
* Custo da ação comercial por alerta emitido (`VP + FP`): **R$ 350**
* Valor esperado recuperado por acerto real (`VP` com 50% de sucesso sobre conta de R$ 6.000): **R$ 3.000**

Identifique o ponto de corte que maximiza o retorno líquido e compare com o corte padrão `0.50`.

---

## 🧪 Validação & Critérios de Aceite

Execute a Célula 6 de validação automática no notebook:

```python
assert rec_dummy == 0.0, "Baseline majoritário deveria ter Recall 0!"
assert auc_log > 0.65, "ROC-AUC da Regressão Logística abaixo do esperado!"
assert rec_bal > 0.50, "Logística Balanced não ampliou o Recall conforme esperado!"
assert melhor_row["Retorno Líquido (R$)"] > padrao_row["Retorno Líquido (R$)"], "Corte otimizado deveria superar o corte padrão 0.50!"
```

---

## 🧹 Cleanup

* Salve uma cópia do notebook preenchido no Google Drive do grupo para consulta nos Sprints de janeiro.
* Caso esteja executando localmente em repositório clonado, inicie na pasta do lab (`cd lab04-classificacao-churn`) e retorne à pasta raiz ao concluir:

```bash
cd ..
```

---

## 💡 Desafios Complementares

1. **Sensibilidade Financeira:** Altere `CUSTO_ACAO` para `R$ 800` e observe para onde o threshold ótimo se desloca (por que o corte sobe quando abordar fica mais caro?).
2. **Viés de Seleção na Prática:** Filtre apenas o canal `Distribuidor Agro` e avalie quantos alertas o modelo gera quando a amostra é pequena.
