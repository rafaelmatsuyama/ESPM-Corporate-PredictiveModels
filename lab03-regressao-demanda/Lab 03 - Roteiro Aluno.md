# Lab 03 - Previsão de Demanda B2B com Regressão e Auditoria de Resíduos

* **Curso / Disciplina:** MBA em Inteligência de Dados Aplicada aos Negócios — Modelos Preditivos para a Tomada de Decisão
* **Ambiente / Plataforma:** Google Colab (Parte 1 guiada + Parte 2 em *Breakout Rooms* no Zoom)
* **Linguagem / Stack:** Python 3, `pandas`, `scikit-learn`, `matplotlib`
* **Duração:** 65 min (25 min Parte 1 guiada + 40 min Parte 2 em grupos)

---

## 🎯 Objetivo do Lab

Construir, comparar e auditar modelos de **Regressão** para prever a variável contínua `demanda_prox_mes` (volume futuro de doses por pedido B2B), saindo de um baseline ingênuo até a avaliação financeira de resíduos por canal.

Ao concluir este laboratório, o grupo será capaz de:
1. Preparar variáveis numéricas e categóricas (*One-Hot Encoding*) para modelagem preditiva sem vazar dados.
2. Comparar um **Baseline (`DummyRegressor`)** contra **Regressão Linear Múltipla**, **Ridge (`StandardScaler`)** e **Árvore de Regressão**.
3. Avaliar o impacto real do **Split Temporal** (últimos 3 meses como teste) frente ao **Split Aleatório (80/20)**.
4. Auditar **MAE, RMSE e R²** e traduzir os erros residuais por `canal` em risco financeiro de ruptura ou excesso de estoque.

---

## 📋 Pré-requisitos & Materiais

* Base saneada `msd_pedidos_limpo.csv` (carregada automaticamente via GitHub na Célula 1 do notebook).
* Notebook do laboratório: `Lab 03 - Colab Notebook.ipynb`.

---

## 🚀 Passo a Passo Guiado

### Parte 1 (Guiada em Plenária — 25 min)

#### Passo 1: Carga da Base e Engenharia de Atributos
Execute a Célula 1 no Google Colab para carregar `msd_pedidos_limpo.csv` diretamente do GitHub e gerar as *features* do Lab 02 (`dias_desde_ultimo_pedido`, `is_campanha_vacinal`, `valor_por_dose`).

```python
from pathlib import Path
import pandas as pd

CSV_PATH = Path("../lab02-feature-engineering/msd_pedidos_limpo.csv")
RAW_URL = "https://raw.githubusercontent.com/rafaelmatsuyama/ESPM-Corporate-PredictiveModels/main/lab02-feature-engineering/msd_pedidos_limpo.csv"

df = pd.read_csv(CSV_PATH if CSV_PATH.exists() else RAW_URL, parse_dates=["data_pedido"])
df = df.sort_values(["cliente_id", "data_pedido"]).reset_index(drop=True)
```

#### Passo 2: One-Hot Encoding e Split Aleatório (80/20)
Transforme as colunas categóricas (`canal`, `regiao`, `categoria_produto`) em indicadores binários (`0/1`) com `pd.get_dummies(..., drop_first=True)` e separe `X` e `y = df["demanda_prox_mes"]` (sem `stratify`, pois o alvo é contínuo).

#### Passo 3: Baseline vs. Regressão Linear Múltipla
Treine o `DummyRegressor(strategy="mean")` e o `LinearRegression()`, comparando `MAE`, `RMSE` e `R²` no conjunto de teste. Inspecione os maiores coeficientes da Regressão Linear e observe o efeito de escala e multicolinearidade (ex.: `desconto_pct` vs. `valor_por_dose`).

---

### Parte 2 (*Breakout Rooms* em Grupos — 40 min)

#### Passo 4: Split Temporal Real (Últimos 3 Meses)
Ordene o dataset por `data_pedido` e separe os pedidos a partir de `2026-09-01` (`~15%` finais) como conjunto de teste futuro, simulando produção sem mistura temporal.

#### Passo 5: Comparação Multi-Modelos (`Linear`, `Ridge`, `DecisionTreeRegressor`)
No Split Temporal, treine e compare na mesma tabela:
1. `DummyRegressor(strategy="mean")` (Baseline)
2. `LinearRegression()`
3. `Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=10.0))])`
4. `DecisionTreeRegressor(max_depth=4, random_state=42)`

Compare também os pesos padronizados do `Ridge` para descobrir qual é o verdadeiro driver de demanda quando todas as *features* estão na mesma escala.

#### Passo 6: Auditoria de Resíduos & Custo por Canal
Calcule o erro absoluto médio (`MAE`) e o erro máximo por `canal` (`Clínica Veterinária`, `Pet Shop`, `Hospital Veterinário`, `Distribuidor Agro`), plote `Real vs. Previsto` e responda às perguntas executivas do notebook para o Debriefing.

---

## 🧪 Validação & Critérios de Aceite

Execute a célula final de verificação no notebook:

```python
assert mae_linear < mae_baseline, "Regressão Linear não superou o Baseline!"
assert r2_linear > 0.85, "R² abaixo do esperado para a série de demanda!"
assert len(X_tr) > len(X_te) and len(X_te) > 200, "Split Temporal inconsistente!"
assert "Distribuidor Agro" in canal_metrics.index, "Auditoria por canal incompleta!"
print("Lab 03 validado com sucesso! Prepare os achados do grupo para o Debriefing.")
```

---

## 🧹 Cleanup

* Salve uma cópia do notebook preenchido no Google Drive do grupo para consulta nos Sprints de janeiro.
* Caso esteja executando localmente em repositório clonado, inicie na pasta do lab (`cd lab03-regressao-demanda`) e retorne à pasta raiz ao concluir:

```bash
cd ..
```

---

## 💡 Desafios Complementares

1. **Custo Financeiro do Erro:** Multiplique `erro_abs * valor_por_dose` por pedido no teste temporal e descubra em qual canal o prejuízo potencial em reais (`R$`) é maior.
2. **Penalidade Assimétrica:** Calcule separadamente quantos pedidos tiveram **erro para menos (risco de ruptura)** vs. **erro para mais (excesso de estoque)** no `Distribuidor Agro`.
