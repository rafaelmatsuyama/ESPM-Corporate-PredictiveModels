# Lab 01 - Diagnóstico e Saneamento de Dados (EDA)

* **Curso / Disciplina:** MBA em Inteligência de Dados Aplicada aos Negócios — Modelos Preditivos para a Tomada de Decisão
* **Ambiente / Plataforma:** Google Colab
* **Linguagem / Stack:** Python 3, `pandas`, `numpy`
* **Duração:** 40 min

---

## 🎯 Objetivo do Lab

Auditar uma base histórica de pedidos B2B da indústria de saúde animal antes de qualquer modelagem preditiva, evitando o efeito *Garbage In, Garbage Out*.

Ao concluir este laboratório, você será capaz de:
1. Inspecionar schema, tipos de dados e volume de registros em `pandas`.
2. Identificar e tratar valores nulos, duplicatas de integração ERP e inconsistências categóricas.
3. Diferenciar **erros de sistema** (`qtd_doses <= 0` ou absurdos) de **outliers legítimos de negócio** (grandes distribuidores).
4. Detectar colunas com **Data Leakage** (vazamento de informação futura) que destruiriam a generalização do modelo.

---

## 📋 Pré-requisitos & Materiais

* Conta Google ativa para acesso ao **Google Colab** (`colab.research.google.com`).
* Notebook do laboratório: `Lab 01 - Colab Notebook.ipynb` (com gerador determinístico da base `msd_pedidos_b2b.csv` embutido na célula de setup).

---

## 🚀 Passo a Passo Guiado

### Passo 1: Setup e Geração/Carga da Base
Abra o `Lab 01 - Colab Notebook.ipynb` no Google Colab, salve uma cópia no seu Google Drive (`Arquivo > Salvar uma cópia no Drive` ou `File > Save a copy in Drive`) e execute a **Célula 1** para gerar `msd_pedidos_b2b.csv` e carregar o `DataFrame`.

```python
import pandas as pd

df = pd.read_csv("msd_pedidos_b2b.csv")
print(f"Linhas: {df.shape[0]} | Colunas: {df.shape[1]}")
df.head()
```

### Passo 2: Auditoria de Schema, Nulos e Duplicatas
Verifique tipos, valores ausentes e linhas duplicadas por `pedido_id`:

```python
df.info()
print("\nNulos por coluna:\n", df.isna().sum())
print("\nDuplicatas exatas:", df.duplicated().sum())
print("Duplicatas por pedido_id:", df.duplicated(subset=["pedido_id"]).sum())
```

### Passo 3: Saneamento de Duplicatas, Texto e Nulos
1. Remova duplicatas preservando o primeiro registro de cada `pedido_id`.
2. Padronize a coluna `canal` para os 4 valores oficiais (`Clínica Veterinária`, `Pet Shop`, `Hospital Veterinário`, `Distribuidor Agro`).
3. Trate os nulos de `regiao` (`"Não Informado"`) e `desconto_pct` (mediana por `canal`).

### Passo 4: Análise de Outliers (Erro vs. Negócio)
Inspecione os extremos de `qtd_doses`:

```python
df["qtd_doses"].describe()
df[(df["qtd_doses"] <= 0) | (df["qtd_doses"] > 5000)]
```

* **Decisão de Negócio:** Remova apenas os erros de sistema (`qtd_doses <= 0` ou `qtd_doses == 99999`), preservando pedidos legítimos de `Distribuidor Agro`.

### Passo 5: Caça ao *Data Leakage*
Investigue a relação entre `data_encerramento_conta` e o alvo `churn_90d`:

```python
pd.crosstab(df["data_encerramento_conta"].notna(), df["churn_90d"])
```

* Por que `data_encerramento_conta` **não pode** entrar no modelo de previsão de churn? Remova-a do conjunto de *features* e salve a base limpa (`msd_pedidos_limpo.csv`) para o **Lab 02**.

---

## 🧪 Validação & Critérios de Aceite

Execute o bloco de verificação final no Colab:

```python
assert df_clean["pedido_id"].is_unique, "Ainda existem pedido_id duplicados!"
assert df_clean["qtd_doses"].min() > 0, "Ainda existem doses negativas ou zero!"
assert df_clean["qtd_doses"].max() < 5000, "Outlier de erro (99999) ainda presente!"
assert df_clean["canal"].nunique() == 4, "Canais não padronizados!"
assert "data_encerramento_conta" not in df_clean.columns, "Coluna de Data Leakage ainda presente!"
print("Validação concluída com sucesso!")
```

---

## 🧹 Cleanup

* Salve o arquivo `msd_pedidos_limpo.csv` no diretório da sessão do Colab (ele será consumido imediatamente no **Lab 02**).
* Caso esteja executando localmente em repositório clonado, retorne à pasta raiz ao finalizar:

```bash
cd ..
```

---

## 💡 Desafios Complementares

1. **Auditoria de `valor_total`:** Após corrigir `qtd_doses` e `desconto_pct`, recalcule `valor_total` e verifique se havia divergências contra o valor original faturado.
2. **Sazonalidade Exploratória:** Plote um gráfico de barras mensal de `qtd_doses` e identifique em quais meses ocorre o pico de campanha vacinal.
