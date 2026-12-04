# Lab 02 - Engenharia de Atributos (*Feature Engineering*) e Split Treino/Teste

* **Curso / Disciplina:** MBA em Inteligência de Dados Aplicada aos Negócios — Modelos Preditivos para a Tomada de Decisão
* **Ambiente / Plataforma:** Google Colab (em *Breakout Rooms* no Zoom)
* **Linguagem / Stack:** Python 3, `pandas`, `scikit-learn`
* **Duração:** 30 min (+ 20 min de Pitch rápido em plenária)

---

## 🎯 Objetivo do Lab

Transformar a base saneada no Lab 01 (`msd_pedidos_limpo.csv`) em sinais preditivos de negócio e estruturar a separação temporal/aleatória entre Treino e Teste sem vazamento de dados.

Ao concluir este laboratório, o grupo será capaz de:
1. Criar pelo menos **3 novas *features* de negócio** (ex.: recência de compra, ticket médio histórico do cliente e flag de campanha sazonal).
2. Realizar o **Split Treino/Teste (80/20)** antes de qualquer transformação estatística agregada.
3. Defender em um Pitch de 2 minutos o valor de negócio de cada variável criada.

---

## 📋 Pré-requisitos & Materiais

* Base saneada gerada no Lab 01: `msd_pedidos_limpo.csv` (caso esteja em nova sessão do Colab, execute a célula de fallback no notebook para gerar/saneanar automaticamente).
* Notebook do laboratório: `Lab 02 - Colab Notebook.ipynb`.

---

## 🚀 Passo a Passo Guiado

### Passo 1: Carregar Base Saneada e Ordenar Temporalmente
```python
import pandas as pd

df = pd.read_csv("msd_pedidos_limpo.csv", parse_dates=["data_pedido"])
df = df.sort_values(["cliente_id", "data_pedido"]).reset_index(drop=True)
print(f"Registros prontos para Feature Engineering: {len(df)}")
```

### Passo 2: Criar 3 Sinais de Negócio (*Feature Engineering*)
Implemente no grupo as 3 novas colunas abaixo (ou proponha variações criativas):
1. **`dias_desde_ultimo_pedido` (Recência):** Diferença em dias desde o pedido anterior do mesmo `cliente_id`.
2. **`is_campanha_vacinal` (Sazonalidade):** Indicador binário (`1` se o mês do pedido for agosto, setembro ou outubro; `0` caso contrário).
3. **`ticket_medio_canal` ou `valor_por_dose` (Eficiência Comercial):** `valor_total / qtd_doses` para capturar o preço líquido efetivo após descontos.

### Passo 3: Split Treino / Teste (80/20) Sem Vazamento
Separe as variáveis explicativas (`X`) e o alvo (`y = df["churn_90d"]`) usando `train_test_split` com estratificação:

```python
from sklearn.model_selection import train_test_split

features = ["qtd_doses", "preco_unitario", "desconto_pct", "reclamacoes_90d",
            "dias_desde_ultimo_pedido", "is_campanha_vacinal", "valor_por_dose"]
X = df[features]
y = df["churn_90d"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"Treino: {X_train.shape} | Teste: {X_test.shape}")
```

---

## 🧪 Validação & Critérios de Aceite

```python
assert "dias_desde_ultimo_pedido" in df.columns
assert "is_campanha_vacinal" in df.columns
assert "valor_por_dose" in df.columns
assert len(X_train) > len(X_test)
assert abs(y_train.mean() - y_test.mean()) < 0.02, "Proporção de churn desbalanceada no split!"
print("Lab 02 validado com sucesso! Prepare o Pitch de 2 minutos.")
```

---

## 🧹 Cleanup

* Mantenha o notebook salvo no Google Drive do grupo para referência nas Aulas 02 e 03.
* Caso esteja executando localmente em repositório clonado, retorne à pasta raiz:

```bash
cd ..
```

---

## 💡 Desafios Complementares

1. **Média Móvel de Pedidos:** Calcule a média de `qtd_doses` dos últimos 3 pedidos do mesmo cliente usando `.groupby("cliente_id")["qtd_doses"].rolling(3).mean()`.
2. **Split Temporal vs. Aleatório:** Discuta no grupo em quais cenários da MSD faz mais sentido usar corte por data (ex.: últimos 3 meses como teste) em vez de `train_test_split` aleatório.
