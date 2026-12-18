# Lab 05 - Clusterização RFM (K-Means) & Market Basket Analysis em Gôndolas Pet

* **Curso / Disciplina:** MBA em Inteligência de Dados Aplicada aos Negócios — Modelos Preditivos para a Tomada de Decisão
* **Ambiente / Plataforma:** Google Colab (Material Bônus & Aquecimento para o Sprint da Aula 04)
* **Linguagem / Stack:** Python 3, `pandas`, `numpy`, `scikit-learn`, `matplotlib`
* **Duração:** 30–40 min (exploração assíncrona ou bloco complementar de Sprint)

---

## 🎯 Objetivo do Lab

Aplicar técnicas **não-supervisionadas** às dores reais da operação B2B e de varejo pet: segmentar clientes/distribuidores por **RFM + `K-Means`** (gerando nova *feature* preditiva) e extrair regras de **Market Basket Analysis (MBA)** para posicionamento em gôndolas e campanhas de *cross-sell*.

Ao concluir este laboratório, o grupo será capaz de:
1. Construir uma matriz **RFM (Recência, Frequência, Monetário)** por `cliente_id` a partir da base transacional.
2. Selecionar o número de clusters (`k`) com **Método do Cotovelo (*Inertia*)** e **Silhouette Score** após padronização (`StandardScaler`).
3. Perfilar segmentos acionáveis e acoplar `cluster_rfm` como variável preditiva para modelos supervisionados.
4. Calcular **Suporte, Confiança e Lift** para regras de associação, distinguindo bases sem granularidade multi-item de cupons reais de PDV.

---

## 📋 Pré-requisitos & Materiais

* Base saneada `msd_pedidos_limpo.csv` (carregada automaticamente via GitHub na Célula 1 do notebook).
* Notebook do laboratório: `Lab 05 - Colab Notebook.ipynb`.

---

## 🚀 Passo a Passo Guiado

### Parte 1: Segmentação RFM com K-Means (`msd_pedidos_limpo.csv`)

#### Passo 1: Construção da Matriz RFM
Execute a Célula 1 para agregar `msd_pedidos_limpo.csv` por `cliente_id`, calculando `recencia_dias`, `frequencia`, `monetario`, `taxa_churn` e `canal_principal`.

#### Passo 2: Padronização, Cotovelo e Silhouette
Execute a Célula 2 para padronizar as escalas (`StandardScaler`) — evitando que `monetario` em dezenas de milhares de reais sufoque `frequencia` — e testar `k` de `2` a `6`.

#### Passo 3: Perfilamento e Ponte Preditiva
Execute a Célula 3 para inspecionar os perfis médios dos clusters encontrados (`k=3`) e acoplar a coluna `cluster_rfm` de volta à tabela de pedidos para uso futuro no AutoML (`PyCaret`).

---

### Parte 2: Market Basket Analysis (Diagnóstico ERP + Gôndolas Pet)

#### Passo 4: Diagnóstico Unitário vs. Cupons Multi-SKU
Execute a Célula 4 para:
1. Verificar o resultado de MBA ao agregar pedidos unitários por `(cliente_id, trimestre)` (`Lift < 1.0`, evidenciando necessidade de notas fiscais multi-item).
2. Extrair regras acionáveis sobre `600` cupons multi-SKU de loja pet/clínica, ordenando por **`Lift`** e **`Confiança`**.

#### Passo 5: Visualização & Critérios de Aceite
Execute a Célula 5 para visualizar os clusters RFM, o mapa de `Suporte x Confiança` (dimensionado por `Lift`) e rodar os `assert` de validação.

---

## 🧪 Validação & Critérios de Aceite

```python
assert k_otimo == 3, f"Esperado k_otimo=3 pelo Silhouette, obtido {k_otimo}"
assert float(df_k.loc[df_k["k"] == 3, "Silhouette"].values[0]) > 0.38, "Silhouette de k=3 abaixo do esperado!"
assert "cluster_rfm" in df_enriquecido.columns, "Coluna cluster_rfm não foi acoplada ao dataset!"
assert regras_pdv["Lift"].max() > 1.5, "Nenhuma regra forte (Lift > 1.5) encontrada nos cupons PDV!"
```

---

## 🧹 Cleanup

* Salve uma cópia do notebook preenchido no Google Drive do grupo para reutilizar `cluster_rfm` no Sprint Prático da Aula 04 (`15/01`).
* Caso esteja executando localmente em repositório clonado, inicie na pasta do lab (`cd lab05-clusterizacao-mba`) e retorne à pasta raiz ao concluir:

```bash
cd ..
```

---

## 💡 Desafios Complementares

1. **Impacto do `cluster_rfm` no Churn:** Reaproveite `df_enriquecido` no fluxo do `Lab 04` incluindo `cluster_rfm` em `cat_cols` e avalie se o `ROC-AUC` da Regressão Logística melhora.
2. **Filtro de Combo Promocional:** Filtre apenas regras da Célula 4B com `Suporte >= 0.15` e `Lift >= 1.8` e proponha uma ação física de ponta de gôndola para cada par.
