# Modelos Preditivos para a Tomada de Decisão (ESPM)

Repositório oficial de laboratórios práticos da disciplina **Modelos Preditivos para a Tomada de Decisão** (MBA em Inteligência de Dados Aplicada aos Negócios — ESPM).

> **Zero setup local:** Todos os laboratórios foram desenhados para execução direta no **Google Colab** com carga automática da base de dados B2B diretamente do repositório na primeira célula. Basta clicar no botão **Open in Colab** correspondente à aula.

---

## 🧪 Laboratórios Disponíveis

| Aula | Lab | Tema | Acesso Direto (1 Clique) | Roteiro |
| :---: | :---: | :--- | :--- | :--- |
| **01** | **Lab 01** | Diagnóstico e Saneamento de Dados (EDA & *Data Leakage*) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafaelmatsuyama/ESPM-Corporate-PredictiveModels/blob/main/lab01-eda-saneamento/Lab%2001%20-%20Colab%20Notebook.ipynb) | [Roteiro Aluno](lab01-eda-saneamento/Lab%2001%20-%20Roteiro%20Aluno.md) |
| **01** | **Lab 02** | Engenharia de Atributos (*Feature Engineering*) e Split Treino/Teste | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafaelmatsuyama/ESPM-Corporate-PredictiveModels/blob/main/lab02-feature-engineering/Lab%2002%20-%20Colab%20Notebook.ipynb) | [Roteiro Aluno](lab02-feature-engineering/Lab%2002%20-%20Roteiro%20Aluno.md) |
| **02** | **Lab 03** | Previsão de Demanda B2B com Regressão, Split Temporal e Auditoria de Resíduos | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafaelmatsuyama/ESPM-Corporate-PredictiveModels/blob/main/lab03-regressao-demanda/Lab%2003%20-%20Colab%20Notebook.ipynb) | [Roteiro Aluno](lab03-regressao-demanda/Lab%2003%20-%20Roteiro%20Aluno.md) |
| **03** | **Lab 04** | Propensão a Churn B2B com Classificação, ROC-AUC e Threshold por ROI | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafaelmatsuyama/ESPM-Corporate-PredictiveModels/blob/main/lab04-classificacao-churn/Lab%2004%20-%20Colab%20Notebook.ipynb) | [Roteiro Aluno](lab04-classificacao-churn/Lab%2004%20-%20Roteiro%20Aluno.md) |
| **Bônus** | **Lab 05** | Clusterização RFM (`K-Means`) & *Market Basket Analysis* (Gôndolas Pet) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rafaelmatsuyama/ESPM-Corporate-PredictiveModels/blob/main/lab05-clusterizacao-mba/Lab%2005%20-%20Colab%20Notebook.ipynb) | [Roteiro Aluno](lab05-clusterizacao-mba/Lab%2005%20-%20Roteiro%20Aluno.md) |

---

## 🚀 Como Usar em Aula (Google Colab)

1. Clique no botão **Open in Colab** do laboratório desejado na tabela acima.
2. No menu do Colab, salve uma cópia no seu Google Drive (`Arquivo > Salvar uma cópia no Drive` ou `File > Save a copy in Drive`).
3. Execute a **Célula 1 (Setup)** para carregar automaticamente a base B2B de saúde animal (`msd_pedidos_b2b.csv` no Lab 01 e `msd_pedidos_limpo.csv` nos Labs 02 a 05).
4. Siga o passo a passo guiado no próprio notebook e no respectivo `Roteiro Aluno.md`.

---

## 🛠️ Stack Utilizada

* **Ambiente:** Google Colab (Python 3)
* **Bibliotecas:** `pandas`, `numpy`, `scikit-learn`, `matplotlib` (e `pycaret` / `google-genai` nas etapas avançadas de AutoML e Agentic Analytics)

---

## 📋 Cenário de Negócio & Dicionário de Dados (Labs 01 a 05)

Os laboratórios simulam a operação comercial **B2B de Saúde Animal**, acompanhando 18 meses (`1.790` pedidos saneados de `180` clientes) realizados por **Clínicas Veterinárias**, **Pet Shops**, **Hospitais Veterinários** e **Distribuidores Agro**.

* **Jornada de Decisões de Negócio por Lab:**
  1. **Lab 01 — Diagnóstico & Saneamento:** Auditoria de qualidade, outliers, duplicatas e bloqueio de *Data Leakage* (`data_encerramento_conta`).
  2. **Lab 02 — Engenharia de Atributos:** Criação de sinais de recência (`dias_desde_ultimo_pedido`), sazonalidade (`is_campanha_vacinal`) e eficiência (`valor_por_dose`), além do comparativo entre Split Aleatório e Temporal.
  3. **Lab 03 — Previsão de Demanda (`demanda_prox_mes`):** Regressão Linear Múltipla, `Ridge` e `DecisionTreeRegressor` em Split Temporal, com auditoria financeira de resíduos por canal.
  4. **Lab 04 — Propensão a Churn (`churn_90d`):** Classificação (`Logística`, `KNN`, `Árvore`), remoção de *leakage* futuro (`demanda_prox_mes`), superação do Paradoxo da Acurácia (`~11%` de churn), `ROC-AUC` e calibração de **Threshold por ROI líquido** (custo de abordagem vs. margem recuperada).
  5. **Lab 05 (Bônus) — Segmentação RFM & Gôndolas Pet:** Clusterização não-supervisionada (`K-Means` sobre Recência, Frequência e Monetário gerando `cluster_rfm`) e *Market Basket Analysis* (`Suporte`, `Confiança` e `Lift`) comparando pedidos unitários do ERP contra `600` cupons simulados multi-SKU de PDV (*Shampoo Dermatológico*, *Petisco Funcional* e linhas veterinárias).
* **Principais Colunas da Base Oficial (`msd_pedidos_b2b.csv` / `msd_pedidos_limpo.csv`):**
  * `pedido_id`, `cliente_id`, `data_pedido`: identificadores e data da transação.
  * `canal`, `regiao`, `categoria_produto`: perfil do cliente e linha de produto (*Vacina Polivalente*, *Antiparasitário Oral*, *Antibiótico Injetável*, *Suplemento Nutricional*).
  * `qtd_doses`, `preco_unitario`, `desconto_pct`, `valor_total`: volume e faturamento do pedido.
  * `reclamacoes_90d`: chamados de suporte/atendimento nos últimos 90 dias.
  * `demanda_prox_mes`: volume futuro do mês seguinte *(alvo do Lab 03; removida no Lab 04 para evitar Data Leakage)*.
  * `churn_90d`: indicador binário de cancelamento/abandono em 90 dias *(alvo do Lab 04)*.
  * `data_encerramento_conta`: data de encerramento pós-cancelamento *(armadilha de Data Leakage no Lab 01, já removida em `msd_pedidos_limpo.csv`)*.
