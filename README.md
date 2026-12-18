# Modelos Preditivos para a Tomada de Decisão (ESPM)

Repositório oficial de laboratórios práticos da disciplina **Modelos Preditivos para a Tomada de Decisão** (MBA em Inteligência de Dados Aplicada aos Negócios — ESPM).

> **Zero setup local:** Todos os laboratórios foram desenhados para execução direta no **Google Colab** com geração automática da base de dados sintética na primeira célula. Basta clicar no botão **Open in Colab** correspondente à aula.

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
3. Execute a **Célula 1 (Setup)** para gerar e carregar automaticamente a base sintética B2B de saúde animal.
4. Siga o passo a passo guiado no próprio notebook e no respectivo `Roteiro Aluno.md`.

---

## 🛠️ Stack Utilizada

* **Ambiente:** Google Colab (Python 3)
* **Bibliotecas:** `pandas`, `numpy`, `scikit-learn` (e `pycaret` / `google-genai` nas etapas avançadas de AutoML e Agentic Analytics)

---

## 📋 Cenário de Negócio & Dicionário de Dados (Labs 01 e 02)

Os laboratórios simulam a operação comercial **B2B de Saúde Animal**, acompanhando 18 meses de pedidos realizados por **Clínicas Veterinárias**, **Pet Shops**, **Hospitais Veterinários** e **Distribuidores Agro**.

* **Decisões de Negócio:**
  1. **Previsão de Demanda (`demanda_prox_mes`):** Antecipar o volume de doses do próximo mês para evitar ruptura de estoque.
  2. **Prevenção de Churn (`churn_90d`):** Identificar contas com risco de cancelar/parar de comprar nos próximos 90 dias.
* **Principais Colunas:**
  * `pedido_id`, `cliente_id`, `data_pedido`: identificadores e data da transação.
  * `canal`, `regiao`, `categoria_produto`: perfil do cliente e linha de produto (*Vacina Polivalente*, *Antiparasitário Oral*, *Antibiótico Injetável*, *Suplemento Nutricional*).
  * `qtd_doses`, `preco_unitario`, `desconto_pct`, `valor_total`: volume e faturamento do pedido.
  * `reclamacoes_90d`: chamados de suporte/atendimento nos últimos 90 dias.
  * `data_encerramento_conta`: data de encerramento pós-cancelamento *(armadilha de Data Leakage no Lab 01)*.
