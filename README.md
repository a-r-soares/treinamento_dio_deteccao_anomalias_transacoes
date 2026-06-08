# Detecção de Fraude em Cartões de Crédito

Este projeto tem como objetivo desenvolver um modelo de Machine Learning para identificar transações fraudulentas em operações de cartão de crédito. O sistema utiliza diversas técnicas de pré-processamento, balanceamento de dados e algoritmos de classificação para garantir uma alta taxa de detecção com o mínimo de falsos positivos.

## 📋 Funcionalidades

- **Coleta Automatizada**: Download direto do dataset de cartões de crédito.
- **Engenharia de Variáveis**: Transformações logarítmicas e padronização de escalas (StandardScaler).
- **Tratamento de Dados Desbalanceados**: Implementação de técnicas de Undersampling e Oversampling (SMOTE).
- **Modelagem Comparativa**: Uso de Regressão Logística, Random Forest e XGBoost.
- **Avaliação de Performance**: Curvas ROC/AUC, Precision-Recall e relatórios de classificação.
- **Explicabilidade**: Uso de SHAP para entender a influência de cada variável nas decisões do modelo.

## 📁 Estrutura do Projeto

- `01_deteccao_fraude.py`: Script principal contendo todo o fluxo de análise e modelagem.
- `requirements.txt`: Lista de dependências necessárias para executar o projeto.

## 🚀 Como Executar

### Pré-requisitos

Certifique-se de ter o Python instalado em sua máquina. É recomendado o uso de um ambiente virtual.

### Instalação

1. Clone o repositório ou baixe os arquivos.
2. Instale as dependências necessárias utilizando o arquivo `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Execução

Para rodar a análise completa, execute o script Python:

```bash
python 01_deteccao_fraude.py
```

## 📊 Resultados e Métricas

O projeto explora diferentes limiares (thresholds) e hiperparâmetros para otimizar o **Recall**, garantindo que o maior número possível de fraudes seja detectado, ao mesmo tempo que mantém uma boa **Precisão**.

---

Desenvolvido como um exemplo de fluxo completo de Ciência de Dados para problemas de classificação binária.
Matéria do Curso: Accenture - Python para Análise e Automação de Dados na DIO
Professoara: Isadora Garcia Ferrão
Brasil, junho de 2026
