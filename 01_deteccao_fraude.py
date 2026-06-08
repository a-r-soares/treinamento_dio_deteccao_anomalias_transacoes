# %% imports
import requests
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


from io import StringIO
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_recall_curve


# %% Leitura dos dados
url = 'https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv'

# Tentativa com retry
for attempt in range(3):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        df = pd.read_csv(StringIO(response.text))
        break
    except Exception as e:
        if attempt == 2:
            raise
        print(f"Tentativa {attempt + 1} falhou, aguardando...")
        import time
        time.sleep(2)

# exibe as 5 primeiras linhas da tabela
print(df.head())

# %% Class = 1 eh fraudulenta e os dados estao transformados para evitar exposicao
# fraudes sao raras e modelo pode ignorar a classe 1
df['Class'].value_counts(normalize=True)

# como resultado, tivemos 99,8% sem fraude e 0,02% com fraude (classes desbalanceadas)

# %% Feature Engineering - cirar ou transformar variáveis que ajudam o modelo
# log1p faz transformacao logaritmica para reduzir grandeza dos valores
df['Amout_log'] = np.log1p(df['Amount'])

# %% padronizando escalas e transformando para uma outra variável
scaler = StandardScaler()


# %%
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])

# %% criando os dados de x e y - no x tiramos class e o y é o class

x = df.drop('Class', axis=1)

y = df['Class']

x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.3, random_state=42)

# %% Logistic Regression

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

y_pred = model.predict(x_test)

# %%
print(classification_report(y_test, y_pred))
# %% Curve ROC
y_probs = model.predict_proba(x_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_probs)

plt.plot(fpr, tpr)
plt.title('ROC Curve')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.plot([0, 1], [0, 1], 'k--')  # Linha diagonal de referência
plt.show()

# %% 92,8 indica que o modelo é bom
print("AUC: ", roc_auc_score(y_test, y_probs))

# %% Precisio Recall Curve

precision, recall, thresholds = precision_recall_curve(y_test, y_probs)

plt.plot(recall, precision)
plt.title('RPrecision-Recall Curve')
plt.xlabel('Recall')
plt.ylabel('TPrecision')
plt.show()

# %% Balancemaneto de dados - Undersampling
fraudes = df[df["Class"] == 1]
normais = df[df["Class"] == 0].sample(len(fraudes), random_state=42)

df_under = pd.concat([fraudes, normais])

print("Undersampling: \n", df_under)

# %% balanceamento de dados - oversampling

smote = SMOTE()

x_res, y_res = smote.fit_resample(x, y)

df_over = pd.concat([x_res, y_res])

print("Oversampling: ", df_over.head())

# %% Random Forest Classifier - tende a ser o mais preciso

rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42
)

rf.fit(x_train, y_train)

y_pred_rf = rf.predict(x_test)

print("Classification Report", classification_report(y_test, y_pred_rf))


# %%

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])
pipeline.fit(x_train, y_train)

x_pred = pipeline.predict(x_test)

# %%
threshold = 0.3

y_pred_custom = (y_probs > threshold).astype(int)

print("Classification Report: \n", classification_report(y_test, y_pred_custom))

# %% XGBoost - é um dos algoritmos mais usados em competições do mercado
# ele é mais poderoso que Random Forest para muitos problemas
xgb = XGBClassifier(
    scale_pos_weight=10,
    use_label_encoder=False,
    eval_metric="logloss"
)

xgb.fit(x_train, y_train)

y_pred_xgb = xgb.predict(x_test)

# %%
print("Classification Report: \n", classification_report(y_test, y_pred_xgb))

# %% Importancia das variáveis
importancias = xgb.feature_importances_

plt.bar(range(len(importancias)), importancias)
plt.title("Importância das Variáveis")
plt.show()

# %% Ajuste de  hiperparâmetros - Testamos várias combinações para melhorar o modelo

param_grid = {
    "max_depth": [3, 5],
    "n_estimators": [50, 100]
}

grid = GridSearchCV(
    XGBClassifier(eval_metric="logloss"),
    param_grid,
    scoring="recall",
    cv=3
)

grid.fit(x_train, y_train)

print("Melhor modelo: ", grid.best_params_)

# %% Explicabilidade (SHAP) - mostra como cada variável influencia a decisão do modelo
explainer = shap.Explainer(xgb)
shap_values = explainer(x_test[:100])

shap.plots.bar(shap_values)
