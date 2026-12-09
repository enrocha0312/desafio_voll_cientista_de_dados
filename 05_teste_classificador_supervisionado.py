# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 13:20:46 2026

@author: nepor
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import f1_score, hamming_loss, recall_score, precision_score, classification_report
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold
from sklearn.preprocessing import MultiLabelBinarizer
import pandas as pd
import ast
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
caminho = r"D:\Codigos_VSCODE\desafio_voll\tickets_rotulados.csv"

df = pd.read_csv(caminho)

# Manter somente tickets rotulados
df = df[df["status_rotulagem"] == "concluido"].copy()

# Converter listas armazenadas como texto em listas Python
colunas_rotulos = ["dominio", "produto", "problema"]

for coluna in colunas_rotulos:
    df[coluna] = df[coluna].apply(
        lambda x: ast.literal_eval(x) if isinstance(x, str) else []
    )

# Remover registros sem texto
df = df.dropna(subset=["texto_limpo"])

print("Total de tickets:", len(df))

for coluna in colunas_rotulos:
    print(f"\n{coluna.upper()}")
    print("Rótulos distintos:", len(set(
        rotulo
        for lista in df[coluna]
        for rotulo in lista
    )))
    
    


for coluna in ["dominio", "produto", "problema"]:

    frequencias = Counter(
        rotulo
        for lista in df[coluna]
        for rotulo in lista
    )

    distribuicao = pd.DataFrame(
        frequencias.items(),
        columns=["rotulo", "frequencia"]
    ).sort_values("frequencia", ascending=False)

    print(f"\n{'='*45}")
    print(coluna.upper())
    print(distribuicao.to_string(index=False))
    
    


# Representação TF-IDF
vetorizador = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    min_df=2,
    sublinear_tf=True
)

X = vetorizador.fit_transform(df["texto_limpo"])

print("Dimensões da matriz:", X.shape)
print("Vocabulário:", len(vetorizador.vocabulary_))




codificadores = {}
Y = {}

for coluna in ["dominio", "produto", "problema"]:

    mlb = MultiLabelBinarizer()

    Y[coluna] = mlb.fit_transform(df[coluna])
    codificadores[coluna] = mlb

    print(f"\n{coluna.upper()}")
    print("Dimensões:", Y[coluna].shape)
    print("Categorias:", list(mlb.classes_))
    
    
cv = MultilabelStratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Conferir a distribuição dos folds para domínio
for fold, (treino, teste) in enumerate(
    cv.split(df["texto_limpo"], Y["dominio"]), start=1
):
    print(
        f"Fold {fold}: "
        f"{len(treino)} treinamento | {len(teste)} teste"
    )
    
resultados_knn = []

for k in [3, 5, 7]:

    for peso in ["uniform", "distance"]:

        f1_micro_folds = []
        f1_macro_folds = []
        hamming_folds = []

        for treino, teste in cv.split(
            df["texto_limpo"], Y["dominio"]
        ):

            modelo = Pipeline([
                ("tfidf", TfidfVectorizer(
                    max_features=5000,
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True
                )),
                ("knn", OneVsRestClassifier(
                    KNeighborsClassifier(
                        n_neighbors=k,
                        metric="cosine",
                        weights=peso
                    )
                ))
            ])

            modelo.fit(
                df["texto_limpo"].iloc[treino],
                Y["dominio"][treino]
            )

            previsoes = modelo.predict(
                df["texto_limpo"].iloc[teste]
            )

            f1_micro_folds.append(
                f1_score(Y["dominio"][teste], previsoes,
                         average="micro", zero_division=0)
            )

            f1_macro_folds.append(
                f1_score(Y["dominio"][teste], previsoes,
                         average="macro", zero_division=0)
            )

            hamming_folds.append(
                hamming_loss(Y["dominio"][teste], previsoes)
            )

        resultados_knn.append({
            "k": k,
            "peso": peso,
            "F1_micro": np.mean(f1_micro_folds),
            "F1_macro": np.mean(f1_macro_folds),
            "Hamming_Loss": np.mean(hamming_folds)
        })

df_resultados_knn = pd.DataFrame(resultados_knn)

print(df_resultados_knn.sort_values(
    "F1_macro", ascending=False
).to_string(index=False))




# Armazenar previsões out-of-fold
y_real = np.zeros_like(Y["dominio"])
y_pred = np.zeros_like(Y["dominio"])

for treino, teste in cv.split(
    df["texto_limpo"], Y["dominio"]
):

    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("knn", OneVsRestClassifier(
            KNeighborsClassifier(
                n_neighbors=3,
                metric="cosine",
                weights="distance"
            )
        ))
    ])

    modelo.fit(
        df["texto_limpo"].iloc[treino],
        Y["dominio"][treino]
    )

    y_real[teste] = Y["dominio"][teste]
    y_pred[teste] = modelo.predict(
        df["texto_limpo"].iloc[teste]
    )


# Métricas gerais
print("\n===== RESULTADOS GERAIS =====")

for media in ["micro", "macro", "weighted"]:
    print(f"\n{media.upper()}")
    print("Precisão:", precision_score(
        y_real, y_pred, average=media, zero_division=0
    ))
    print("Recall:", recall_score(
        y_real, y_pred, average=media, zero_division=0
    ))
    print("F1-score:", f1_score(
        y_real, y_pred, average=media, zero_division=0
    ))

print("\nHamming Loss:", hamming_loss(y_real, y_pred))


# Métricas por categoria
print("\n===== RESULTADOS POR DOMÍNIO =====")

print(classification_report(
    y_real,
    y_pred,
    target_names=codificadores["dominio"].classes_,
    zero_division=0
))




#SVC


# Combinar os rótulos das três dimensões
Y_combinado = np.hstack([
    Y["dominio"],
    Y["produto"],
    Y["problema"]
])

# Divisão 80/20
divisor = MultilabelStratifiedShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

indices_treino, indices_teste = next(
    divisor.split(np.zeros(len(df)), Y_combinado)
)

# Separar os conjuntos
X_dev = df["texto_limpo"].iloc[indices_treino]
X_teste = df["texto_limpo"].iloc[indices_teste]

print("Desenvolvimento:", len(X_dev))
print("Teste:", len(X_teste))

for dimensao in ["dominio", "produto", "problema"]:

    print(f"\n===== {dimensao.upper()} =====")

    y_dev = Y[dimensao][indices_treino]
    y_teste = Y[dimensao][indices_teste]

    distribuicao = pd.DataFrame({
        "classe": codificadores[dimensao].classes_,
        "total": Y[dimensao].sum(axis=0),
        "desenvolvimento": y_dev.sum(axis=0),
        "teste": y_teste.sum(axis=0)
    })

    print(distribuicao.to_string(index=False))
    
cv_svc = MultilabelStratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Rótulos apenas do conjunto de desenvolvimento
Y_dev = Y["dominio"][indices_treino]

y_real_svc = np.zeros_like(Y_dev)
y_pred_svc = np.zeros_like(Y_dev)

for treino, teste in cv_svc.split(X_dev, Y_dev):

    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("svc", OneVsRestClassifier(
            LinearSVC(C=1.0, random_state=42)
        ))
    ])

    modelo.fit(
        X_dev.iloc[treino],
        Y_dev[treino]
    )

    y_real_svc[teste] = Y_dev[teste]
    y_pred_svc[teste] = modelo.predict(
        X_dev.iloc[teste]
    )
    
print("\n===== RESULTADOS GERAIS SVC =====")

for media in ["micro", "macro", "weighted"]:

    print(f"\n{media.upper()}")

    print("Precisão:", precision_score(
        y_real_svc, y_pred_svc,
        average=media, zero_division=0
    ))

    print("Recall:", recall_score(
        y_real_svc, y_pred_svc,
        average=media, zero_division=0
    ))

    print("F1-score:", f1_score(
        y_real_svc, y_pred_svc,
        average=media, zero_division=0
    ))

print("\nHamming Loss:", hamming_loss(
    y_real_svc, y_pred_svc
))

print("\n===== RESULTADOS POR DOMÍNIO =====")

print(classification_report(
    y_real_svc,
    y_pred_svc,
    target_names=codificadores["dominio"].classes_,
    zero_division=0
))

###COmparar

y_real_knn = np.zeros_like(Y_dev)
y_pred_knn = np.zeros_like(Y_dev)

for treino, teste in cv_svc.split(X_dev, Y_dev):

    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("knn", OneVsRestClassifier(
            KNeighborsClassifier(
                n_neighbors=3,
                metric="cosine",
                weights="distance"
            )
        ))
    ])

    modelo.fit(
        X_dev.iloc[treino],
        Y_dev[treino]
    )

    y_real_knn[teste] = Y_dev[teste]
    y_pred_knn[teste] = modelo.predict(
        X_dev.iloc[teste]
    )
    
for nome, real, previsto in [
    ("KNN", y_real_knn, y_pred_knn),
    ("SVC", y_real_svc, y_pred_svc)
]:

    print(f"\n===== {nome} =====")

    for media in ["micro", "macro", "weighted"]:
        print(
            media,
            "Precision:", precision_score(
                real, previsto, average=media, zero_division=0
            ),
            "Recall:", recall_score(
                real, previsto, average=media, zero_division=0
            ),
            "F1:", f1_score(
                real, previsto, average=media, zero_division=0
            )
        )

    print("Hamming Loss:", hamming_loss(real, previsto))
    
    

Y_dev = Y["dominio"][indices_treino]

y_real_rf = np.zeros_like(Y_dev)
y_pred_rf = np.zeros_like(Y_dev)

for treino, teste in cv_svc.split(X_dev, Y_dev):

    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            min_df=2,
            sublinear_tf=True
        )),
        ("rf", OneVsRestClassifier(
            RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            )
        ))
    ])

    modelo.fit(
        X_dev.iloc[treino],
        Y_dev[treino]
    )

    y_real_rf[teste] = Y_dev[teste]
    y_pred_rf[teste] = modelo.predict(
        X_dev.iloc[teste]
    )
    
    
print("\n===== RESULTADOS GERAIS RANDOM FOREST =====")

for media in ["micro", "macro", "weighted"]:

    print(f"\n{media.upper()}")

    print("Precisão:", precision_score(
        y_real_rf, y_pred_rf,
        average=media, zero_division=0
    ))

    print("Recall:", recall_score(
        y_real_rf, y_pred_rf,
        average=media, zero_division=0
    ))

    print("F1-score:", f1_score(
        y_real_rf, y_pred_rf,
        average=media, zero_division=0
    ))

print("\nHamming Loss:", hamming_loss(
    y_real_rf, y_pred_rf
))

print("\n===== RESULTADOS POR DOMÍNIO =====")

print(classification_report(
    y_real_rf,
    y_pred_rf,
    target_names=codificadores["dominio"].classes_,
    zero_division=0
))