# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 15:37:06 2026

@author: nepor
"""


# ============================================================
# 1. IMPORTAÇÕES E CONFIGURAÇÕES
# ============================================================

import ast
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

from iterstrat.ml_stratifiers import (
    MultilabelStratifiedKFold,
    MultilabelStratifiedShuffleSplit
)


# Caminhos
DIRETORIO_DADOS = Path(r"D:\Codigos_VSCODE\desafio_voll")
CAMINHO_CSV = DIRETORIO_DADOS / "tickets_rotulados.csv"

# Dimensões de classificação
DIMENSOES_ROTULAGEM = [
    "dominio",
    "produto",
    "problema"
]

# Coluna utilizada como entrada textual
COLUNA_TEXTO = "texto_limpo"

# Configurações do TF-IDF
PARAMETROS_TFIDF = {
    "max_features": 5000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "sublinear_tf": True
}

# Configurações da validação cruzada
NUM_FOLDS = 5
SEMENTE_ALEATORIA = 42


# ============================================================
# 2. CARREGAMENTO E PREPARAÇÃO DOS DADOS
# ============================================================

def converter_rotulos(valor):
    """Converte uma representação textual de lista em lista Python."""

    if isinstance(valor, str):
        return ast.literal_eval(valor)

    return []


def carregar_dados_rotulados(caminho):
    """Carrega somente tickets concluídos e com texto disponível."""

    dados = pd.read_csv(caminho)

    dados = dados[
        dados["status_rotulagem"] == "concluido"
    ].copy()

    for coluna in DIMENSOES_ROTULAGEM:
        dados[coluna] = dados[coluna].apply(converter_rotulos)

    dados = dados.dropna(subset=[COLUNA_TEXTO]).copy()

    print(f"Total de tickets: {len(dados)}")

    return dados


df = carregar_dados_rotulados(CAMINHO_CSV)


# ============================================================
# 3. ANÁLISE DA DISTRIBUIÇÃO DOS RÓTULOS
# ============================================================

def analisar_quantidade_rotulos(dados):
    """Exibe a quantidade de rótulos distintos por dimensão."""

    for coluna in DIMENSOES_ROTULAGEM:

        rotulos_distintos = {
            rotulo
            for lista in dados[coluna]
            for rotulo in lista
        }

        print(f"\n{coluna.upper()}")
        print(f"Rótulos distintos: {len(rotulos_distintos)}")


def analisar_frequencia_rotulos(dados):
    """Exibe a frequência de ocorrência de cada rótulo."""

    for coluna in DIMENSOES_ROTULAGEM:

        frequencias = Counter(
            rotulo
            for lista in dados[coluna]
            for rotulo in lista
        )

        distribuicao = pd.DataFrame(
            frequencias.items(),
            columns=["rotulo", "frequencia"]
        ).sort_values(
            "frequencia",
            ascending=False
        )

        print(f"\n{'=' * 45}")
        print(coluna.upper())
        print(distribuicao.to_string(index=False))


analisar_quantidade_rotulos(df)
analisar_frequencia_rotulos(df)



# ============================================================
# 4. CODIFICAÇÃO DOS RÓTULOS MULTILABEL
# ============================================================

def codificar_rotulos(dados):
    """Transforma as listas de rótulos em matrizes binárias."""

    codificadores = {}
    matrizes_rotulos = {}

    for dimensao in DIMENSOES_ROTULAGEM:

        codificador = MultiLabelBinarizer()

        matriz = codificador.fit_transform(dados[dimensao])

        codificadores[dimensao] = codificador
        matrizes_rotulos[dimensao] = matriz

        print(f"\n{dimensao.upper()}")
        print(f"Dimensões: {matriz.shape}")
        print(f"Categorias: {list(codificador.classes_)}")

    return codificadores, matrizes_rotulos


codificadores, Y = codificar_rotulos(df)


# ============================================================
# 5. VALIDAÇÃO CRUZADA ESTRATIFICADA
# ============================================================

def criar_validacao_cruzada():
    """Configura a validação cruzada multilabel estratificada."""

    return MultilabelStratifiedKFold(
        n_splits=NUM_FOLDS,
        shuffle=True,
        random_state=SEMENTE_ALEATORIA
    )


cv = criar_validacao_cruzada()


# ============================================================
# 6. DISTRIBUIÇÃO DOS FOLDS
# ============================================================

def analisar_distribuicao_folds(dados, rotulos, validacao):
    """Exibe a quantidade de amostras em cada fold."""

    for fold, (treino, teste) in enumerate(
        validacao.split(dados[COLUNA_TEXTO], rotulos),
        start=1
    ):

        print(
            f"Fold {fold}: "
            f"{len(treino)} treinamento | "
            f"{len(teste)} validação"
        )


analisar_distribuicao_folds(
    df,
    Y["dominio"],
    cv
)



# ============================================================
# 7. MODELO KNN
# ============================================================

def criar_modelo_knn(k=3, peso="distance"):
    """Cria o pipeline TF-IDF + KNN multilabel."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(**PARAMETROS_TFIDF)
        ),
        (
            "knn",
            OneVsRestClassifier(
                KNeighborsClassifier(
                    n_neighbors=k,
                    metric="cosine",
                    weights=peso
                )
            )
        )
    ])


# ============================================================
# 8. AVALIAÇÃO DO KNN
# ============================================================

def avaliar_knn(dados, rotulos, validacao):
    """Avalia combinações de hiperparâmetros do KNN."""

    resultados = []

    combinacoes = [
        (k, peso)
        for k in [3, 5, 7]
        for peso in ["uniform", "distance"]
    ]

    for k, peso in combinacoes:

        f1_micro_folds = []
        f1_macro_folds = []
        hamming_folds = []

        for treino, teste in validacao.split(
            dados[COLUNA_TEXTO],
            rotulos
        ):

            modelo = criar_modelo_knn(k, peso)

            modelo.fit(
                dados[COLUNA_TEXTO].iloc[treino],
                rotulos[treino]
            )

            previsoes = modelo.predict(
                dados[COLUNA_TEXTO].iloc[teste]
            )

            f1_micro_folds.append(
                f1_score(
                    rotulos[teste],
                    previsoes,
                    average="micro",
                    zero_division=0
                )
            )

            f1_macro_folds.append(
                f1_score(
                    rotulos[teste],
                    previsoes,
                    average="macro",
                    zero_division=0
                )
            )

            hamming_folds.append(
                hamming_loss(
                    rotulos[teste],
                    previsoes
                )
            )

        resultados.append({
            "k": k,
            "peso": peso,
            "F1_micro": np.mean(f1_micro_folds),
            "F1_macro": np.mean(f1_macro_folds),
            "Hamming_Loss": np.mean(hamming_folds)
        })

    return pd.DataFrame(resultados)


# ============================================================
# 9. EXECUÇÃO E COMPARAÇÃO DOS RESULTADOS
# ============================================================

df_resultados_knn = avaliar_knn(
    df,
    Y["dominio"],
    cv
)

df_resultados_knn = df_resultados_knn.sort_values(
    "F1_macro",
    ascending=False
)

print("\n===== RESULTADOS KNN =====")

print(
    df_resultados_knn.to_string(index=False)
)



# ============================================================
# 10. GERAÇÃO DE PREVISÕES OUT-OF-FOLD
# ============================================================

def gerar_previsoes_oof(textos, rotulos, validacao, criar_modelo):
    """Gera previsões out-of-fold para todos os registros."""

    y_real = np.zeros_like(rotulos)
    y_previsto = np.zeros_like(rotulos)

    for treino, teste in validacao.split(textos, rotulos):

        modelo = criar_modelo()

        modelo.fit(
            textos.iloc[treino],
            rotulos[treino]
        )

        y_real[teste] = rotulos[teste]

        y_previsto[teste] = modelo.predict(
            textos.iloc[teste]
        )

    return y_real, y_previsto


# ============================================================
# 11. CÁLCULO E EXIBIÇÃO DAS MÉTRICAS
# ============================================================

def calcular_metricas(y_real, y_previsto):
    """Calcula métricas gerais de classificação multilabel."""

    metricas = {}

    for media in ["micro", "macro", "weighted"]:

        metricas[f"Precision_{media}"] = precision_score(
            y_real,
            y_previsto,
            average=media,
            zero_division=0
        )

        metricas[f"Recall_{media}"] = recall_score(
            y_real,
            y_previsto,
            average=media,
            zero_division=0
        )

        metricas[f"F1_{media}"] = f1_score(
            y_real,
            y_previsto,
            average=media,
            zero_division=0
        )

    metricas["Hamming_Loss"] = hamming_loss(
        y_real,
        y_previsto
    )

    return metricas


def exibir_resultados(
    nome_modelo,
    y_real,
    y_previsto,
    nomes_classes=None
):
    """Exibe métricas gerais e relatório por categoria."""

    metricas = calcular_metricas(y_real, y_previsto)

    print(f"\n===== RESULTADOS {nome_modelo.upper()} =====")

    for media in ["micro", "macro", "weighted"]:

        print(f"\n{media.upper()}")

        print(
            f"Precisão: {metricas[f'Precision_{media}']:.4f}"
        )

        print(
            f"Recall: {metricas[f'Recall_{media}']:.4f}"
        )

        print(
            f"F1-score: {metricas[f'F1_{media}']:.4f}"
        )

    print(
        f"\nHamming Loss: {metricas['Hamming_Loss']:.4f}"
    )

    if nomes_classes is not None:

        print("\n===== RESULTADOS POR CATEGORIA =====")

        print(
            classification_report(
                y_real,
                y_previsto,
                target_names=nomes_classes,
                zero_division=0
            )
        )

    return metricas


# ============================================================
# 12. AVALIAÇÃO OUT-OF-FOLD DO KNN
# ============================================================

y_real_knn, y_pred_knn = gerar_previsoes_oof(
    df[COLUNA_TEXTO],
    Y["dominio"],
    cv,
    lambda: criar_modelo_knn(k=3, peso="distance")
)

metricas_knn = exibir_resultados(
    "KNN",
    y_real_knn,
    y_pred_knn,
    codificadores["dominio"].classes_
)



# ============================================================
# 13. CONSTRUÇÃO DOS MODELOS
# ============================================================

def criar_modelo_svc():
    """Cria o pipeline TF-IDF + Linear SVC."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(**PARAMETROS_TFIDF)
        ),
        (
            "svc",
            OneVsRestClassifier(
                LinearSVC(
                    C=1.0,
                    random_state=SEMENTE_ALEATORIA
                )
            )
        )
    ])


def criar_modelo_random_forest():
    """Cria o pipeline TF-IDF + Random Forest."""

    return Pipeline([
        (
            "tfidf",
            TfidfVectorizer(**PARAMETROS_TFIDF)
        ),
        (
            "random_forest",
            OneVsRestClassifier(
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=SEMENTE_ALEATORIA,
                    n_jobs=-1
                )
            )
        )
    ])


# ============================================================
# 14. VALIDAÇÃO CRUZADA — SVC E RANDOM FOREST
# ============================================================

# Utiliza os 100% dos dados, assim como o KNN.
# Todos os modelos utilizam os mesmos 5 folds.

# SVC
y_real_svc, y_pred_svc = gerar_previsoes_oof(
    df[COLUNA_TEXTO],
    Y["dominio"],
    cv,
    criar_modelo_svc
)

metricas_svc = exibir_resultados(
    "SVC - Validacao Cruzada",
    y_real_svc,
    y_pred_svc,
    codificadores["dominio"].classes_
)


# Random Forest
y_real_rf, y_pred_rf = gerar_previsoes_oof(
    df[COLUNA_TEXTO],
    Y["dominio"],
    cv,
    criar_modelo_random_forest
)

metricas_rf = exibir_resultados(
    "Random Forest - Validacao Cruzada",
    y_real_rf,
    y_pred_rf,
    codificadores["dominio"].classes_
)


# ============================================================
# 15. COMPARAÇÃO — VALIDAÇÃO CRUZADA
# ============================================================

def comparar_modelos(resultados):
    """Organiza as métricas dos modelos em uma tabela comparativa."""

    comparacao = pd.DataFrame(resultados).T

    colunas_principais = [
        "F1_micro",
        "F1_macro",
        "F1_weighted",
        "Precision_macro",
        "Recall_macro",
        "Hamming_Loss"
    ]

    comparacao = comparacao[colunas_principais]

    return comparacao.sort_values(
        "F1_macro",
        ascending=False
    )


resultados_validacao_cruzada = {
    "KNN": metricas_knn,
    "SVC": metricas_svc,
    "Random Forest": metricas_rf
}

df_comparacao_cv = comparar_modelos(
    resultados_validacao_cruzada
)

print("\n===== COMPARAÇÃO — VALIDAÇÃO CRUZADA (5 FOLDS) =====")

print(
    df_comparacao_cv.to_string()
)


# ============================================================
# 16. DIVISÃO 80/10/10 — AVALIAÇÃO ADICIONAL DO SVC
# ============================================================

def dividir_dados_801010(dados, matrizes_rotulos):
    """
    Divide os dados em:
    80% treinamento
    10% validação
    10% teste

    Utiliza estratificação multilabel considerando
    as três dimensões de rotulagem.
    """

    rotulos_combinados = np.hstack([
        matrizes_rotulos[dimensao]
        for dimensao in DIMENSOES_ROTULAGEM
    ])

    # Primeira divisão: 80% treinamento e 20% restantes
    divisor_principal = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=SEMENTE_ALEATORIA
    )

    indices_treino, indices_restantes = next(
        divisor_principal.split(
            dados[COLUNA_TEXTO],
            rotulos_combinados
        )
    )

    # Segunda divisão: divide os 20% restantes igualmente
    rotulos_restantes = rotulos_combinados[indices_restantes]

    divisor_secundario = MultilabelStratifiedShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=SEMENTE_ALEATORIA
    )

    indices_validacao_relativos, indices_teste_relativos = next(
        divisor_secundario.split(
            np.zeros(len(indices_restantes)),
            rotulos_restantes
        )
    )

    indices_validacao = indices_restantes[
        indices_validacao_relativos
    ]

    indices_teste = indices_restantes[
        indices_teste_relativos
    ]

    return indices_treino, indices_validacao, indices_teste


indices_treino_801010, indices_validacao_801010, indices_teste_801010 = (
    dividir_dados_801010(df, Y)
)


X_treino_801010 = df[COLUNA_TEXTO].iloc[indices_treino_801010]
X_validacao_801010 = df[COLUNA_TEXTO].iloc[indices_validacao_801010]
X_teste_801010 = df[COLUNA_TEXTO].iloc[indices_teste_801010]

Y_treino_801010 = Y["dominio"][indices_treino_801010]
Y_validacao_801010 = Y["dominio"][indices_validacao_801010]
Y_teste_801010 = Y["dominio"][indices_teste_801010]


print("\n===== DIVISÃO 80/10/10 =====")

print(f"Treinamento: {len(X_treino_801010)}")
print(f"Validação: {len(X_validacao_801010)}")
print(f"Teste: {len(X_teste_801010)}")


# ============================================================
# 17. TREINAMENTO E AVALIAÇÃO — SVC E RANDOM FOREST (80/10/10)
# ============================================================

def avaliar_modelo_split(
    nome,
    criar_modelo,
    X_treino,
    Y_treino,
    X_validacao,
    Y_validacao,
    X_teste,
    Y_teste,
    nomes_classes
):
    modelo = criar_modelo()

    modelo.fit(X_treino, Y_treino)

    # Validação
    previsoes_validacao = modelo.predict(X_validacao)

    metricas_validacao = exibir_resultados(
        f"{nome} - Validacao (10%)",
        Y_validacao,
        previsoes_validacao,
        nomes_classes
    )

    # Teste
    previsoes_teste = modelo.predict(X_teste)

    metricas_teste = exibir_resultados(
        f"{nome} - Teste (10%)",
        Y_teste,
        previsoes_teste,
        nomes_classes
    )

    return metricas_validacao, metricas_teste


# SVC
metricas_svc_validacao, metricas_svc_teste = avaliar_modelo_split(
    "SVC",
    criar_modelo_svc,
    X_treino_801010,
    Y_treino_801010,
    X_validacao_801010,
    Y_validacao_801010,
    X_teste_801010,
    Y_teste_801010,
    codificadores["dominio"].classes_
)


# Random Forest
metricas_rf_validacao, metricas_rf_teste = avaliar_modelo_split(
    "Random Forest",
    criar_modelo_random_forest,
    X_treino_801010,
    Y_treino_801010,
    X_validacao_801010,
    Y_validacao_801010,
    X_teste_801010,
    Y_teste_801010,
    codificadores["dominio"].classes_
)

# ============================================================
# 18. COMPARAÇÃO ADICIONAL — KNN, SVC E RANDOM FOREST
# ============================================================

def comparar_modelos_split(
    metricas_knn,
    metricas_svc_validacao,
    metricas_svc_teste,
    metricas_rf_validacao,
    metricas_rf_teste
):
    """
    Compara o KNN, avaliado por validação cruzada,
    com SVC e Random Forest avaliados nos conjuntos
    de validação e teste do split 80/10/10.
    """

    colunas_principais = [
        "F1_micro",
        "F1_macro",
        "F1_weighted",
        "Precision_macro",
        "Recall_macro",
        "Hamming_Loss"
    ]

    comparacao = pd.DataFrame({
        "KNN - Validacao Cruzada": metricas_knn,
        "SVC - Validacao (10%)": metricas_svc_validacao,
        "SVC - Teste (10%)": metricas_svc_teste,
        "Random Forest - Validacao (10%)": metricas_rf_validacao,
        "Random Forest - Teste (10%)": metricas_rf_teste
    }).T

    return comparacao[colunas_principais]


df_comparacao_801010 = comparar_modelos_split(
    metricas_knn,
    metricas_svc_validacao,
    metricas_svc_teste,
    metricas_rf_validacao,
    metricas_rf_teste
)

print("\n===== COMPARAÇÃO ADICIONAL — KNN × SVC × RANDOM FOREST =====")
print("KNN: validação cruzada | SVC e Random Forest: split 80/10/10")

print(
    df_comparacao_801010.to_string()
)