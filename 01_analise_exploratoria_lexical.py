# -*- coding: utf-8 -*-
"""
Análise exploratória lexical dos tickets de atendimento.

Etapas:
1. Exploração inicial dos dados.
2. Análise de similaridade lexical de body e subject.
3. Formação de grupos por cliques máximos.
4. Extração e análise de termos informativos.
5. Análise lexical conjunta.
6. Busca de tickets para validação de categorias candidatas.
"""

from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from scipy.stats import kurtosis, mode, skew
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

DIRETORIO_DADOS = Path(r"D:\Codigos_VSCODE\desafio_voll")
CAMINHO_CSV = DIRETORIO_DADOS / "classificacao_atendimento.csv"

LIMIAR_GRUPOS = 0.7
LIMIARES_ANALISE = (0.3, 0.4, 0.5, 0.6, 0.7)
QUANTIDADE_TERMOS_GRAFICO = 20
QUANTIDADE_TERMOS_POR_GRUPO = 10
SEMENTE_LAYOUT_GRAFO = 42

STOPWORDS_BODY = {
    "assunto", "atenciosamente", "obrigado", "obrigada",
    "cliente", "suporte", "equipe", "mensagem",
    "problema", "problemas", "ajuda", "ajudar",
    "olá", "bom", "dia", "boa", "tarde",
    "prezado", "prezada", "espero", "aguardo",
    "gostaria", "preciso", "estou", "favor",
    "segue", "seguinte", "informar", "informações",
    "name", "acc_num", "tel_num",
    "company_name", "email_address"
}

TERMOS_IGNORADOS_BODY = {
    "br", "de", "da", "do", "das", "dos", "em", "no", "na",
    "nos", "nas", "para", "por", "com", "que", "se", "ou",
    "um", "uma", "uns", "umas", "eu", "meu", "minha",
    "seu", "sua", "estou", "está", "foram", "seriam",
    "quando", "como", "muito", "tão", "desde", "sobre",
    "mas", "tanto", "quanto", "mais", "menos", "isso",
    "essa", "essas", "esses", "este", "esta", "estes",
    "houver", "fazer", "ter", "ser", "é", "ao", "aos"
}

TERMOS_IGNORADOS_SUBJECT = {
    "de", "da", "do", "das", "dos", "em", "no", "na",
    "nos", "nas", "para", "por", "com", "que", "se",
    "ou", "um", "uma", "ao", "aos", "sobre", "como",
    "mais", "menos", "isso", "essa", "esse",
    "problema", "problemas", "assistência", "solicitação",
    "urgente", "necessário", "necessária", "suporte",
    "imediata", "grave", "fi", "wi"
}

TERMOS_CLASSES = {
    "Hardware e equipamentos": [
        "hardware", "impressora", "notebook", "laptop",
        "computador", "tela", "monitor", "defeito"
    ],
    "Rede e conectividade": [
        "wifi", "wi-fi", "roteador", "conectividade",
        "conexão", "rede", "connectivity"
    ],
    "Indisponibilidade de serviços": [
        "interrupção", "indisponibilidade", "indisponível",
        "queda", "down", "outage", "unavailable"
    ],
    "Instalação e configuração": [
        "instalação", "instalar", "configuração",
        "configurar", "setup", "installation"
    ],
    "Acesso e autenticação": [
        "login", "acesso", "permissões", "senha",
        "autenticação", "authentication"
    ],
    "Desempenho e otimização": [
        "lentidão", "lenta", "desempenho",
        "performance", "otimização", "slow"
    ],
    "Cobrança e faturamento": [
        "cobrança", "discrepância", "faturamento",
        "taxa", "custos", "assinatura", "billing"
    ],
    "Devolução e substituição": [
        "devolução", "devolver", "troca",
        "substituição", "reembolso", "return"
    ],
    "Gestão de infraestrutura e cloud": [
        "aws", "infraestrutura", "cloud",
        "gerenciamento", "management"
    ],
    "Consultoria e suporte especializado": [
        "consultoria", "suporte", "assistência",
        "orientação", "consulting"
    ]
}

TERMOS_VALIDACAO = {
    "Devolução e substituição": [
        "devolução", "devolver", "troca",
        "substituição", "reembolso"
    ],
    "Cobrança e faturamento": [
        "cobrança", "discrepância",
        "faturamento", "taxa", "billing"
    ],
    "Indisponibilidade": [
        "interrupção", "inatividade",
        "indisponibilidade", "queda",
        "indisponível", "fora do ar"
    ],
    "Acesso e autenticação": [
        "login", "permissões",
        "autenticação", "senha"
    ],
    "Desempenho": [
        "lentidão", "lenta", "desempenho",
        "performance", "travamento"
    ],
    "Instalação e configuração": [
        "instalação", "instalar",
        "configuração", "configurar"
    ],
    "Rede e conectividade": [
        "wi-fi", "wifi", "conectividade",
        "roteador", "conexão"
    ]
}


# =============================================================================
# CARREGAMENTO E EXPLORAÇÃO INICIAL
# =============================================================================

def carregar_dados(caminho):
    """Carrega os tickets e verifica a estrutura mínima esperada."""

    df = pd.read_csv(caminho, encoding="utf-8")

    colunas_obrigatorias = {"ticket_id", "subject", "body"}
    colunas_ausentes = colunas_obrigatorias.difference(df.columns)

    if colunas_ausentes:
        raise ValueError(
            f"Colunas ausentes no CSV: {sorted(colunas_ausentes)}"
        )

    if df["ticket_id"].duplicated().any():
        raise ValueError("A coluna ticket_id contém identificadores duplicados.")

    if df["body"].isna().any():
        raise ValueError("Existem tickets sem body; verifique os dados de entrada.")

    return df


def explorar_dados(df):
    """Apresenta estatísticas descritivas iniciais dos tickets."""

    print("\n=== VISÃO GERAL ===")
    print(df.head())
    print(f"\nDimensões do dataset: {df.shape}")
    print(f"Total de tickets: {len(df)}")
    print(f"Assuntos distintos: {df['subject'].nunique()}")
    print(f"Assuntos ausentes: {df['subject'].isna().sum()}")
    print(
        "Assuntos distintos incluindo valores ausentes: "
        f"{df['subject'].nunique(dropna=False)}"
    )

    print("\n=== FREQUÊNCIA DOS ASSUNTOS ===")
    print(df["subject"].value_counts(dropna=False))

    print("\n=== FREQUÊNCIA DOS CORPOS ===")
    print(df["body"].value_counts(dropna=False))

    tickets_sem_assunto = df[df["subject"].isna()]
    print(f"\nTickets sem subject: {len(tickets_sem_assunto)}")

    tamanhos_textos = pd.DataFrame({
        "subject_length": df["subject"].str.len(),
        "body_length": df["body"].str.len()
    })

    print("\n=== TAMANHO DOS TEXTOS ===")
    print(tamanhos_textos.describe())

    return tamanhos_textos


# =============================================================================
# SIMILARIDADE LEXICAL
# =============================================================================

def calcular_similaridades(df, coluna_texto):
    """Calcula TF-IDF e similaridade de cosseno entre os tickets."""

    vectorizer = TfidfVectorizer()
    matriz_tfidf = vectorizer.fit_transform(df[coluna_texto])

    matriz_similaridade = cosine_similarity(matriz_tfidf)
    indices_pares = np.triu_indices_from(matriz_similaridade, k=1)
    similaridades = matriz_similaridade[indices_pares]

    print(f"\n=== MATRIZ TF-IDF: {coluna_texto.upper()} ===")
    print(f"Dimensões: {matriz_tfidf.shape}")
    print(f"Quantidade de termos no vocabulário: {len(vectorizer.vocabulary_)}")
    print(f"Dimensões da matriz de similaridade: {matriz_similaridade.shape}")

    return vectorizer, matriz_tfidf, indices_pares, similaridades


def analisar_distribuicao_similaridades(similaridades, nome_analise):
    """Apresenta estatísticas e histograma das similaridades."""

    total_pares = len(similaridades)

    print(f"\n=== DISTRIBUIÇÃO DAS SIMILARIDADES: {nome_analise.upper()} ===")
    print(f"Total de pares possíveis: {total_pares}")

    for limiar in LIMIARES_ANALISE:
        quantidade = np.count_nonzero(similaridades > limiar)
        percentual = quantidade / total_pares * 100 if total_pares else 0

        print(
            f"> {limiar}: {quantidade} pares "
            f"({percentual:.2f}%)"
        )

    if total_pares:
        print(f"Assimetria: {skew(similaridades):.4f}")
        print(f"Excesso de curtose: {kurtosis(similaridades):.4f}")
        print(f"Média: {np.mean(similaridades):.4f}")
        print(f"Mediana: {np.median(similaridades):.4f}")
        print(
            "Moda: "
            f"{mode(similaridades, keepdims=True).mode[0]:.4f}"
        )

    plt.figure(figsize=(10, 5))
    plt.hist(similaridades, bins=50, edgecolor="black")
    plt.title(f"Distribuição da Similaridade de Cosseno — {nome_analise}")
    plt.xlabel("Similaridade de Cosseno")
    plt.ylabel("Frequência de pares")
    plt.tight_layout()
    plt.show()


def criar_pares_similares(
    df, coluna_texto, indices_pares, similaridades, limiar
):
    """Cria um DataFrame com os pares de tickets acima do limiar."""

    mascara = similaridades > limiar
    posicoes_1 = indices_pares[0][mascara]
    posicoes_2 = indices_pares[1][mascara]

    pares = pd.DataFrame({
        "ticket_id_1": df.iloc[posicoes_1]["ticket_id"].to_numpy(),
        "ticket_id_2": df.iloc[posicoes_2]["ticket_id"].to_numpy(),
        "similaridade": similaridades[mascara],
        f"{coluna_texto}_1": df.iloc[posicoes_1][coluna_texto].to_numpy(),
        f"{coluna_texto}_2": df.iloc[posicoes_2][coluna_texto].to_numpy()
    })

    pares = pares.sort_values(
        by="similaridade",
        ascending=False
    ).reset_index(drop=True)

    print(f"\nPares com similaridade > {limiar}: {len(pares)}")

    return pares


# =============================================================================
# GRAFOS E GRUPOS
# =============================================================================

def construir_grupos(pares, df, coluna_texto):
    """Constrói o grafo e organiza seus cliques máximos como grupos."""

    grafo = nx.from_pandas_edgelist(
        pares,
        source="ticket_id_1",
        target="ticket_id_2",
        edge_attr="similaridade",
        create_using=nx.Graph()
    )

    texto_por_id = df.set_index("ticket_id")[coluna_texto].to_dict()
    grupos = []

    for grupo_id, clique in enumerate(nx.find_cliques(grafo), start=1):
        ticket_ids = sorted(clique)

        tickets = [
            {
                "ticket_id": ticket_id,
                coluna_texto: texto_por_id[ticket_id]
            }
            for ticket_id in ticket_ids
        ]

        similaridades_grupo = {
            (id_1, id_2): grafo[id_1][id_2]["similaridade"]
            for id_1, id_2 in combinations(ticket_ids, 2)
        }

        grupos.append({
            "grupo_id": grupo_id,
            "ticket_ids": ticket_ids,
            "tickets": tickets,
            "similaridades": similaridades_grupo
        })

    return grafo, grupos


def resumir_grupos(grupos, total_tickets, nome_analise):
    """Apresenta a quantidade e a distribuição dos grupos."""

    distribuicao = Counter(
        len(grupo["ticket_ids"]) for grupo in grupos
    )

    tickets_agrupados = {
        ticket_id
        for grupo in grupos
        for ticket_id in grupo["ticket_ids"]
    }

    print(f"\n=== GRUPOS: {nome_analise.upper()} ===")
    print(f"Quantidade de grupos: {len(grupos)}")
    print(f"Tickets distintos agrupados: {len(tickets_agrupados)}")
    print(f"Tickets fora dos grupos: {total_tickets - len(tickets_agrupados)}")
    print("Distribuição dos grupos:")

    for tamanho, quantidade in sorted(distribuicao.items()):
        print(f"{tamanho} tickets: {quantidade} grupos")


def exibir_grupos(grupos, coluna_texto, mostrar_similaridades=False):
    """Exibe os tickets, palavras comuns e, opcionalmente, similaridades."""

    for grupo in grupos:
        print(f"\n{'=' * 70}")
        print(f"GRUPO {grupo['grupo_id']}")
        print(f"Tickets: {grupo['ticket_ids']}")
        print(f"Quantidade: {len(grupo['ticket_ids'])}")

        if mostrar_similaridades:
            print("\nSimilaridades:")
            for par, valor in grupo["similaridades"].items():
                print(f"{par[0]} - {par[1]}: {valor:.4f}")

        print("\nTickets:")
        for ticket in grupo["tickets"]:
            print(f"\nTicket ID: {ticket['ticket_id']}")
            print(ticket[coluna_texto])

        if "palavras_comuns" in grupo:
            print(f"\nPalavras em comum: {grupo['palavras_comuns']}")

        if "termos_informativos" in grupo:
            print("\nTermos mais informativos:")
            for termo, peso in grupo["termos_informativos"][:10]:
                print(f"  {termo}: {peso:.4f}")


def exibir_termos_grupos(grupos, limite_termos=None):
    """Exibe palavras comuns e termos informativos de cada grupo."""

    for grupo in grupos:
        print(f"\\nGrupo {grupo['grupo_id']}")
        print(f"Tickets: {grupo['ticket_ids']}")
        print(f"Palavras em comum: {grupo.get('palavras_comuns', [])}")
        print("Termos mais informativos:")

        termos = grupo.get("termos_informativos", [])
        if limite_termos is not None:
            termos = termos[:limite_termos]

        for termo, peso in termos:
            print(f"  {termo}: {peso:.4f}")


def plotar_grafo(grafo, nome_analise, limiar):
    """Desenha o grafo de similaridade entre tickets."""

    if grafo.number_of_nodes() == 0:
        print(f"\nGrafo vazio para {nome_analise}; visualização ignorada.")
        return

    posicoes = nx.spring_layout(grafo, seed=SEMENTE_LAYOUT_GRAFO)

    plt.figure(figsize=(14, 10))
    nx.draw_networkx_edges(grafo, posicoes, alpha=0.5, width=1.5)
    nx.draw_networkx_nodes(
        grafo,
        posicoes,
        node_size=800,
        node_color="lightblue"
    )
    nx.draw_networkx_labels(grafo, posicoes, font_size=9)

    rotulos_arestas = nx.get_edge_attributes(grafo, "similaridade")
    nx.draw_networkx_edge_labels(
        grafo,
        posicoes,
        edge_labels={
            par: f"{valor:.2f}"
            for par, valor in rotulos_arestas.items()
        },
        font_size=8
    )

    plt.title(
        f"Grafo de similaridade entre tickets "
        f"({nome_analise} TF-IDF > {limiar})"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# =============================================================================
# EXTRAÇÃO E ANÁLISE DE TERMOS
# =============================================================================

def extrair_termos_informativos(
    grupos,
    df,
    vectorizer,
    matriz_tfidf,
    coluna_texto,
    termos_excluidos=None
):
    """Extrai palavras comuns e calcula seu TF-IDF médio em cada grupo."""

    termos_excluidos = termos_excluidos or set()
    analisar_texto = vectorizer.build_analyzer()

    posicao_por_id = {
        ticket_id: posicao
        for posicao, ticket_id in enumerate(df["ticket_id"])
    }

    indice_por_termo = vectorizer.vocabulary_

    for grupo in grupos:
        conjuntos_palavras = [
            set(analisar_texto(ticket[coluna_texto]))
            for ticket in grupo["tickets"]
        ]

        palavras_comuns = (
            set.intersection(*conjuntos_palavras)
            if conjuntos_palavras else set()
        )

        grupo["palavras_comuns"] = sorted(palavras_comuns)

        posicoes = [
            posicao_por_id[ticket_id]
            for ticket_id in grupo["ticket_ids"]
        ]

        relevancia = {}

        for termo in palavras_comuns:
            if termo in termos_excluidos:
                continue

            indice_termo = indice_por_termo.get(termo)
            if indice_termo is None:
                continue

            peso_medio = matriz_tfidf[posicoes, indice_termo].mean()
            relevancia[termo] = float(peso_medio)

        grupo["termos_informativos"] = sorted(
            relevancia.items(),
            key=lambda item: item[1],
            reverse=True
        )

    return grupos


def contar_termos_por_grupo(
    grupos,
    termos_ignorados=None,
    limite_por_grupo=None
):
    """Conta em quantos grupos cada termo aparece."""

    termos_ignorados = termos_ignorados or set()
    frequencia = Counter()

    for grupo in grupos:
        termos = [
            termo
            for termo, _ in grupo["termos_informativos"]
            if termo not in termos_ignorados
        ]

        if limite_por_grupo is not None:
            termos = termos[:limite_por_grupo]

        frequencia.update(set(termos))

    return frequencia


def calcular_importancia_media(grupos):
    """Calcula o peso TF-IDF médio de cada termo entre os grupos."""

    pesos_por_termo = {}

    for grupo in grupos:
        for termo, peso in grupo["termos_informativos"]:
            pesos_por_termo.setdefault(termo, []).append(peso)

    return {
        termo: np.mean(pesos)
        for termo, pesos in pesos_por_termo.items()
    }


def plotar_termos(frequencia, titulo, eixo_x, quantidade=QUANTIDADE_TERMOS_GRAFICO):
    """Plota os termos mais frequentes ou mais importantes."""

    principais = sorted(
        frequencia.items(),
        key=lambda item: item[1],
        reverse=True
    )[:quantidade]

    if not principais:
        print(f"\nNenhum termo disponível para o gráfico: {titulo}")
        return

    termos = [termo for termo, _ in principais]
    valores = [valor for _, valor in principais]

    plt.figure(figsize=(10, 7))
    plt.barh(termos[::-1], valores[::-1])
    plt.xlabel(eixo_x)
    plt.ylabel("Termos")
    plt.title(titulo)
    plt.tight_layout()
    plt.show()


def resumir_termos(grupos, prefixo):
    """Resume recorrência e TF-IDF médio dos termos por campo textual."""

    pesos_por_termo = {}

    for grupo in grupos:
        for termo, peso in grupo["termos_informativos"]:
            pesos_por_termo.setdefault(termo, []).append(peso)

    return pd.DataFrame([
        {
            "termo": termo,
            f"grupos_{prefixo}": len(pesos),
            f"tfidf_{prefixo}": np.mean(pesos)
        }
        for termo, pesos in pesos_por_termo.items()
    ])


def analisar_termos_conjuntamente(grupos_body, grupos_subject):
    """Combina recorrência e importância dos termos de body e subject."""

    resumo_body = resumir_termos(grupos_body, "body")
    resumo_subject = resumir_termos(grupos_subject, "subject")

    analise = resumo_body.merge(
        resumo_subject,
        on="termo",
        how="outer"
    ).fillna(0)

    analise["recorrencia_total"] = (
        analise["grupos_body"] + analise["grupos_subject"]
    )

    analise["importancia_media"] = (
        analise[["tfidf_body", "tfidf_subject"]]
        .replace(0, np.nan)
        .mean(axis=1)
        .fillna(0)
    )

    print("\n=== TERMOS MAIS RECORRENTES ===")
    print(
        analise.sort_values(
            "recorrencia_total",
            ascending=False
        ).head(40).to_string(index=False)
    )

    print("\n=== TERMOS MAIS IMPORTANTES ===")
    print(
        analise.sort_values(
            "importancia_media",
            ascending=False
        ).head(40).to_string(index=False)
    )

    return analise


# =============================================================================
# VALIDAÇÃO EXPLORATÓRIA DE CATEGORIAS CANDIDATAS
# =============================================================================

def preparar_texto_combinado(df):
    """Combina subject e body em texto minúsculo para busca lexical."""

    return (
        df["subject"].fillna("") + " " +
        df["body"].fillna("")
    ).str.lower()


def buscar_tickets_por_termos(
    df,
    texto_combinado,
    termos_por_classe,
    limite_por_classe=None,
    limite_corpo=None
):
    """Localiza tickets que contêm ao menos um termo de cada classe."""

    for classe, termos in termos_por_classe.items():
        mascara = texto_combinado.apply(
            lambda texto: any(termo in texto for termo in termos)
        )

        tickets_encontrados = df.loc[
            mascara,
            ["ticket_id", "subject", "body"]
        ]

        if limite_por_classe is not None:
            exemplos = tickets_encontrados.head(limite_por_classe)
        else:
            exemplos = tickets_encontrados

        print("\n" + "=" * 90)
        print(f"CLASSE: {classe}")
        print(f"Tickets encontrados: {len(tickets_encontrados)}")

        for _, ticket in exemplos.iterrows():
            corpo = str(ticket["body"])

            if limite_corpo is not None:
                corpo = corpo[:limite_corpo]

            print(f"\nTicket ID: {ticket['ticket_id']}")
            print(f"Subject: {ticket['subject']}")
            print(f"Body: {corpo}")


# =============================================================================
# EXECUÇÃO
# =============================================================================

def executar_analise():
    """Executa o fluxo completo da análise exploratória lexical."""

    df = carregar_dados(CAMINHO_CSV)
    explorar_dados(df)

    # -------------------------------------------------------------------------
    # Análise lexical do body
    # -------------------------------------------------------------------------

    (
        vectorizer_body,
        matriz_tfidf_body,
        indices_body,
        similaridades_body
    ) = calcular_similaridades(df, "body")

    analisar_distribuicao_similaridades(
        similaridades_body,
        "Body"
    )

    pares_body = criar_pares_similares(
        df,
        "body",
        indices_body,
        similaridades_body,
        LIMIAR_GRUPOS
    )

    grafo_body, grupos_body = construir_grupos(
        pares_body,
        df,
        "body"
    )

    resumir_grupos(grupos_body, len(df), "Body")
    exibir_grupos(grupos_body, "body", mostrar_similaridades=True)
    plotar_grafo(grafo_body, "Body", LIMIAR_GRUPOS)

    grupos_body = extrair_termos_informativos(
        grupos_body,
        df,
        vectorizer_body,
        matriz_tfidf_body,
        "body",
        STOPWORDS_BODY
    )

    exibir_termos_grupos(
        grupos_body,
        limite_termos=QUANTIDADE_TERMOS_POR_GRUPO
    )

    frequencia_body = contar_termos_por_grupo(
        grupos_body,
        TERMOS_IGNORADOS_BODY,
        limite_por_grupo=QUANTIDADE_TERMOS_POR_GRUPO
    )

    plotar_termos(
        dict(frequencia_body.most_common(QUANTIDADE_TERMOS_GRAFICO)),
        "Termos mais recorrentes entre os grupos de Body",
        "Quantidade de grupos"
    )

    importancia_body = calcular_importancia_media(grupos_body)

    plotar_termos(
        importancia_body,
        "Termos mais importantes nos grupos de Body",
        "Peso TF-IDF médio"
    )

    # -------------------------------------------------------------------------
    # Análise lexical do subject
    # -------------------------------------------------------------------------

    df_subject = df.dropna(subset=["subject"]).copy()

    (
        vectorizer_subject,
        matriz_tfidf_subject,
        indices_subject,
        similaridades_subject
    ) = calcular_similaridades(df_subject, "subject")

    analisar_distribuicao_similaridades(
        similaridades_subject,
        "Subject"
    )

    pares_subject = criar_pares_similares(
        df_subject,
        "subject",
        indices_subject,
        similaridades_subject,
        LIMIAR_GRUPOS
    )

    print("\nPares similares de Subject:")
    print(pares_subject.to_string(index=False))

    grafo_subject, grupos_subject = construir_grupos(
        pares_subject,
        df_subject,
        "subject"
    )

    resumir_grupos(
        grupos_subject,
        len(df_subject),
        "Subject"
    )

    grupos_subject = extrair_termos_informativos(
        grupos_subject,
        df_subject,
        vectorizer_subject,
        matriz_tfidf_subject,
        "subject"
    )

    exibir_termos_grupos(grupos_subject)
    plotar_grafo(grafo_subject, "Subject", LIMIAR_GRUPOS)

    importancia_subject = calcular_importancia_media(grupos_subject)

    plotar_termos(
        importancia_subject,
        "Termos mais importantes nos grupos de Subject",
        "Peso TF-IDF médio"
    )

    frequencia_subject = contar_termos_por_grupo(
        grupos_subject,
        TERMOS_IGNORADOS_SUBJECT
    )

    plotar_termos(
        dict(frequencia_subject.most_common(QUANTIDADE_TERMOS_GRAFICO)),
        "Termos mais recorrentes entre os grupos de Subject",
        "Quantidade de grupos"
    )

    # -------------------------------------------------------------------------
    # Análise lexical conjunta
    # -------------------------------------------------------------------------

    analise_lexical = analisar_termos_conjuntamente(
        grupos_body,
        grupos_subject
    )

    # -------------------------------------------------------------------------
    # Busca exploratória de tickets para validação das categorias
    # -------------------------------------------------------------------------

    texto_tickets = preparar_texto_combinado(df)

    buscar_tickets_por_termos(
        df,
        texto_tickets,
        TERMOS_CLASSES,
        limite_por_classe=4,
        limite_corpo=500
    )

    buscar_tickets_por_termos(
        df,
        texto_tickets,
        TERMOS_VALIDACAO,
        limite_corpo=350
    )

    return {
        "df": df,
        "body": {
            "vectorizer": vectorizer_body,
            "matriz_tfidf": matriz_tfidf_body,
            "similaridades": similaridades_body,
            "pares": pares_body,
            "grafo": grafo_body,
            "grupos": grupos_body
        },
        "subject": {
            "df": df_subject,
            "vectorizer": vectorizer_subject,
            "matriz_tfidf": matriz_tfidf_subject,
            "similaridades": similaridades_subject,
            "pares": pares_subject,
            "grafo": grafo_subject,
            "grupos": grupos_subject
        },
        "analise_lexical": analise_lexical
    }


if __name__ == "__main__":
    resultados = executar_analise()
