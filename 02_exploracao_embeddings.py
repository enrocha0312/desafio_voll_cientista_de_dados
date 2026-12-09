# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 14:55:20 2026

@author: nepor
"""


# -*- coding: utf-8 -*-
"""
Análise exploratória de similaridade semântica dos tickets.

Etapas:
1. Preparação dos textos.
2. Geração de embeddings multilíngues.
3. Análise da distribuição das similaridades.
4. Formação de grupos por componentes conexos.
5. Análise de centralidade e comunidades.
6. Avaliação da coesão semântica e identificação de outliers.
"""

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from scipy.stats import kurtosis, skew
from sentence_transformers import SentenceTransformer


# =============================================================================
# CONFIGURAÇÕES
# =============================================================================

DIRETORIO_DADOS = Path(r"D:\Codigos_VSCODE\desafio_voll")
CAMINHO_CSV = DIRETORIO_DADOS / "classificacao_atendimento.csv"

NOME_MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
LIMIARES_ANALISE = (0.70, 0.75, 0.80, 0.85)
LIMIAR_GRAFO = 0.85

TAMANHO_LOTE = 32
SEMENTE_LAYOUT_GRAFO = 42


# =============================================================================
# CARREGAMENTO E PREPARAÇÃO DOS DADOS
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
        raise ValueError("Existem tickets sem body.")

    return df


def preparar_textos(df):
    """Combina assunto e corpo em um único texto por ticket."""

    df = df.copy()

    df["texto_completo"] = (
        df["subject"].fillna("").str.strip() + ". " +
        df["body"].fillna("").str.strip()
    ).str.strip()

    return df


# =============================================================================
# GERAÇÃO DE EMBEDDINGS E SIMILARIDADE
# =============================================================================

def gerar_embeddings(textos, nome_modelo, tamanho_lote):
    """Gera embeddings normalizados para os textos dos tickets."""

    modelo = SentenceTransformer(nome_modelo)

    embeddings = modelo.encode(
        textos,
        batch_size=tamanho_lote,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print(f"Dimensões dos embeddings: {embeddings.shape}")

    return modelo, embeddings


def calcular_similaridade_semantica(embeddings):
    """Calcula a matriz de similaridade de cosseno entre os embeddings."""

    similaridade = embeddings @ embeddings.T

    print(f"\nDimensões da matriz de similaridade: {similaridade.shape}")
    print("Primeiros valores da matriz:")
    print(similaridade[:5, :5])

    return similaridade


# =============================================================================
# ANÁLISE DA DISTRIBUIÇÃO DAS SIMILARIDADES
# =============================================================================

def analisar_distribuicao(similaridade):
    """Calcula estatísticas, percentis e plota a distribuição."""

    indices_pares = np.triu_indices_from(similaridade, k=1)
    similaridades_pares = similaridade[indices_pares]

    print(f"\nQuantidade de pares: {len(similaridades_pares)}")
    print(f"Média: {np.mean(similaridades_pares):.4f}")
    print(f"Mediana: {np.median(similaridades_pares):.4f}")
    print(f"Desvio padrão: {np.std(similaridades_pares):.4f}")
    print(f"Mínimo: {np.min(similaridades_pares):.4f}")
    print(f"Máximo: {np.max(similaridades_pares):.4f}")

    print("\nPercentis:")
    for percentil in (10, 25, 50, 75, 90, 95, 99):
        valor = np.percentile(similaridades_pares, percentil)
        print(f"{percentil}%: {valor:.4f}")

    print(f"\nAssimetria: {skew(similaridades_pares):.4f}")
    print(f"Curtose: {kurtosis(similaridades_pares):.4f}")

    plt.figure(figsize=(10, 5))
    plt.hist(similaridades_pares, bins=40, edgecolor="black")
    plt.title("Distribuição da Similaridade Semântica entre Tickets")
    plt.xlabel("Similaridade de Cosseno")
    plt.ylabel("Frequência")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()

    return similaridades_pares


def analisar_limiares(similaridades_pares, limiares):
    """Conta os pares que superam cada limiar de similaridade."""

    total_pares = len(similaridades_pares)

    for limiar in limiares:
        quantidade = np.count_nonzero(similaridades_pares > limiar)
        percentual = quantidade / total_pares * 100

        print(
            f"Limiar: {limiar:.2f} | "
            f"Pares: {quantidade} | "
            f"Percentual: {percentual:.2f}%"
        )



# =============================================================================
# GRAFOS E COMPONENTES CONEXOS
# =============================================================================


def construir_grafo(similaridade, limiar):
    """Cria um grafo com arestas ponderadas pela similaridade semântica."""

    grafo = nx.Graph()
    grafo.add_nodes_from(range(similaridade.shape[0]))

    linha, coluna = np.where(
        np.triu(similaridade > limiar, k=1)
    )

    arestas = [
        (i, j, {"similaridade": float(similaridade[i, j])})
        for i, j in zip(linha, coluna)
    ]

    grafo.add_edges_from(arestas)

    return grafo



def identificar_componentes(grafo):
    """Retorna componentes conexos com pelo menos dois tickets."""

    return [
        componente
        for componente in nx.connected_components(grafo)
        if len(componente) > 1
    ]


def analisar_grafos_por_limiar(similaridade, limiares):
    """Constrói e resume os grafos para diferentes limiares."""

    grafos = {}
    grupos_por_limiar = {}

    for limiar in limiares:
        grafo = construir_grafo(similaridade, limiar)
        grupos = identificar_componentes(grafo)

        tickets_agrupados = sum(
            len(grupo) for grupo in grupos
        )

        tamanhos_grupos = sorted(
            (len(grupo) for grupo in grupos),
            reverse=True
        )

        print(f"\nLimiar: {limiar}")
        print(f"Quantidade de grupos: {len(grupos)}")
        print(f"Tickets agrupados: {tickets_agrupados}")
        print(f"Tickets isolados: {grafo.number_of_nodes() - tickets_agrupados}")
        print(f"Maior grupo: {max(tamanhos_grupos, default=0)}")
        print(f"Tamanhos dos grupos: {tamanhos_grupos}")

        grafos[limiar] = grafo
        grupos_por_limiar[limiar] = grupos

    return grafos, grupos_por_limiar


# =============================================================================
# CENTRALIDADE E INSPEÇÃO DOS TICKETS
# =============================================================================

def analisar_centralidade(grafo, grupos, df, quantidade=15):
    """Identifica os tickets mais conectados no maior componente."""

    if not grupos:
        raise ValueError(
            "Não há componentes com mais de um ticket para analisar."
        )

    maior_grupo = max(grupos, key=len)
    subgrafo = grafo.subgraph(maior_grupo).copy()

    graus = sorted(
        subgrafo.degree(),
        key=lambda item: item[1],
        reverse=True
    )

    print(f"\nTickets no maior componente: {len(maior_grupo)}")
    print("\nTickets com maior grau:")

    for indice, grau in graus[:quantidade]:
        ticket_id = df.iloc[indice]["ticket_id"]
        print(f"Ticket {ticket_id} | Grau: {grau}")

    return maior_grupo, subgrafo, graus


def inspecionar_tickets(graus, df, quantidade=10):
    """Seleciona tickets centrais e periféricos para inspeção."""

    indices_centrais = [
        indice for indice, _ in graus[:quantidade]
    ]

    indices_perifericos = [
        indice
        for indice, grau in graus
        if grau == 1
    ][:quantidade]

    indices_inspecao = indices_centrais + indices_perifericos

    amostra = df.iloc[indices_inspecao][
        ["ticket_id", "subject", "body"]
    ].copy()

    amostra["body"] = amostra["body"].str.slice(0, 500)

    print("\n=== TICKETS CENTRAIS E PERIFÉRICOS ===")
    print(amostra.to_string(index=False))

    return indices_centrais, indices_perifericos


def comparar_tickets_perifericos(
    indices_perifericos,
    grafo,
    similaridade,
    df
):
    """Exibe cada ticket periférico e seu único vizinho."""

    for indice in indices_perifericos:
        vizinho = next(grafo.neighbors(indice))

        ticket = df.iloc[indice]
        ticket_vizinho = df.iloc[vizinho]

        valor_similaridade = similaridade[indice, vizinho]

        print(f"\nTicket: {ticket['ticket_id']}")
        print(f"Assunto: {ticket['subject']}")

        print(f"Conectado a: {ticket_vizinho['ticket_id']}")
        print(f"Assunto do vizinho: {ticket_vizinho['subject']}")

        print(f"Similaridade: {valor_similaridade:.4f}")
        print("-" * 60)


def exibir_tickets_especificos(ticket_ids, df):
    """Exibe o conteúdo de tickets selecionados pelo identificador."""

    for ticket_id in ticket_ids:
        registros = df.loc[df["ticket_id"] == ticket_id]

        if registros.empty:
            print(f"\nTicket {ticket_id} não encontrado.")
            continue

        registro = registros.iloc[0]

        print(f"\nTicket: {ticket_id}")
        print(f"Assunto: {registro['subject']}")
        print(f"Corpo:\n{registro['body']}")
        print("-" * 80)



# =============================================================================
# DETECÇÃO DE COMUNIDADES — GREEDY MODULARITY
# =============================================================================

def detectar_comunidades(subgrafo):
    """Detecta comunidades usando Greedy Modularity e calcula modularidade."""

    for origem, destino in subgrafo.edges():
        subgrafo[origem][destino]["weight"] = float(
            subgrafo[origem][destino]["similaridade"]
        )

    comunidades = list(
        nx.community.greedy_modularity_communities(
            subgrafo,
            weight="weight"
        )
    )

    comunidades = sorted(
        comunidades,
        key=len,
        reverse=True
    )

    modularidade = nx.community.modularity(
        subgrafo,
        comunidades,
        weight="weight"
    )

    print(f"\nQuantidade de comunidades: {len(comunidades)}")
    print(f"Modularidade: {modularidade:.4f}")

    print("\nTamanho das comunidades:")
    for indice, comunidade in enumerate(comunidades, start=1):
        print(f"Comunidade {indice}: {len(comunidade)} tickets")

    return comunidades, modularidade


# =============================================================================
# VISUALIZAÇÃO DAS COMUNIDADES
# =============================================================================

def plotar_distribuicao_comunidades(comunidades, modularidade):
    """Plota o tamanho das comunidades e a modularidade geral."""

    tamanhos = [len(comunidade) for comunidade in comunidades]
    indices = range(1, len(tamanhos) + 1)

    fig, eixo_tamanhos = plt.subplots(figsize=(9, 5))

    eixo_tamanhos.bar(
        indices,
        tamanhos,
        alpha=0.75,
        label="Quantidade de tickets"
    )

    eixo_tamanhos.set_xlabel("Comunidade")
    eixo_tamanhos.set_ylabel("Quantidade de tickets")
    eixo_tamanhos.set_xticks(list(indices))

    eixo_modularidade = eixo_tamanhos.twinx()
    eixo_modularidade.axhline(
        y=modularidade,
        linestyle="--",
        label=f"Modularidade = {modularidade:.3f}"
    )
    eixo_modularidade.set_ylabel("Modularidade")
    eixo_modularidade.set_ylim(0, 1)

    plt.title("Comunidades detectadas — Greedy Modularity")
    fig.tight_layout()
    plt.show()


def plotar_grafo_comunidades(
    subgrafo,
    comunidades,
    modularidade,
    df
):
    """Visualiza o grafo, destacando os nós de cada comunidade."""

    posicoes = nx.spring_layout(
        subgrafo,
        weight="weight",
        seed=SEMENTE_LAYOUT_GRAFO,
        k=0.8,
        iterations=100
    )

    rotulos = {
        indice: str(df.iloc[indice]["ticket_id"])
        for indice in subgrafo.nodes()
    }

    plt.figure(figsize=(18, 14))

    nx.draw_networkx_edges(
        subgrafo,
        posicoes,
        alpha=0.25,
        width=0.7,
        edge_color="gray"
    )

    for indice, comunidade in enumerate(comunidades, start=1):
        nx.draw_networkx_nodes(
            subgrafo,
            posicoes,
            nodelist=list(comunidade),
            node_size=180,
            label=f"Comunidade {indice} ({len(comunidade)} tickets)"
        )

    nx.draw_networkx_labels(
        subgrafo,
        posicoes,
        labels=rotulos,
        font_size=6
    )

    quantidade_tickets = subgrafo.number_of_nodes()

    plt.title(
        f"Comunidades semânticas — Greedy Modularity\n"
        f"{quantidade_tickets} tickets | "
        f"{len(comunidades)} comunidades | "
        f"Modularidade: {modularidade:.3f}"
    )

    plt.legend(scatterpoints=1)
    plt.axis("off")
    plt.tight_layout()
    plt.show()


# =============================================================================
# INSPEÇÃO DOS ASSUNTOS POR COMUNIDADE
# =============================================================================

def exibir_assuntos_comunidades(comunidades, df):
    """Lista os assuntos dos tickets de cada comunidade."""

    for indice, comunidade in enumerate(comunidades, start=1):
        print(f"\n{'=' * 70}")
        print(f"COMUNIDADE {indice} — {len(comunidade)} TICKETS")
        print("=" * 70)

        for posicao in sorted(comunidade):
            registro = df.iloc[posicao]

            print(
                f"Ticket {registro['ticket_id']} | "
                f"{registro['subject']}"
            )


# =============================================================================
# COESÃO SEMÂNTICA DAS COMUNIDADES
# =============================================================================

def separar_similaridades_internas_externas(
    comunidades,
    similaridade
):
    """Separa similaridades entre pares da mesma comunidade e de comunidades distintas."""

    similaridades_internas = []
    similaridades_externas = []

    for indice_i, comunidade_i in enumerate(comunidades):
        indices_i = sorted(comunidade_i)

        for indice_j in range(indice_i, len(comunidades)):
            indices_j = sorted(comunidades[indice_j])

            matriz = similaridade[
                np.ix_(indices_i, indices_j)
            ]

            if indice_i == indice_j:
                valores = matriz[
                    np.triu_indices(len(indices_i), k=1)
                ]
                similaridades_internas.extend(valores)
            else:
                similaridades_externas.extend(matriz.flatten())

    return (
        np.asarray(similaridades_internas),
        np.asarray(similaridades_externas)
    )


def exibir_estatisticas_similaridade(
    similaridades_internas,
    similaridades_externas
):
    """Apresenta estatísticas das similaridades internas e externas."""

    if len(similaridades_internas):
        print("\nSIMILARIDADE INTERNA")
        print(f"Média: {np.mean(similaridades_internas):.4f}")
        print(f"Mediana: {np.median(similaridades_internas):.4f}")
    else:
        print("\nNão há pares internos para calcular.")

    if len(similaridades_externas):
        print("\nSIMILARIDADE EXTERNA")
        print(f"Média: {np.mean(similaridades_externas):.4f}")
        print(f"Mediana: {np.median(similaridades_externas):.4f}")
    else:
        print("\nNão há pares externos para calcular.")


def analisar_coesao_comunidades(comunidades, similaridade):
    """Calcula estatísticas de similaridade para cada comunidade."""

    for indice, comunidade in enumerate(comunidades, start=1):
        indices = sorted(comunidade)

        matriz = similaridade[
            np.ix_(indices, indices)
        ]

        valores = matriz[
            np.triu_indices(len(indices), k=1)
        ]

        print(f"\nComunidade {indice} — {len(indices)} tickets")
        print(f"Pares analisados: {len(valores)}")

        if not len(valores):
            print("Não há pares distintos para calcular a coesão.")
            continue

        print(f"Média: {np.mean(valores):.4f}")
        print(f"Mediana: {np.median(valores):.4f}")
        print(f"Desvio-padrão: {np.std(valores):.4f}")
        print(f"Mínimo: {np.min(valores):.4f}")
        print(f"Máximo: {np.max(valores):.4f}")


# =============================================================================
# IDENTIFICAÇÃO DE OUTLIERS
# =============================================================================

def exibir_pares_menos_semelhantes(
    comunidades,
    similaridade,
    df,
    quantidade=5
):
    """Exibe os pares menos semelhantes dentro de cada comunidade."""

    for indice, comunidade in enumerate(comunidades, start=1):
        indices = sorted(comunidade)

        matriz = similaridade[
            np.ix_(indices, indices)
        ]

        linha, coluna = np.triu_indices(len(indices), k=1)

        pares = sorted(
            [
                (matriz[a, b], indices[a], indices[b])
                for a, b in zip(linha, coluna)
            ],
            key=lambda item: item[0]
        )

        print(f"\n{'=' * 70}")
        print(f"COMUNIDADE {indice} — {quantidade} PARES MENOS SEMELHANTES")
        print("=" * 70)

        for valor, indice_a, indice_b in pares[:quantidade]:
            ticket_a = df.iloc[indice_a]
            ticket_b = df.iloc[indice_b]

            print(f"\nSimilaridade: {valor:.4f}")
            print(
                f"Ticket {ticket_a['ticket_id']}: "
                f"{ticket_a['subject']}"
            )
            print(
                f"Ticket {ticket_b['ticket_id']}: "
                f"{ticket_b['subject']}"
            )


# =============================================================================
# DISTRIBUIÇÃO DOS GRAUS DO MAIOR COMPONENTE
# =============================================================================

def analisar_distribuicao_graus(subgrafo):
    """Apresenta estatísticas da conectividade do maior componente."""

    graus = dict(subgrafo.degree())
    distribuicao = Counter(graus.values())
    valores_graus = list(graus.values())

    print(f"\nQuantidade de tickets: {subgrafo.number_of_nodes()}")
    print(f"Quantidade de conexões: {subgrafo.number_of_edges()}")
    print(f"Densidade: {nx.density(subgrafo):.4f}")
    print(f"Grau médio: {np.mean(valores_graus):.4f}")
    print(f"Maior grau: {max(valores_graus)}")

    print("\nDistribuição dos graus:")
    for grau, quantidade in sorted(distribuicao.items()):
        print(f"Grau {grau}: {quantidade} tickets")


# =============================================================================
# EXECUÇÃO
# =============================================================================

def executar_analise():
    """Executa o fluxo completo da análise semântica."""

    # Preparação dos dados
    df = carregar_dados(CAMINHO_CSV)
    df = preparar_textos(df)

    print(df[["ticket_id", "texto_completo"]].head())

    # Embeddings e similaridade
    modelo, embeddings = gerar_embeddings(
        df["texto_completo"].tolist(),
        NOME_MODELO,
        TAMANHO_LOTE
    )

    similaridade = calcular_similaridade_semantica(embeddings)

    # Distribuição das similaridades
    similaridades_pares = analisar_distribuicao(similaridade)

    analisar_limiares(
        similaridades_pares,
        LIMIARES_ANALISE
    )

    # Grafos para os diferentes limiares
    grafos, grupos_por_limiar = analisar_grafos_por_limiar(
        similaridade,
        LIMIARES_ANALISE
    )

    # Análise do grafo escolhido
    grafo = grafos[LIMIAR_GRAFO]
    grupos = grupos_por_limiar[LIMIAR_GRAFO]

    maior_grupo, subgrafo, graus = analisar_centralidade(
        grafo,
        grupos,
        df
    )

    analisar_distribuicao_graus(subgrafo)

    # Inspeção de tickets centrais e periféricos
    _, indices_perifericos = inspecionar_tickets(
        graus,
        df
    )

    comparar_tickets_perifericos(
        indices_perifericos,
        grafo,
        similaridade,
        df
    )

    # Inspeção de tickets selecionados manualmente
    tickets_analise = [1883, 3882, 3923, 1345]

    exibir_tickets_especificos(
        tickets_analise,
        df
    )

    # Detecção e visualização de comunidades
    comunidades, modularidade = detectar_comunidades(
        subgrafo
    )

    plotar_distribuicao_comunidades(
        comunidades,
        modularidade
    )

    plotar_grafo_comunidades(
        subgrafo,
        comunidades,
        modularidade,
        df
    )

    exibir_assuntos_comunidades(
        comunidades,
        df
    )

    # Coesão semântica
    similares_internas, similares_externas = (
        separar_similaridades_internas_externas(
            comunidades,
            similaridade
        )
    )

    exibir_estatisticas_similaridade(
        similares_internas,
        similares_externas
    )

    analisar_coesao_comunidades(
        comunidades,
        similaridade
    )

    # Outliers: pares menos semelhantes dentro das comunidades
    exibir_pares_menos_semelhantes(
        comunidades,
        similaridade,
        df
    )

    return {
        "df": df,
        "modelo": modelo,
        "embeddings": embeddings,
        "similaridade": similaridade,
        "grafos": grafos,
        "grupos_por_limiar": grupos_por_limiar,
        "maior_grupo": maior_grupo,
        "subgrafo": subgrafo,
        "comunidades": comunidades,
        "modularidade": modularidade,
        "similaridades_internas": similares_internas,
        "similaridades_externas": similares_externas
    }


if __name__ == "__main__":
    resultados = executar_analise()
