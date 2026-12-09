# -*- coding: utf-8 -*-
"""
Created on Wed Dec  9 15:05:22 2026

@author: nepor
"""

# -*- coding: utf-8 -*-

import html
import json
import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from groq import Groq
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

DIRETORIO_DADOS = Path(r"D:\Codigos_VSCODE\desafio_voll")

CAMINHO_CSV = DIRETORIO_DADOS / "classificacao_atendimento.csv"
CAMINHO_RESULTADO = DIRETORIO_DADOS / "tickets_rotulados.csv"

NOME_MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
NOME_MODELO_GROQ = "openai/gpt-oss-20b"

LIMIARES_SIMILARIDADE = (0.70, 0.75, 0.80, 0.85)
QUANTIDADES_CLUSTERS = (8, 10, 12, 15)

# A chave deve estar configurada no ambiente como GROQ_API_KEY.
NOME_VARIAVEL_API_KEY = "GROQ_API_KEY"


# ============================================================
# 2. EXPRESSÕES PARA LIMPEZA TEXTUAL
# ============================================================

EXPRESSOES_REMOCAO = [
    # Vocativos compostos
    r"prezado suporte ao cliente de serviços de ti",
    r"prezados suporte ao cliente",
    r"prezado suporte ao cliente",
    r"prezada equipe de suporte",
    r"prezado time de suporte ao cliente",
    r"caro time de suporte ao cliente",
    r"prezado time de suporte de ti",
    r"caro time de suporte de ti",
    r"prezado time de suporte",
    r"caro time de suporte",
    r"prezado atendimento ao cliente",
    r"prezada atendimento ao cliente",
    r"caro suporte ao cliente",
    r"cara equipe de suporte",
    r"prezado time de atendimento",
    r"equipe de atendimento ao cliente",
    r"equipe de atendimento",
    r"equipe de suporte",
    r"time de suporte ao cliente",
    r"time de suporte de ti",
    r"time de suporte",

    # Frases de cortesia iniciais
    r"espero que esta mensagem o encontre bem",
    r"espero que esta mensagem os encontre bem",
    r"espero que este email o encontre bem",
    r"espero que este email os encontre bem",
    r"espero que vocês estejam bem",
    r"espero que esteja tudo bem",

    # Saudações isoladas
    r"\bolá\b",
    r"\bola\b",
    r"\boi\b",
    r"\bsaudações\b",
    r"\bprezados?\b",
    r"\bprezadas?\b",
    r"\bcaros?\b",
    r"\bcaras?\b",
    r"\bestimados?\b",
    r"\bestimadas?\b",

    # Agradecimentos específicos
    r"agradecemos por escolher nossa loja online",
    r"obrigado antecipadamente pela sua assistência",
    r"obrigada antecipadamente pela sua assistência",
    r"obrigado pela sua atenção",
    r"obrigada pela sua atenção",
    r"obrigado pela atenção",
    r"obrigada pela atenção",
    r"obrigado pela assistência",
    r"obrigada pela assistência",
    r"obrigado pelo suporte",
    r"obrigada pelo suporte",
    r"obrigado pela ajuda",
    r"obrigada pela ajuda",
    r"muito obrigado",
    r"muito obrigada",
    r"agradeço antecipadamente",
    r"agradecemos antecipadamente",
    r"agradeço sua ajuda",
    r"agradecemos sua ajuda",
    r"agradeço sua compreensão",
    r"agradecemos sua compreensão",

    # Agradecimentos genéricos
    r"\bagradeço\b",
    r"\bagradecemos\b",
    r"\bobrigado\b",
    r"\bobrigada\b",

    # Fechamentos
    r"com os melhores cumprimentos",
    r"melhores cumprimentos",
    r"\batenciosamente\b",
    r"\bcordialmente\b",
    r"\bcumprimentos\b",
    r"\bgrato\b",
    r"\bgrata\b",

    # Pedidos genéricos de resposta
    r"aguardo sua pronta resposta",
    r"aguardando sua pronta resposta",
    r"aguardo sua resposta",
    r"aguardo seu retorno",
    r"aguardamos sua resposta",
    r"aguardamos retorno",
    r"aguardo retorno",
    r"aguardo uma solução rápida",
    r"sinta-se à vontade para entrar em contato",

    # Introduções genéricas
    r"estou escrevendo para",
    r"estou entrando em contato para",
    r"estou entrando em contato a respeito de",
    r"venho por meio deste",
    r"trazer à sua atenção",
    r"chamar sua atenção",
    r"um ticket que diz respeito a",

    # Frases padronizadas de atendimento
    r"sentimos muito ao saber sobre",
    r"compreendemos sua preocupação",
    r"estamos atualmente investigando o problema",
    r"pedimos desculpas por quaisquer transtornos que isso possa ter ocasionado",
    r"agradecemos sua compreensão",

    # Fórmula de contato completa
    r"se você tiver mais dúvidas,?\s*entre em contato conosco pelo.*?responda este e-mail",

    # Trechos associados a placeholders
    r"meu nome é\s+e atualmente estou supervisionando as operações no escritório de",
    r"este problema foi detectado pela primeira vez em\s*e",
    r"entre em contato comigo pelo\s*.*?para mais discussões",
]

# Compilação única das expressões regulares.
PADROES_REMOCAO = [
    re.compile(expressao)
    for expressao in EXPRESSOES_REMOCAO
]


# ============================================================
# 3. LEITURA E PREPARAÇÃO DOS DADOS
# ============================================================

def carregar_dados(caminho_csv):
    """Carrega os tickets e verifica a estrutura mínima esperada."""

    df = pd.read_csv(caminho_csv, encoding="utf-8")

    colunas_obrigatorias = {"ticket_id", "subject", "body"}
    colunas_ausentes = colunas_obrigatorias - set(df.columns)

    if colunas_ausentes:
        raise ValueError(
            f"Colunas obrigatórias ausentes: {sorted(colunas_ausentes)}"
        )

    if df["ticket_id"].duplicated().any():
        raise ValueError("Existem ticket_id duplicados no arquivo.")

    print(f"Total de tickets: {len(df)}")
    print(df.head())
    df.info()

    return df


def preparar_textos(df):
    """Combina assunto e corpo em uma coluna textual."""

    df = df.copy()

    assunto = df["subject"].fillna("").astype(str).str.strip()
    corpo = df["body"].fillna("").astype(str).str.strip()

    df["texto_completo"] = (assunto + ". " + corpo).str.strip()

    # Texto utilizado posteriormente na anotação pela LLM.
    df["texto"] = (assunto + " " + corpo).str.strip()

    return df


# ============================================================
# 4. LIMPEZA TEXTUAL
# ============================================================

def limpar_texto(texto):
    """Remove elementos padronizados e normaliza o texto."""

    texto = str(texto).lower()
    texto = html.unescape(texto)

    # Remove tags HTML.
    texto = re.sub(r"<[^>]*>", " ", texto)

    # Remove expressões padronizadas.
    for padrao in PADROES_REMOCAO:
        texto = padrao.sub(" ", texto)

    # Preserva pontos e hífens relevantes em versões e identificadores.
    texto = re.sub(r"[^\w\s.-]", " ", texto)

    # Normaliza espaços.
    texto = re.sub(r"\s+", " ", texto)

    # Remove pontos isolados entre palavras.
    texto = re.sub(r"(?<!\w)\.(?!\w)", " ", texto)

    return re.sub(r"\s+", " ", texto).strip()


def aplicar_limpeza(df):
    """Gera a coluna de texto limpo para todos os tickets."""

    df = df.copy()
    df["texto_limpo"] = df["texto_completo"].apply(limpar_texto)

    return df


def comparar_textos(df, ticket_ids):
    """Exibe uma amostra dos textos antes e depois da limpeza."""

    for ticket_id in ticket_ids:
        linha = df.loc[df["ticket_id"] == ticket_id]

        if linha.empty:
            continue

        ticket = linha.iloc[0]

        print(f"\n--- Ticket {ticket_id} ---")
        print("\nORIGINAL:")
        print(ticket["texto_completo"][:1000])

        print("\nLIMPO:")
        print(ticket["texto_limpo"][:1000])
        
# ============================================================
# 5. GERAÇÃO DOS EMBEDDINGS
# ============================================================

def carregar_modelo_semantico(nome_modelo):
    """Carrega o modelo SentenceTransformer."""

    return SentenceTransformer(nome_modelo)


def gerar_embeddings(textos, modelo):
    """Converte os textos em embeddings normalizados."""

    embeddings = modelo.encode(
        textos,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    print("Dimensões dos embeddings:", embeddings.shape)

    return embeddings


# ============================================================
# 6. SIMILARIDADE SEMÂNTICA
# ============================================================

def calcular_similaridade(embeddings):
    """Calcula a matriz de similaridade de cosseno."""

    similaridade = embeddings @ embeddings.T

    print("Dimensões da matriz:", similaridade.shape)
    print("\nEstatísticas da similaridade:")
    print("Mínimo:", similaridade.min())
    print("Máximo:", similaridade.max())
    print("Média:", similaridade.mean())
    print("Mediana:", np.median(similaridade))

    return similaridade


def analisar_distribuicao_similaridade(similaridade):
    """Analisa a distribuição entre pares de tickets distintos."""

    mascara = np.triu(
        np.ones(similaridade.shape, dtype=bool),
        k=1
    )

    similaridades_pares = similaridade[mascara]

    percentis = (0, 10, 25, 50, 75, 90, 95, 99, 100)

    for percentil in percentis:
        valor = np.percentile(similaridades_pares, percentil)
        print(f"Percentil {percentil}%: {valor:.4f}")

    return similaridades_pares


def plotar_distribuicao_similaridade(similaridades_pares):
    """Plota o histograma das similaridades entre tickets distintos."""

    plt.figure(figsize=(10, 6))

    plt.hist(
        similaridades_pares,
        bins=50,
        edgecolor="black",
        alpha=0.75
    )

    plt.title("Distribuição da Similaridade Semântica")
    plt.xlabel("Similaridade de Cosseno")
    plt.ylabel("Frequência")

    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.show()


# ============================================================
# 7. ANÁLISE DE COMPONENTES POR LIMIAR
# ============================================================

def construir_grafo(similaridade, limiar):
    """Cria um grafo não direcionado a partir de um limiar."""

    grafo = nx.Graph()
    grafo.add_nodes_from(range(similaridade.shape[0]))

    linhas, colunas = np.where(
        np.triu(similaridade >= limiar, k=1)
    )

    grafo.add_edges_from(zip(linhas, colunas))

    return grafo


def analisar_componentes(grafo):
    """Calcula estatísticas dos componentes conexos."""

    componentes = list(nx.connected_components(grafo))

    grupos = [
        componente
        for componente in componentes
        if len(componente) > 1
    ]

    tickets_agrupados = sum(len(grupo) for grupo in grupos)

    return {
        "componentes": componentes,
        "grupos": grupos,
        "quantidade_componentes": len(componentes),
        "quantidade_grupos": len(grupos),
        "tickets_agrupados": tickets_agrupados,
        "tickets_isolados": grafo.number_of_nodes() - tickets_agrupados,
        "maior_grupo": max(
            (len(grupo) for grupo in grupos),
            default=0
        )
    }


def analisar_grafos_por_limiar(similaridade, limiares):
    """Compara a formação de grupos em diferentes limiares."""

    resultados = {}

    for limiar in limiares:
        grafo = construir_grafo(similaridade, limiar)
        analise = analisar_componentes(grafo)

        resultados[limiar] = {
            "grafo": grafo,
            **analise
        }

        print(f"\nLimiar: {limiar}")
        print("Componentes:", analise["quantidade_componentes"])
        print("Grupos com mais de um ticket:", analise["quantidade_grupos"])
        print("Tickets agrupados:", analise["tickets_agrupados"])
        print("Tickets isolados:", analise["tickets_isolados"])
        print("Maior grupo:", analise["maior_grupo"])

    return resultados


# ============================================================
# 8. CLUSTERING HIERÁRQUICO
# ============================================================

def executar_clustering_hierarquico(
    embeddings,
    quantidades_clusters
):
    """Executa clustering hierárquico para diferentes quantidades."""

    resultados = {}

    for quantidade in quantidades_clusters:
        modelo_cluster = AgglomerativeClustering(
            n_clusters=quantidade,
            metric="cosine",
            linkage="average"
        )

        labels = modelo_cluster.fit_predict(embeddings)

        tamanhos = np.bincount(labels)

        silhouette = silhouette_score(
            embeddings,
            labels,
            metric="cosine"
        )

        resultados[quantidade] = {
            "labels": labels,
            "tamanhos": tamanhos,
            "silhouette": silhouette
        }

        print(f"\nQuantidade de clusters: {quantidade}")
        print(f"Silhouette Score: {silhouette:.4f}")
        print("Tamanho dos grupos:")

        for cluster_id, tamanho in enumerate(tamanhos):
            print(f"Cluster {cluster_id}: {tamanho} tickets")

    return resultados


def adicionar_clusters_ao_dataframe(df, resultados_clustering):
    """Adiciona os rótulos dos clusters ao DataFrame."""

    df = df.copy()

    for quantidade, resultado in resultados_clustering.items():
        df[f"cluster_{quantidade}"] = resultado["labels"]

    return df


# ============================================================
# 9. INSPEÇÃO DOS TICKETS DE UM CLUSTER
# ============================================================

def exibir_tickets(df, indices):
    """Exibe os tickets correspondentes aos índices informados."""

    colunas = ["ticket_id", "subject", "body"]
    tickets = df.iloc[list(indices)][colunas]

    print(f"Total de tickets: {len(tickets)}")

    for _, ticket in tickets.iterrows():
        print("\n" + "=" * 100)
        print(f"Ticket: {ticket['ticket_id']}")
        print(f"Assunto: {ticket['subject']}")
        print(f"Texto: {ticket['body']}")


def selecionar_cluster(df, quantidade_clusters, cluster_id):
    """Seleciona os tickets pertencentes a um cluster."""

    coluna_cluster = f"cluster_{quantidade_clusters}"

    indices = np.flatnonzero(
        df[coluna_cluster].to_numpy() == cluster_id
    )

    tickets = df.iloc[indices].reset_index(drop=True)

    return tickets, indices


# ============================================================
# 10. COMUNIDADES DENTRO DE UM CLUSTER
# ============================================================

def calcular_similaridade_cluster(embeddings, indices_cluster):
    """Calcula a similaridade entre os tickets de um cluster."""

    embeddings_cluster = embeddings[indices_cluster]

    return embeddings_cluster @ embeddings_cluster.T


def detectar_comunidades_por_limiar(
    similaridade_cluster,
    limiares
):
    """Detecta comunidades por modularidade gulosa em cada limiar."""

    resultados = {}

    for limiar in limiares:
        grafo = construir_grafo(similaridade_cluster, limiar)

        # Neste grafo, as arestas recebem o peso da similaridade.
        for origem, destino in grafo.edges():
            grafo[origem][destino]["weight"] = float(
                similaridade_cluster[origem, destino]
            )

        comunidades = nx.community.greedy_modularity_communities(
            grafo,
            weight="weight"
        )

        comunidades = sorted(
            comunidades,
            key=len,
            reverse=True
        )

        resultados[limiar] = {
            "grafo": grafo,
            "comunidades": comunidades,
            "quantidade_arestas": grafo.number_of_edges(),
            "quantidade_comunidades": len(comunidades),
            "tickets_isolados": len(list(nx.isolates(grafo))),
            "tamanhos": [len(comunidade) for comunidade in comunidades]
        }

        analise = resultados[limiar]

        print(f"\n{'=' * 60}")
        print(f"Limiar: {limiar}")
        print("Arestas:", analise["quantidade_arestas"])
        print("Comunidades:", analise["quantidade_comunidades"])
        print("Tickets isolados:", analise["tickets_isolados"])
        print("Tamanhos das comunidades:", analise["tamanhos"])

    return resultados


def exibir_comunidades(
    tickets_cluster,
    comunidades,
    indices_comunidades=None
):
    """Exibe os tickets das comunidades selecionadas."""

    if indices_comunidades is None:
        indices_comunidades = range(len(comunidades))

    colunas = ["ticket_id", "subject", "body"]

    for indice_comunidade in indices_comunidades:
        comunidade = comunidades[indice_comunidade]

        tickets = tickets_cluster.iloc[
            sorted(comunidade)
        ][colunas]

        print("\n" + "#" * 120)
        print(
            f"COMUNIDADE {indice_comunidade + 1} | "
            f"Quantidade de tickets: {len(tickets)}"
        )

        for _, ticket in tickets.iterrows():
            print("\n" + "=" * 100)
            print(f"Ticket: {ticket['ticket_id']}")
            print(f"Assunto: {ticket['subject']}")
            print(f"Corpo: {ticket['body']}")
            

# ============================================================
# 11. TAXONOMIA DE CLASSIFICAÇÃO
# ============================================================

DOMINIOS = {
    "Redes e infraestrutura": [
        "Cisco", "Netgear", "Roteadores",
        "Switches", "Wi-Fi"
    ],

    "Cloud e computação em nuvem": [
        "AWS", "Azure", "Google Cloud"
    ],

    "Bancos de dados": [
        "MySQL", "PostgreSQL", "MongoDB", "Oracle"
    ],

    "Comunicação e colaboração": [
        "Slack", "Zoom", "Microsoft Teams",
        "Google Workspace"
    ],

    "Produtividade e ferramentas corporativas": [
        "Microsoft 365", "Excel", "Outlook",
        "Word", "PowerPoint", "Adobe Photoshop"
    ],

    "Desenvolvimento de software e gestão de projetos": [
        "Jira", "Confluence", "IntelliJ IDEA",
        "VS Code"
    ],

    "Hardware e equipamentos": [
        "Computadores", "Notebooks", "Impressoras",
        "Periféricos", "Dell", "MacBook", "Surface"
    ],

    "Gestão de serviços e atendimento": [
        "Sistemas de tickets", "Plataformas de atendimento"
    ]
}


PROBLEMAS = [
    "Incidente ou falha funcional",
    "Indisponibilidade",
    "Desempenho",
    "Acesso e autenticação",
    "Conectividade",
    "Instalação",
    "Atualização",
    "Configuração",
    "Integração",
    "Sincronização e armazenamento",
    "Cobrança e faturamento",
    "Troca, devolução e reembolso",
    "Entrega e pedido",
    "Compra e informação comercial",
    "Orientação e consultoria",
    "Melhoria ou otimização"
]


# ============================================================
# 12. DESCRIÇÕES SEMÂNTICAS DAS CATEGORIAS
# ============================================================

DESCRICOES_DOMINIOS = {
    "Redes e infraestrutura": [
        "Problemas com redes de computadores, roteadores, switches e conexões Wi-Fi.",
        "Falhas de conectividade, configuração de rede e infraestrutura de comunicação.",
        "Problemas em equipamentos de rede, endereçamento IP e acesso à rede."
    ],

    "Cloud e computação em nuvem": [
        "Problemas com serviços de computação em nuvem, infraestrutura cloud e servidores virtuais.",
        "Dificuldades com AWS, Microsoft Azure e Google Cloud.",
        "Configuração, disponibilidade e gerenciamento de recursos em ambientes de nuvem."
    ],

    "Bancos de dados": [
        "Problemas com bancos de dados relacionais e não relacionais.",
        "Falhas de acesso, consultas, armazenamento e gerenciamento de bancos de dados.",
        "Dificuldades com MySQL, PostgreSQL, MongoDB e Oracle."
    ],

    "Comunicação e colaboração": [
        "Problemas com ferramentas de comunicação, reuniões virtuais e colaboração corporativa.",
        "Dificuldades com Slack, Zoom, Microsoft Teams e Google Workspace."
    ],

    "Produtividade e ferramentas corporativas": [
        "Problemas com aplicativos de produtividade e ferramentas de escritório.",
        "Dificuldades com Excel, Word, PowerPoint, Outlook, Microsoft 365 e Adobe Photoshop."
    ],

    "Desenvolvimento de software e gestão de projetos": [
        "Problemas com ferramentas de desenvolvimento, ambientes de programação e gestão de projetos.",
        "Dificuldades com Jira, Confluence, IntelliJ IDEA e Visual Studio Code."
    ],

    "Hardware e equipamentos": [
        "Problemas físicos ou funcionais em computadores, notebooks, impressoras e periféricos.",
        "Falhas em equipamentos Dell, MacBook, Surface e outros dispositivos."
    ],

    "Gestão de serviços e atendimento": [
        "Problemas com plataformas de atendimento, sistemas de chamados e gerenciamento de tickets.",
        "Dificuldades na abertura, acompanhamento e resolução de solicitações de suporte."
    ]
}


DESCRICOES_PROBLEMAS = {
    "Incidente ou falha funcional":
        "Falha, defeito ou comportamento inesperado de um produto, equipamento, sistema ou aplicação.",

    "Indisponibilidade":
        "Serviço, sistema ou recurso que está fora do ar, inacessível ou impossibilitado de funcionar.",

    "Desempenho":
        "Degradação de velocidade, eficiência, capacidade de resposta ou consumo excessivo de recursos.",

    "Acesso e autenticação":
        "Problemas para acessar sistemas ou recursos, incluindo credenciais, senhas, permissões e autenticação.",

    "Conectividade":
        "Falhas de conexão ou comunicação entre dispositivos, redes, sistemas ou serviços.",

    "Instalação":
        "Solicitação ou problema relacionado à instalação de software, aplicações, equipamentos ou componentes.",

    "Atualização":
        "Problemas relacionados ao processo de atualização de software, firmware, sistemas ou componentes.",

    "Configuração":
        "Problemas relacionados à configuração, parametrização ou ajuste de sistemas, aplicações e equipamentos.",

    "Integração":
        "Dificuldades de comunicação ou interoperabilidade entre sistemas, aplicações, serviços ou componentes.",

    "Sincronização e armazenamento":
        "Problemas de sincronização, persistência, armazenamento, perda ou inconsistência de dados.",

    "Cobrança e faturamento":
        "Divergências em cobranças, valores faturados, pagamentos, faturas ou encargos financeiros.",

    "Troca, devolução e reembolso":
        "Solicitações de substituição ou troca de produtos, devolução de mercadorias ou reembolso de valores.",

    "Entrega e pedido":
        "Problemas relacionados a pedidos, processamento de compras, envio, transporte ou atraso na entrega.",

    "Compra e informação comercial":
        "Dúvidas ou solicitações sobre aquisição de produtos, preços, disponibilidade, condições comerciais ou vendas.",

    "Orientação e consultoria":
        "Solicitação de instruções, esclarecimentos, recomendações ou aconselhamento técnico e operacional.",

    "Melhoria ou otimização":
        "Solicitações para melhorar eficiência, reduzir custos, otimizar processos ou aprimorar o funcionamento de sistemas."
}


# ============================================================
# 13. CATÁLOGO DE PRODUTOS
# ============================================================

def construir_catalogo_produtos(dominios):
    """Relaciona cada produto ao seu domínio."""

    return {
        produto.lower(): dominio
        for dominio, produtos in dominios.items()
        for produto in produtos
    }


def validar_dominios(produtos_identificados, dominios_identificados, catalogo):
    """Verifica a consistência entre produtos e domínios."""

    dominios_validos_por_produto = {
        catalogo[produto.lower()]
        for produto in produtos_identificados
        if produto.lower() in catalogo
    }

    dominios_informados = set(dominios_identificados)

    return {
        "validos": [
            dominio
            for dominio in dominios_identificados
            if dominio in dominios_validos_por_produto
        ],
        "inconsistentes": [
            dominio
            for dominio in dominios_identificados
            if dominio not in dominios_validos_por_produto
        ]
    }


# ============================================================
# 14. ESTRUTURA INICIAL DE ROTULAGEM
# ============================================================

def inicializar_colunas_rotulagem(df):
    """Cria as colunas necessárias para armazenar a classificação."""

    df = df.copy()

    colunas_lista = [
        "dominios",
        "produtos",
        "problemas"
    ]

    for coluna in colunas_lista:
        if coluna not in df.columns:
            df[coluna] = pd.Series(
                [[] for _ in range(len(df))],
                index=df.index,
                dtype=object
            )

    if "prioridade" not in df.columns:
        df["prioridade"] = None

    return df


# ============================================================
# 15. EMBEDDINGS DAS DESCRIÇÕES DE REFERÊNCIA
# ============================================================

def gerar_embeddings_referencias(modelo):
    """Gera embeddings das descrições dos domínios e problemas."""

    embeddings_dominios = {
        dominio: modelo.encode(
            descricoes,
            convert_to_numpy=True,
            normalize_embeddings=True
        )
        for dominio, descricoes in DESCRICOES_DOMINIOS.items()
    }

    embeddings_problemas = modelo.encode(
        list(DESCRICOES_PROBLEMAS.values()),
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings_dominios, embeddings_problemas


# ============================================================
# 16. SIMILARIDADE ENTRE TICKETS E DOMÍNIOS
# ============================================================

def calcular_similaridades_dominios(
    embeddings_tickets,
    embeddings_dominios
):
    """Calcula a maior similaridade de cada ticket com cada domínio."""

    resultados = {}

    for dominio, vetores_referencia in embeddings_dominios.items():
        similaridades = embeddings_tickets @ vetores_referencia.T

        resultados[dominio] = similaridades.max(axis=1)

    return pd.DataFrame(resultados)


def exibir_dominios_semelhantes(df, similaridades_dominios, indices):
    """Exibe os domínios mais semelhantes para cada ticket."""

    for indice in indices:
        scores = similaridades_dominios.iloc[indice].sort_values(
            ascending=False
        )

        print("\n" + "=" * 80)
        print("Ticket:", df.iloc[indice]["ticket_id"])
        print("Assunto:", df.iloc[indice]["subject"])
        print("\nDomínios mais semelhantes:")
        print(scores.head(5))


# ============================================================
# 17. AUDITORIA DE SIMILARIDADE POR TICKET
# ============================================================

def analisar_similaridade_ticket(
    indice,
    df,
    embeddings_tickets,
    embeddings_dominios,
    embeddings_problemas
):
    """Exibe scores semânticos de domínios e problemas de um ticket."""

    embedding_ticket = embeddings_tickets[indice]

    print(f"\nTICKET: {df.iloc[indice]['ticket_id']}")

    print("\n--- DOMÍNIOS ---")

    resultados_dominios = {}

    for dominio, vetores in embeddings_dominios.items():
        similaridades = vetores @ embedding_ticket
        resultados_dominios[dominio] = float(similaridades.max())

    for categoria, score in sorted(
        resultados_dominios.items(),
        key=lambda item: item[1],
        reverse=True
    ):
        print(f"{categoria}: {score:.4f}")

    print("\n--- PROBLEMAS ---")

    similaridades = embeddings_problemas @ embedding_ticket

    resultados_problemas = sorted(
        zip(DESCRICOES_PROBLEMAS.keys(), similaridades),
        key=lambda item: item[1],
        reverse=True
    )

    for categoria, score in resultados_problemas:
        print(f"{categoria}: {score:.4f}")
        

# ============================================================
# 18. CLIENTE GROQ
# ============================================================

def criar_cliente_groq():
    """Inicializa o cliente Groq usando uma variável de ambiente."""

    api_key = os.getenv(NOME_VARIAVEL_API_KEY)

    if not api_key:
        raise EnvironmentError(
            f"Configure a variável de ambiente {NOME_VARIAVEL_API_KEY}."
        )

    return Groq(api_key=api_key)


# ============================================================
# 19. CLASSIFICAÇÃO DE TICKETS COM LLM
# ============================================================

def construir_prompt_classificacao(ticket, catalogo_produtos):
    """Monta o prompt de classificação de um ticket."""

    ticket_id = int(ticket["ticket_id"])

    return f"""
Você é um especialista em classificação de tickets de suporte técnico.

Classifique o ticket abaixo utilizando EXCLUSIVAMENTE as categorias fornecidas.

DOMÍNIOS PERMITIDOS:
{json.dumps(list(DOMINIOS.keys()), ensure_ascii=False)}

PRODUTOS PERMITIDOS:
{json.dumps(list(catalogo_produtos.keys()), ensure_ascii=False)}

PROBLEMAS PERMITIDOS:
{json.dumps(PROBLEMAS, ensure_ascii=False)}

REGRAS:
1. Um ticket pode pertencer a mais de um domínio ou problema.
2. Identifique somente produtos explicitamente mencionados.
3. Não invente produtos, domínios ou problemas.
4. O domínio deve representar a tecnologia, o produto ou a área tecnológica
   diretamente envolvida no problema.
5. Utilize listas vazias quando não houver evidência suficiente.
6. Não classifique prioridade nesta etapa.
7. Inclua evidências textuais curtas para justificar as classificações.
8. Retorne exclusivamente um JSON válido.
9. Não atribua domínios com base apenas nas consequências do problema.
   O domínio deve representar o produto, serviço ou área tecnológica
   diretamente envolvida.
10. Não classifique como "Orientação e consultoria" quando o usuário
    apenas solicita ajuda para resolver um incidente técnico.
    Essa categoria deve ser usada quando o objetivo principal do ticket
    for obter instruções, recomendações ou esclarecimentos, sem uma
    falha ou incidente técnico como problema central.
11. Diferencie o produto ou serviço tecnológico da natureza da solicitação.
    O produto deve ser identificado mesmo quando o ticket for uma resposta
    da equipe de atendimento, desde que esteja explicitamente mencionado.
12. Não interprete automaticamente pedidos de reparo ou substituição
    como "Troca, devolução e reembolso". Utilize essa categoria somente
    quando houver solicitação explícita de troca, devolução ou reembolso.
13. Identifique o domínio mesmo quando o produto específico mencionado
    não estiver presente no catálogo de produtos, desde que exista
    evidência suficiente para associá-lo a um dos domínios permitidos.
    Nesse caso, mantenha a lista de produtos vazia.
14. Nunca atribua um domínio com base apenas no nome da equipe,
    departamento ou setor que enviou ou respondeu ao ticket.
    A classificação deve considerar a tecnologia ou área envolvida
    na solicitação.
15. Diferencie o contexto de uma solicitação do problema propriamente dito.
    A menção a uma atualização, instalação ou configuração não significa
    automaticamente que essa seja a natureza do problema.
    Classifique essas categorias somente quando a atualização,
    instalação ou configuração for efetivamente o objeto do problema.
16. Utilize "Desempenho" quando houver evidência de degradação de
    velocidade, eficiência, consumo de recursos ou capacidade de resposta.
    Não atribua essa categoria automaticamente a toda falha funcional.
17. Utilize "Integração" somente quando houver evidência de dificuldade
    na comunicação, conexão ou interoperabilidade entre sistemas,
    aplicações ou componentes. A simples menção à integração de processos
    ou fluxos de trabalho não é suficiente.
18. Não force a atribuição de um domínio quando a tecnologia ou área
    envolvida não puder ser associada com segurança a nenhuma das
    categorias permitidas.
19. Evite classificar o mesmo sintoma em múltiplas categorias
    quando uma categoria já representar adequadamente o problema.
    Priorize a natureza principal do problema e utilize categorias
    adicionais somente quando representarem aspectos distintos
    e claramente identificáveis da solicitação.

FORMATO:
{{
    "ticket_id": {ticket_id},
    "dominios": [],
    "produtos": [],
    "problemas": [],
    "evidencias": {{
        "dominios": {{}},
        "produtos": {{}},
        "problemas": {{}}
    }}
}}

TICKET:
{ticket['texto']}
"""


def classificar_ticket(
    ticket,
    cliente,
    catalogo_produtos,
    nome_modelo=NOME_MODELO_GROQ
):
    """Solicita à LLM a classificação de um ticket."""

    prompt = construir_prompt_classificacao(
        ticket,
        catalogo_produtos
    )

    resposta = cliente.chat.completions.create(
        model=nome_modelo,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0
    )

    return resposta.choices[0].message.content


# ============================================================
# 20. REFINAMENTO DAS CATEGORIAS
# ============================================================

def refinar_categorias(categorias_llm, similaridades, margem=0.15):
    """Refina categorias da LLM usando os scores semânticos."""

    # Remove duplicatas e categorias inexistentes.
    categorias = [
        categoria
        for categoria in dict.fromkeys(categorias_llm)
        if categoria in similaridades
    ]

    if len(categorias) <= 1:
        return categorias

    ordenadas = sorted(
        categorias,
        key=lambda categoria: similaridades[categoria],
        reverse=True
    )

    maior = similaridades[ordenadas[0]]
    segunda = similaridades[ordenadas[1]]

    if maior - segunda >= margem:
        return [ordenadas[0]]

    return categorias


def refinar_ticket(
    indice,
    dominios_llm,
    problemas_llm,
    embeddings_tickets,
    embeddings_dominios,
    embeddings_problemas,
    margem=0.15
):
    """Refina os domínios e problemas sugeridos pela LLM."""

    embedding_ticket = embeddings_tickets[indice]

    # Similaridade dos domínios.
    scores_dominios = {}

    for dominio, vetores in embeddings_dominios.items():
        similaridades = vetores @ embedding_ticket
        scores_dominios[dominio] = float(similaridades.max())

    # Similaridade dos problemas.
    similaridades_problemas = (
        embeddings_problemas @ embedding_ticket
    )

    scores_problemas = {
        categoria: float(score)
        for categoria, score in zip(
            DESCRICOES_PROBLEMAS.keys(),
            similaridades_problemas
        )
    }

    dominios_refinados = refinar_categorias(
        dominios_llm,
        scores_dominios,
        margem
    )

    problemas_refinados = refinar_categorias(
        problemas_llm,
        scores_problemas,
        margem
    )

    return {
        "dominios_originais": dominios_llm,
        "dominios_refinados": dominios_refinados,
        "problemas_originais": problemas_llm,
        "problemas_refinados": problemas_refinados,
        "similaridades_dominios": {
            categoria: scores_dominios[categoria]
            for categoria in dominios_llm
            if categoria in scores_dominios
        },
        "similaridades_problemas": {
            categoria: scores_problemas[categoria]
            for categoria in problemas_llm
            if categoria in scores_problemas
        }
    }


def inicializar_colunas_rotulagem(df):
    """Prepara as colunas utilizadas na rotulagem."""

    df = df.copy()

    colunas_resultado = [
        "produto",
        "dominio",
        "problema",
        "auditoria_rotulagem"
    ]

    for coluna in colunas_resultado:
        if coluna not in df.columns:
            df[coluna] = pd.Series(
                [None] * len(df),
                index=df.index,
                dtype=object
            )

    if "status_rotulagem" not in df.columns:
        df["status_rotulagem"] = "pendente"

    return df

# ============================================================
# 21. CARREGAMENTO COM RETOMADA DE EXECUÇÃO
# ============================================================

def carregar_dados_com_checkpoint(
    caminho_csv,
    caminho_resultado
):
    """Carrega os resultados anteriores, quando disponíveis."""

    if caminho_resultado.exists():
        print("Checkpoint encontrado. Retomando processamento.")
        df = pd.read_csv(caminho_resultado, encoding="utf-8-sig")
    else:
        print("Nenhum checkpoint encontrado. Iniciando do zero.")
        df = carregar_dados(caminho_csv)

    return inicializar_colunas_rotulagem(df)


# ============================================================
# 22. PERSISTÊNCIA DOS RESULTADOS
# ============================================================

def salvar_rotulagem(df, caminho_resultado):
    """Salva os resultados, serializando listas e dicionários."""

    df_exportacao = df.copy()

    colunas_json = [
        "produto",
        "dominio",
        "problema",
        "auditoria_rotulagem"
    ]

    for coluna in colunas_json:
        df_exportacao[coluna] = df_exportacao[coluna].apply(
            lambda valor: json.dumps(
                valor,
                ensure_ascii=False
            )
            if isinstance(valor, (list, dict))
            else valor
        )

    df_exportacao.to_csv(
        caminho_resultado,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 23. VALIDAÇÃO DOS PRODUTOS IDENTIFICADOS
# ============================================================

def filtrar_produtos_validos(produtos_llm, catalogo_produtos):
    """Mantém apenas produtos presentes no catálogo."""

    produtos_validos = []

    for produto in produtos_llm:
        if not isinstance(produto, str):
            continue

        produto_normalizado = produto.strip().lower()

        if produto_normalizado in catalogo_produtos:
            produtos_validos.append(produto_normalizado)

    return list(dict.fromkeys(produtos_validos))


# ============================================================
# 24. PROCESSAMENTO DE UM TICKET
# ============================================================

def processar_ticket(
    indice,
    df,
    cliente,
    catalogo_produtos,
    embeddings_tickets,
    embeddings_dominios,
    embeddings_problemas
):
    """Executa classificação, validação, refinamento e auditoria."""

    ticket = df.iloc[indice]

    # 1. Classificação pela LLM.
    resposta = classificar_ticket(
        ticket,
        cliente,
        catalogo_produtos
    )

    resultado_llm = json.loads(resposta)

    dominios_llm = resultado_llm.get("dominios", [])
    produtos_llm = resultado_llm.get("produtos", [])
    problemas_llm = resultado_llm.get("problemas", [])
    evidencias = resultado_llm.get("evidencias", {})

    # 2. Validação dos produtos.
    produtos_validos = filtrar_produtos_validos(
        produtos_llm,
        catalogo_produtos
    )

    # 3. Validação da consistência entre produtos e domínios.
    if produtos_validos:
        validacao = validar_dominios(
            produtos_validos,
            dominios_llm,
            catalogo_produtos
        )

        dominios_validos = validacao["validos"]
    else:
        dominios_validos = dominios_llm.copy()

    # 4. Refinamento semântico.
    refinamento = refinar_ticket(
        indice,
        dominios_validos,
        problemas_llm,
        embeddings_tickets,
        embeddings_dominios,
        embeddings_problemas
    )

    # 5. Armazenamento dos rótulos.
    df.at[indice, "produto"] = produtos_validos
    df.at[indice, "dominio"] = refinamento["dominios_refinados"]
    df.at[indice, "problema"] = refinamento["problemas_refinados"]

    # 6. Registro da auditoria.
    df.at[indice, "auditoria_rotulagem"] = {
        "dominios_llm": dominios_llm,
        "produtos_llm": produtos_llm,
        "problemas_llm": problemas_llm,
        "evidencias": evidencias,
        "refinamento": refinamento
    }

    df.at[indice, "status_rotulagem"] = "concluido"

    return df


# ============================================================
# 25. PROCESSAMENTO COMPLETO DA ROTULAGEM
# ============================================================

def executar_rotulagem(
    df,
    cliente,
    catalogo_produtos,
    embeddings_tickets,
    embeddings_dominios,
    embeddings_problemas,
    caminho_resultado,
    intervalo_checkpoint=10
):
    """Processa os tickets pendentes e salva checkpoints."""

    processados = 0

    for indice in range(len(df)):

        # Não reprocessa tickets concluídos.
        if df.at[indice, "status_rotulagem"] == "concluido":
            continue

        try:
            df = processar_ticket(
                indice,
                df,
                cliente,
                catalogo_produtos,
                embeddings_tickets,
                embeddings_dominios,
                embeddings_problemas
            )

            processados += 1

            print(
                f"Ticket {df.at[indice, 'ticket_id']} concluído "
                f"({processados} novos processados)"
            )

            # Salva o progresso periodicamente.
            if processados % intervalo_checkpoint == 0:
                salvar_rotulagem(df, caminho_resultado)
                print("Checkpoint salvo.")

        except Exception as erro:
            print(
                f"Erro no ticket {df.at[indice, 'ticket_id']}: {erro}"
            )

            df.at[indice, "status_rotulagem"] = "erro"

            salvar_rotulagem(df, caminho_resultado)

            print("Progresso salvo. Execução interrompida.")
            break

    # Salva o resultado final.
    salvar_rotulagem(df, caminho_resultado)

    print("\nProcessamento encerrado.")
    print(df["status_rotulagem"].value_counts(dropna=False))

    return df


# ============================================================
# 26. RELATÓRIO DA ROTULAGEM
# ============================================================

def exibir_relatorio_rotulagem(df):
    """Exibe o status final e os tickets não concluídos."""

    colunas = [
        "ticket_id",
        "produto",
        "dominio",
        "problema",
        "status_rotulagem"
    ]

    print("\nResultado da rotulagem:")
    print(df[colunas].head(15))

    print("\nStatus:")
    print(df["status_rotulagem"].value_counts(dropna=False))

    print("\nTickets ainda não concluídos:")

    pendentes = df.loc[
        df["status_rotulagem"] != "concluido",
        ["ticket_id", "status_rotulagem"]
    ]

    print(pendentes)
    
# ============================================================
# 27. CONFIGURAÇÕES COMPLEMENTARES
# ============================================================

CLUSTER_SELECIONADO = 1
LIMIAR_COMUNIDADES = 0.70

TICKETS_PARA_COMPARACAO = [
    2, 28, 45, 46, 63, 71, 88, 98, 111, 117
]

INDICES_PARA_AUDITORIA = [0, 1]


# ============================================================
# 28. EXECUÇÃO DO PIPELINE
# ============================================================

def executar_pipeline():
    """Executa as etapas de análise semântica e rotulagem."""

    # --------------------------------------------------------
    # 1. Carregamento e preparação
    # --------------------------------------------------------

    df = carregar_dados_com_checkpoint(
        CAMINHO_CSV,
        CAMINHO_RESULTADO
    )

    df = preparar_textos(df)
    df = aplicar_limpeza(df)

    comparar_textos(
        df,
        TICKETS_PARA_COMPARACAO
    )

    # --------------------------------------------------------
    # 2. Embeddings dos tickets
    # --------------------------------------------------------

    modelo = carregar_modelo_semantico(NOME_MODELO)

    textos = df["texto_limpo"].fillna("").tolist()

    embeddings = gerar_embeddings(
        textos,
        modelo
    )

    # --------------------------------------------------------
    # 3. Similaridade semântica
    # --------------------------------------------------------

    similaridade = calcular_similaridade(embeddings)

    similaridades_pares = analisar_distribuicao_similaridade(
        similaridade
    )

    plotar_distribuicao_similaridade(
        similaridades_pares
    )

    # --------------------------------------------------------
    # 4. Componentes conexos por limiar
    # --------------------------------------------------------

    resultados_componentes = analisar_grafos_por_limiar(
        similaridade,
        LIMIARES_SIMILARIDADE
    )

    # --------------------------------------------------------
    # 5. Clustering hierárquico
    # --------------------------------------------------------

    resultados_clustering = executar_clustering_hierarquico(
        embeddings,
        QUANTIDADES_CLUSTERS
    )

    df = adicionar_clusters_ao_dataframe(
        df,
        resultados_clustering
    )

    # --------------------------------------------------------
    # 6. Seleção do cluster para análise aprofundada
    # --------------------------------------------------------

    quantidade_clusters = 8

    tickets_cluster, indices_cluster = selecionar_cluster(
        df,
        quantidade_clusters,
        CLUSTER_SELECIONADO
    )

    print(
        f"\nTickets no cluster {CLUSTER_SELECIONADO}: "
        f"{len(tickets_cluster)}"
    )

    exibir_tickets(
        df,
        indices_cluster
    )

    # --------------------------------------------------------
    # 7. Comunidades dentro do cluster
    # --------------------------------------------------------

    similaridade_cluster = calcular_similaridade_cluster(
        embeddings,
        indices_cluster
    )

    resultados_comunidades = detectar_comunidades_por_limiar(
        similaridade_cluster,
        LIMIARES_SIMILARIDADE
    )

    comunidades = resultados_comunidades[
        LIMIAR_COMUNIDADES
    ]["comunidades"]

    exibir_comunidades(
        tickets_cluster,
        comunidades
    )

    # --------------------------------------------------------
    # 8. Preparação da taxonomia
    # --------------------------------------------------------

    catalogo_produtos = construir_catalogo_produtos(
        DOMINIOS
    )

    df = inicializar_colunas_rotulagem(df)

    # --------------------------------------------------------
    # 9. Embeddings das categorias de referência
    # --------------------------------------------------------

    embeddings_dominios, embeddings_problemas = (
        gerar_embeddings_referencias(modelo)
    )

    # --------------------------------------------------------
    # 10. Similaridade entre tickets e domínios
    # --------------------------------------------------------

    similaridades_dominios = calcular_similaridades_dominios(
        embeddings,
        embeddings_dominios
    )

    exibir_dominios_semelhantes(
        df,
        similaridades_dominios,
        INDICES_PARA_AUDITORIA
    )

    # Auditoria detalhada dos primeiros tickets.
    for indice in INDICES_PARA_AUDITORIA:
        analisar_similaridade_ticket(
            indice,
            df,
            embeddings,
            embeddings_dominios,
            embeddings_problemas
        )

    # --------------------------------------------------------
    # 11. Classificação e rotulagem com Groq
    # --------------------------------------------------------

    cliente = criar_cliente_groq()

    df = executar_rotulagem(
        df=df,
        cliente=cliente,
        catalogo_produtos=catalogo_produtos,
        embeddings_tickets=embeddings,
        embeddings_dominios=embeddings_dominios,
        embeddings_problemas=embeddings_problemas,
        caminho_resultado=CAMINHO_RESULTADO
    )

    # --------------------------------------------------------
    # 12. Relatório final
    # --------------------------------------------------------

    exibir_relatorio_rotulagem(df)

    return {
        "df": df,
        "modelo": modelo,
        "embeddings": embeddings,
        "similaridade": similaridade,
        "resultados_componentes": resultados_componentes,
        "resultados_clustering": resultados_clustering,
        "resultados_comunidades": resultados_comunidades,
        "similaridades_dominios": similaridades_dominios,
        "embeddings_dominios": embeddings_dominios,
        "embeddings_problemas": embeddings_problemas
    }


# ============================================================
# 29. PONTO DE ENTRADA
# ============================================================

if __name__ == "__main__":
    resultados = executar_pipeline()