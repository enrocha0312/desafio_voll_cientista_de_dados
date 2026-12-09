# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 20:11:56 2026

@author: nepor
"""
from sentence_transformers import SentenceTransformer
from collections import Counter
import networkx as nx
from scipy.stats import mode
from scipy.stats import skew, kurtosis
import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

diretorio = r"D:\Codigos_VSCODE\desafio_voll"

caminho_csv = os.path.join(diretorio, "classificacao_atendimento.csv")

df = pd.read_csv(caminho_csv, encoding="utf-8")


# Preparação dos textos
df["subject"] = df["subject"].fillna("")

df["texto_completo"] = (
    df["subject"].str.strip() + ". " +
    df["body"].fillna("").str.strip()
)

# Remover espaços excedentes
df["texto_completo"] = df["texto_completo"].str.strip()

print(df[["ticket_id", "texto_completo"]].head())



#### Embeddings

# Carregar modelo multilíngue
modelo = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

embeddings = modelo.encode(
    df["texto_completo"].tolist(),
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)

print("Dimensão dos embeddings:", embeddings.shape)


###Matriz de similaridade

similaridade_semantica = embeddings @ embeddings.T

print("Matriz:", similaridade_semantica.shape)
print(similaridade_semantica[:5, :5])



### PErcentis de similaridades

# Extrair similaridades entre pares distintos de tickets
indices = np.triu_indices_from(similaridade_semantica, k=1)

similaridades_pares = similaridade_semantica[indices]

# Estatísticas descritivas
print("Quantidade de pares:", len(similaridades_pares))
print("Média:", np.mean(similaridades_pares))
print("Mediana:", np.median(similaridades_pares))
print("Desvio padrão:", np.std(similaridades_pares))
print("Mínimo:", np.min(similaridades_pares))
print("Máximo:", np.max(similaridades_pares))

print("\nPercentis:")
for p in [10, 25, 50, 75, 90, 95, 99]:
    print(f"{p}%: {np.percentile(similaridades_pares, p):.4f}")

print("\nAssimetria:", skew(similaridades_pares))
print("Curtose:", kurtosis(similaridades_pares))


### Olhar distribuição

plt.figure(figsize=(10, 5))

plt.hist(similaridades_pares, bins=40, edgecolor="black")

plt.title("Distribuição da Similaridade Semântica entre Tickets")
plt.xlabel("Similaridade de Cosseno")
plt.ylabel("Frequência")

plt.grid(axis="y", alpha=0.3)
plt.show()

### investigando, pelo que a distribuicao mostra

limiares = [0.70, 0.75, 0.80, 0.85]

for limiar in limiares:

    quantidade = np.sum(similaridades_pares > limiar)

    percentual = quantidade / len(similaridades_pares) * 100

    print(
        f"Limiar: {limiar:.2f} | "
        f"Pares: {quantidade} | "
        f"Percentual: {percentual:.2f}%"
    )
    
#Grafos
for limiar in limiares:

    G = nx.Graph()

    # Adicionar todos os tickets
    G.add_nodes_from(df.index)

    # Identificar pares acima do limiar
    i, j = np.where(np.triu(similaridade_semantica > limiar, k=1))

    # Criar conexões
    G.add_edges_from(zip(i, j))

    # Identificar componentes conexos
    grupos = [
        componente
        for componente in nx.connected_components(G)
        if len(componente) > 1
    ]

    tickets_agrupados = sum(len(grupo) for grupo in grupos)

    tickets_isolados = len(df) - tickets_agrupados

    maior_grupo = max(
        [len(grupo) for grupo in grupos],
        default=0
    )

    print(f"\nLimiar: {limiar}")
    print(f"Quantidade de grupos: {len(grupos)}")
    print(f"Tickets agrupados: {tickets_agrupados}")
    print(f"Tickets isolados: {tickets_isolados}")
    print(f"Maior grupo: {maior_grupo}")
    print(f"Tamanhos dos grupos: {sorted([len(g) for g in grupos], reverse=True)}")
    



    
# Reconstruir grafo com limiar 0.85
G_085 = nx.Graph()
G_085.add_nodes_from(df.index)

i, j = np.where(np.triu(similaridade_semantica > 0.85, k=1))
G_085.add_edges_from(zip(i, j))

# Identificar maior componente
componentes = list(nx.connected_components(G_085))
maior_grupo = max(componentes, key=len)

print("Tickets no maior componente:", len(maior_grupo))

# Grau de conexão de cada ticket
graus = sorted(
    [(ticket, G_085.degree(ticket)) for ticket in maior_grupo],
    key=lambda x: x[1],
    reverse=True
)

print("\nTickets com maior grau:")
for ticket, grau in graus[:15]:
    print(f"Ticket {df.iloc[ticket]['ticket_id']} | Grau: {grau}")
    
    
# Selecionar os 10 tickets mais conectados
indices_centrais = [ticket for ticket, grau in graus[:10]]

# Selecionar 10 tickets periféricos (grau 1)
indices_perifericos = [
    ticket for ticket, grau in graus if grau == 1
][:10]

# Reunir os tickets para inspeção
indices_inspecao = indices_centrais + indices_perifericos

amostra = df.iloc[indices_inspecao][
    ["ticket_id", "subject", "body"]
].copy()

# Limitar o corpo para facilitar a visualização
amostra["body"] = amostra["body"].str.slice(0, 500)

print(amostra.to_string(index=False))


for ticket in indices_perifericos:

    vizinho = next(G_085.neighbors(ticket))

    texto_ticket = df.iloc[ticket]
    texto_vizinho = df.iloc[vizinho]

    similaridade = similaridade_semantica[ticket, vizinho]

    print(f"\nTicket: {texto_ticket['ticket_id']}")
    print(f"Assunto: {texto_ticket['subject']}")

    print(f"Conectado a: {texto_vizinho['ticket_id']}")
    print(f"Assunto do vizinho: {texto_vizinho['subject']}")

    print(f"Similaridade: {similaridade:.4f}")
    print("-" * 60)
    
###Escolhendo alguns textos pra comparar

tickets_analise = [1883, 3882, 3923, 1345]

for ticket_id in tickets_analise:
    registro = df[df["ticket_id"] == ticket_id].iloc[0]

    print(f"\nTicket: {ticket_id}")
    print(f"Assunto: {registro['subject']}")
    print(f"Corpo:\n{registro['body']}")
    print("-" * 80)
    
    

## Analisando ainda para 0.85 os graus, as conexoes desse grafo
subgrafo_085 = G_085.subgraph(maior_grupo).copy()

graus_subgrafo = dict(subgrafo_085.degree())
distribuicao_graus = Counter(graus_subgrafo.values())

print("Quantidade de tickets:", subgrafo_085.number_of_nodes())
print("Quantidade de conexões:", subgrafo_085.number_of_edges())
print("Densidade:", nx.density(subgrafo_085))
print("Grau médio:", np.mean(list(graus_subgrafo.values())))
print("Maior grau:", max(graus_subgrafo.values()))

print("\nDistribuição dos graus:")
for grau, quantidade in sorted(distribuicao_graus.items()):
    print(f"Grau {grau}: {quantidade} tickets")
    
    
### Greedy Modularity

# Adicionar o peso semântico às conexões existentes
for u, v in subgrafo_085.edges():
    subgrafo_085[u][v]["weight"] = float(
        similaridade_semantica[u, v]
    )

# Detectar comunidades
comunidades = list(
    nx.community.greedy_modularity_communities(
        subgrafo_085,
        weight="weight"
    )
)

# Calcular modularidade
modularidade = nx.community.modularity(
    subgrafo_085,
    comunidades,
    weight="weight"
)

print("Quantidade de comunidades:", len(comunidades))
print("Modularidade:", modularidade)

print("\nTamanho das comunidades:")
for i, comunidade in enumerate(
    sorted(comunidades, key=len, reverse=True),
    start=1
):
    print(f"Comunidade {i}: {len(comunidade)} tickets")
    
    
# Visualização das comunidades e modularidade
tamanhos_comunidades = [
    len(comunidade)
    for comunidade in sorted(comunidades, key=len, reverse=True)
]

fig, ax1 = plt.subplots(figsize=(9, 5))

# Quantidade de tickets por comunidade
ax1.bar(
    range(1, len(tamanhos_comunidades) + 1),
    tamanhos_comunidades,
    alpha=0.75,
    label="Quantidade de tickets"
)

ax1.set_xlabel("Comunidade")
ax1.set_ylabel("Quantidade de tickets")
ax1.set_xticks(range(1, len(tamanhos_comunidades) + 1))

# Modularidade geral no segundo eixo
ax2 = ax1.twinx()

ax2.axhline(
    y=modularidade,
    linestyle="--",
    label=f"Modularidade = {modularidade:.3f}"
)

ax2.set_ylabel("Modularidade")
ax2.set_ylim(0, 1)

plt.title("Comunidades detectadas — Greedy Modularity")
fig.tight_layout()
plt.show()

# Identificar a qual comunidade cada ticket pertence
comunidade_por_ticket = {}

for i, comunidade in enumerate(comunidades):
    for ticket in comunidade:
        comunidade_por_ticket[ticket] = i

# Criar posições dos nós agrupadas por comunidade
pos = nx.spring_layout(
    subgrafo_085,
    weight="weight",
    seed=42,
    k=0.8,
    iterations=100
)

# Desenhar grafo
plt.figure(figsize=(18, 14))

# Arestas
nx.draw_networkx_edges(
    subgrafo_085,
    pos,
    alpha=0.25,
    width=0.7,
    edge_color="gray"
)

# Nós de cada comunidade
for i, comunidade in enumerate(comunidades):
    nx.draw_networkx_nodes(
        subgrafo_085,
        pos,
        nodelist=list(comunidade),
        node_size=180,
        label=f"Comunidade {i+1} ({len(comunidade)} tickets)"
    )

# Rótulos com ticket_id
rotulos = {
    indice: str(df.iloc[indice]["ticket_id"])
    for indice in subgrafo_085.nodes()
}

nx.draw_networkx_labels(
    subgrafo_085,
    pos,
    labels=rotulos,
    font_size=6
)

plt.title(
    f"Comunidades semânticas — Greedy Modularity\n"
    f"94 tickets | 4 comunidades | Modularidade: {modularidade:.3f}"
)

plt.legend(scatterpoints=1)
plt.axis("off")
plt.tight_layout()
plt.show()

###Analisando assuntos das comunidades

for i, comunidade in enumerate(
    sorted(comunidades, key=len, reverse=True),
    start=1
):
    print(f"\n{'=' * 70}")
    print(f"COMUNIDADE {i} — {len(comunidade)} TICKETS")
    print("=" * 70)

    indices = sorted(comunidade)

    for indice in indices:
        registro = df.iloc[indice]
        print(
            f"Ticket {registro['ticket_id']} | "
            f"{registro['subject']}"
        )
        
        

# Separar similaridades internas e externas
similaridades_internas = []
similaridades_externas = []

for i in range(len(comunidades)):
    for j in range(i, len(comunidades)):

        indices_i = list(comunidades[i])
        indices_j = list(comunidades[j])

        matriz = similaridade_semantica[
            np.ix_(indices_i, indices_j)
        ]

        if i == j:
            valores = matriz[np.triu_indices(len(indices_i), k=1)]
            similaridades_internas.extend(valores)
        else:
            similaridades_externas.extend(matriz.flatten())

# Estatísticas
print("SIMILARIDADE INTERNA")
print("Média:", np.mean(similaridades_internas))
print("Mediana:", np.median(similaridades_internas))

print("\nSIMILARIDADE EXTERNA")
print("Média:", np.mean(similaridades_externas))
print("Mediana:", np.median(similaridades_externas))


print("\nCOESÃO SEMÂNTICA POR COMUNIDADE")

for i, comunidade in enumerate(comunidades, start=1):

    indices = sorted(comunidade)

    matriz = similaridade_semantica[
        np.ix_(indices, indices)
    ]

    # Selecionar apenas pares únicos, sem a diagonal
    valores = matriz[
        np.triu_indices(len(indices), k=1)
    ]

    print(f"\nComunidade {i} — {len(indices)} tickets")
    print(f"Pares analisados: {len(valores)}")
    print(f"Média: {np.mean(valores):.4f}")
    print(f"Mediana: {np.median(valores):.4f}")
    print(f"Desvio-padrão: {np.std(valores):.4f}")
    print(f"Mínimo: {np.min(valores):.4f}")
    print(f"Máximo: {np.max(valores):.4f}")
    
    
##Outliers: pares menos semelhantes


for i, comunidade in enumerate(comunidades, start=1):

    indices = sorted(comunidade)

    matriz = similaridade_semantica[
        np.ix_(indices, indices)
    ]

    linha, coluna = np.triu_indices(len(indices), k=1)

    pares = sorted(
        [
            (matriz[a, b], indices[a], indices[b])
            for a, b in zip(linha, coluna)
        ],
        key=lambda x: x[0]
    )

    print(f"\n{'=' * 70}")
    print(f"COMUNIDADE {i} — 5 PARES MENOS SEMELHANTES")
    print("=" * 70)

    for similaridade, ticket_a, ticket_b in pares[:5]:

        registro_a = df.iloc[ticket_a]
        registro_b = df.iloc[ticket_b]

        print(f"\nSimilaridade: {similaridade:.4f}")
        print(
            f"Ticket {registro_a['ticket_id']}: "
            f"{registro_a['subject']}"
        )
        print(
            f"Ticket {registro_b['ticket_id']}: "
            f"{registro_b['subject']}"
        )