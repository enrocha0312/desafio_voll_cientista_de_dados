# -*- coding: utf-8 -*-
"""
Created on Sat Dec  5 10:31:46 2026

@author: nepor
"""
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

print(df.head())
print(df.shape)

###54 nans subjects
# Frequência dos assuntos, incluindo NaN
frequencia_subjects = df["subject"].value_counts(dropna=False)

print(frequencia_subjects)

# Contagem de ocorrências por assunto
frequencia_subjects = df["subject"].value_counts()

print(frequencia_subjects)

# Frequência dos bodies, incluindo NaN
frequencia_bodies = df["body"].value_counts(dropna=False)

print(frequencia_bodies)

# Contagem de ocorrências por assunto
frequencia_bodies = df["body"].value_counts()

print(frequencia_bodies)


print(f"Total de tickets: {len(df)}")
print(f"Assuntos distintos (sem NaN): {df['subject'].nunique()}")
print(f"Valores ausentes: {df['subject'].isna().sum()}")
print(f"Assuntos distintos (incluindo NaN): {df['subject'].nunique(dropna=False)}")




###Analisando os sem assunto

# Tickets sem subject
tickets_sem_subject = df[df["subject"].isna()]

print(f"Tickets sem subject: {len(tickets_sem_subject)}")


# Quantidade de caracteres por texto
df["subject_length"] = df["subject"].str.len()
df["body_length"] = df["body"].str.len()

print("\n--- TAMANHO DOS TEXTOS ---")

print(df[["subject_length", "body_length"]].describe())





### BUSCA POR SIMILARIDADE

# TF-IDF dos corpos dos e-mails
vectorizer = TfidfVectorizer()

X_body = vectorizer.fit_transform(df["body"])

print("Dimensões da matriz TF-IDF:", X_body.shape)
print("Quantidade de termos no vocabulário:", len(vectorizer.vocabulary_))

similaridade_body = cosine_similarity(X_body)
print(similaridade_body.shape)

# Índices da parte superior da matriz, excluindo a diagonal
indices = np.triu_indices_from(similaridade_body, k=1)

# Similaridades únicas entre pares de tickets
similaridades = similaridade_body[indices]

# Contagem de pares acima do limiar
limiar = 0.7
pares_similares = similaridades[similaridades > limiar]

print(f"Pares com similaridade > {limiar}: {len(pares_similares)}")
print(f"Total de pares possíveis: {len(similaridades)}")
print(f"Percentual de pares similares: {len(pares_similares) / len(similaridades) * 100:.2f}%")


###^^^similaridade lexical exige cuidado!!#####

limiares = [0.3, 0.4, 0.5, 0.6, 0.7]

for limiar in limiares:
    quantidade = np.sum(similaridades > limiar)
    percentual = quantidade / len(similaridades) * 100

    print(f"> {limiar}: {quantidade} pares ({percentual:.2f}%)")
    
    

## Análise estatística body

plt.figure(figsize=(10, 5))

plt.hist(similaridades, bins=50, edgecolor="black")

plt.title("Distribuição da Similaridade de Cosseno entre Tickets")
plt.xlabel("Similaridade de Cosseno")
plt.ylabel("Frequência de pares")

plt.show()


assimetria = skew(similaridades)
curtose = kurtosis(similaridades)  

print(f"Assimetria: {assimetria:.4f}")
print(f"Excesso de curtose: {curtose:.4f}")




media = np.mean(similaridades)
mediana = np.median(similaridades)
moda = mode(similaridades, keepdims=True).mode[0]

print(f"Média: {media:.4f}")
print(f"Mediana: {mediana:.4f}")
print(f"Moda: {moda:.4f}")



##Pares e conjuntos de similaridades para body



limiar = 0.7

# Selecionar pares acima do limiar
mask = similaridades > limiar

indices_1 = indices[0][mask]
indices_2 = indices[1][mask]

# DataFrame com IDs, textos e similaridade
pares_df = pd.DataFrame({
    "ticket_id_1": df.iloc[indices_1]["ticket_id"].values,
    "ticket_id_2": df.iloc[indices_2]["ticket_id"].values,
    "similaridade": similaridades[mask],
    "body_1": df.iloc[indices_1]["body"].values,
    "body_2": df.iloc[indices_2]["body"].values
})

pares_df = pares_df.sort_values(
    by="similaridade",
    ascending=False
).reset_index(drop=True)

print(f"Total de pares: {len(pares_df)}")


# Criar grafo não direcionado
G = nx.Graph()

# Adicionar arestas usando os pares encontrados
for _, linha in pares_df.iterrows():
    G.add_edge(
        linha["ticket_id_1"],
        linha["ticket_id_2"],
        weight=linha["similaridade"]
    )

# Encontrar cliques máximos
cliques = list(nx.find_cliques(G))

# Manter cliques com pelo menos 2 tickets
cliques = [clique for clique in cliques if len(clique) >= 2]

# Organizar os grupos
grupos = []

for i, clique in enumerate(cliques, start=1):

    ticket_ids = sorted(clique)

    # Recuperar os textos dos tickets
    textos = df[df["ticket_id"].isin(ticket_ids)][
        ["ticket_id", "body"]
    ].to_dict("records")

    # Recuperar similaridades internas
    similaridades_grupo = {}

    for j in range(len(ticket_ids)):
        for k in range(j + 1, len(ticket_ids)):

            id_1 = ticket_ids[j]
            id_2 = ticket_ids[k]

            similaridades_grupo[(id_1, id_2)] = G[id_1][id_2]["weight"]

    grupos.append({
        "grupo_id": i,
        "ticket_ids": ticket_ids,
        "tickets": textos,
        "similaridades": similaridades_grupo
    })

print(f"Quantidade de grupos encontrados: {len(grupos)}")



for grupo in grupos:

    print(f"\n{'='*70}")
    print(f"GRUPO {grupo['grupo_id']}")
    print(f"Tickets: {grupo['ticket_ids']}")
    print(f"Quantidade: {len(grupo['ticket_ids'])}")

    print("\nSimilaridades:")

    for par, valor in grupo["similaridades"].items():
        print(f"{par[0]} - {par[1]}: {valor:.4f}")

    print("\nTickets:")

    for ticket in grupo["tickets"]:
        print(f"\nTicket ID: {ticket['ticket_id']}")
        print(ticket["body"])
        
        
plt.figure(figsize=(14, 10))

pos = nx.spring_layout(G, seed=42)

# Desenhar conexões
nx.draw_networkx_edges(G, pos, alpha=0.5, width=1.5)

# Desenhar nós
nx.draw_networkx_nodes(
    G,
    pos,
    node_size=800,
    node_color="lightblue"
)

# Mostrar IDs
nx.draw_networkx_labels(
    G,
    pos,
    font_size=9
)

# Mostrar similaridades nas arestas
rotulos = nx.get_edge_attributes(G, "weight")

nx.draw_networkx_edge_labels(
    G,
    pos,
    edge_labels={k: f"{v:.2f}" for k, v in rotulos.items()},
    font_size=8
)

plt.title("Grafo de similaridade entre tickets (TF-IDF > 0.7)")
plt.axis("off")
plt.tight_layout()
plt.show()


distribuicao_grupos = Counter(
    len(grupo["ticket_ids"]) for grupo in grupos
)

print("Distribuição dos grupos:")

for tamanho, quantidade in sorted(distribuicao_grupos.items()):
    print(f"{tamanho} tickets: {quantidade} grupos")
    
    tickets_em_grupos = set()

for grupo in grupos:
    tickets_em_grupos.update(grupo["ticket_ids"])

print(f"\nTickets distintos agrupados: {len(tickets_em_grupos)}")
print(f"Tickets fora dos grupos: {len(df) - len(tickets_em_grupos)}")


# Utilizar o mesmo tokenizador do TF-IDF
analisador = vectorizer.build_analyzer()

# Extrair palavras comuns de cada grupo
for grupo in grupos:

    conjuntos_palavras = [
        set(analisador(ticket["body"]))
        for ticket in grupo["tickets"]
    ]

    palavras_comuns = set.intersection(*conjuntos_palavras)

    grupo["palavras_comuns"] = sorted(palavras_comuns)
    
for grupo in grupos:

    print(f"\nGrupo {grupo['grupo_id']}")
    print(f"Tickets: {grupo['ticket_ids']}")
    print(f"Palavras em comum: {grupo['palavras_comuns']}")
    
    
stopwords_personalizadas = {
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

# Relaciona cada ticket à sua posição original no DataFrame
id_para_posicao = {
    ticket_id: posicao
    for posicao, ticket_id in enumerate(df["ticket_id"])
}

# Relaciona cada palavra ao índice correspondente na matriz TF-IDF
vocabulario = vectorizer.vocabulary_

for grupo in grupos:

    palavras = [
        palavra
        for palavra in grupo["palavras_comuns"]
        if palavra not in stopwords_personalizadas
    ]

    posicoes = [
        id_para_posicao[ticket_id]
        for ticket_id in grupo["ticket_ids"]
    ]

    relevancia = {}

    for palavra in palavras:

        indice_termo = vocabulario.get(palavra)

        if indice_termo is None:
            continue

        # Média do TF-IDF da palavra nos tickets do grupo
        peso_medio = X_body[posicoes, indice_termo].mean()

        relevancia[palavra] = float(peso_medio)

    grupo["termos_informativos"] = sorted(
        relevancia.items(),
        key=lambda x: x[1],
        reverse=True
    )
    
for grupo in grupos:

    print(f"\nGrupo {grupo['grupo_id']}")
    print(f"Tickets: {grupo['ticket_ids']}")

    print("Termos mais informativos:")

    for palavra, peso in grupo["termos_informativos"][:10]:
        print(f"  {palavra}: {peso:.4f}")
        
        


# Termos genéricos e artefatos que não ajudam a identificar assuntos
termos_ignorados = {
    "br", "de", "da", "do", "das", "dos", "em", "no", "na",
    "nos", "nas", "para", "por", "com", "que", "se", "ou",
    "um", "uma", "uns", "umas", "eu", "meu", "minha",
    "seu", "sua", "estou", "está", "foram", "seriam",
    "quando", "como", "muito", "tão", "desde", "sobre",
    "mas", "tanto", "quanto", "mais", "menos", "isso",
    "essa", "essas", "esses", "este", "esta", "estes",
    "houver", "fazer", "ter", "ser", "é", "ao", "aos"
}

frequencia_termos = Counter()

for grupo in grupos:

    # Remove termos genéricos, preservando a ordem de relevância
    termos_filtrados = [
        palavra
        for palavra, peso in grupo["termos_informativos"]
        if palavra not in termos_ignorados
    ]

    # Considera no máximo 10 termos por grupo
    termos_grupo = set(termos_filtrados[:10])

    frequencia_termos.update(termos_grupo)

# Seleciona os 20 termos mais recorrentes
termos_grafico = frequencia_termos.most_common(20)

termos = [item[0] for item in termos_grafico]
frequencias = [item[1] for item in termos_grafico]

# Gráfico
plt.figure(figsize=(10, 7))

plt.barh(termos[::-1], frequencias[::-1])

plt.xlabel("Quantidade de grupos")
plt.ylabel("Termos")
plt.title("20 termos mais recorrentes entre os grupos de tickets")

plt.tight_layout()
plt.show()



#-------------Analise lexical do subject ##################


# Remover tickets sem subject para a análise lexical
df_subject = df.dropna(subset=["subject"]).copy()

# TF-IDF dos assuntos
vectorizer_subject = TfidfVectorizer()

X_subject = vectorizer_subject.fit_transform(df_subject["subject"])

print("Dimensões da matriz TF-IDF:", X_subject.shape)
print("Quantidade de termos no vocabulário:",
      len(vectorizer_subject.vocabulary_))

# Similaridade entre os assuntos
similaridade_subject = cosine_similarity(X_subject)

print("Dimensões da matriz:", similaridade_subject.shape)

# Selecionar apenas pares únicos, excluindo a diagonal
indices_subject = np.triu_indices_from(
    similaridade_subject, k=1
)

similaridades_subject = similaridade_subject[indices_subject]

print("Total de pares possíveis:", len(similaridades_subject))

# Histograma das similaridades
plt.figure(figsize=(10, 5))

plt.hist(similaridades_subject, bins=50, edgecolor="black")

plt.title("Distribuição da Similaridade de Cosseno entre Subjects")
plt.xlabel("Similaridade de Cosseno")
plt.ylabel("Frequência de pares")

plt.show()

# Medidas estatísticas
assimetria_subject = skew(similaridades_subject)
curtose_subject = kurtosis(similaridades_subject)

media_subject = np.mean(similaridades_subject)
mediana_subject = np.median(similaridades_subject)
moda_subject = mode(
    similaridades_subject, keepdims=True
).mode[0]

print(f"Assimetria: {assimetria_subject:.4f}")
print(f"Excesso de curtose: {curtose_subject:.4f}")
print(f"Média: {media_subject:.4f}")
print(f"Mediana: {mediana_subject:.4f}")
print(f"Moda: {moda_subject:.4f}")


limiares = [0.3, 0.4, 0.5, 0.6, 0.7]

for limiar in limiares:
    quantidade = np.sum(similaridades_subject > limiar)
    percentual = quantidade / len(similaridades_subject) * 100

    print(
        f"> {limiar}: {quantidade} pares "
        f"({percentual:.2f}%)"
    )
    
    
limiar_subject = 0.7

mask_subject = similaridades_subject > limiar_subject

indices_1_subject = indices_subject[0][mask_subject]
indices_2_subject = indices_subject[1][mask_subject]

pares_subject_df = pd.DataFrame({
    "ticket_id_1": df_subject.iloc[indices_1_subject]["ticket_id"].values,
    "ticket_id_2": df_subject.iloc[indices_2_subject]["ticket_id"].values,
    "similaridade": similaridades_subject[mask_subject],
    "subject_1": df_subject.iloc[indices_1_subject]["subject"].values,
    "subject_2": df_subject.iloc[indices_2_subject]["subject"].values
})

pares_subject_df = pares_subject_df.sort_values(
    by="similaridade",
    ascending=False
).reset_index(drop=True)

print(f"Total de pares: {len(pares_subject_df)}")
print(pares_subject_df.to_string(index=False))


# Criar grafo não direcionado
G_subject = nx.Graph()

# Adicionar arestas
for _, linha in pares_subject_df.iterrows():
    G_subject.add_edge(
        linha["ticket_id_1"],
        linha["ticket_id_2"],
        weight=linha["similaridade"]
    )

# Encontrar cliques máximos
cliques_subject = list(nx.find_cliques(G_subject))

# Manter cliques com pelo menos 2 tickets
cliques_subject = [
    clique for clique in cliques_subject
    if len(clique) >= 2
]

# Organizar os grupos
grupos_subject = []

for i, clique in enumerate(cliques_subject, start=1):

    ticket_ids = sorted(clique)

    # Recuperar os assuntos
    textos = df_subject[
        df_subject["ticket_id"].isin(ticket_ids)
    ][["ticket_id", "subject"]].to_dict("records")

    # Recuperar similaridades internas
    similaridades_grupo = {}

    for j in range(len(ticket_ids)):
        for k in range(j + 1, len(ticket_ids)):

            id_1 = ticket_ids[j]
            id_2 = ticket_ids[k]

            similaridades_grupo[(id_1, id_2)] = (
                G_subject[id_1][id_2]["weight"]
            )

    grupos_subject.append({
        "grupo_id": i,
        "ticket_ids": ticket_ids,
        "tickets": textos,
        "similaridades": similaridades_grupo
    })

print(f"Quantidade de grupos encontrados: {len(grupos_subject)}")

distribuicao_grupos_subject = Counter(
    len(grupo["ticket_ids"])
    for grupo in grupos_subject
)

print("Distribuição dos grupos:")

for tamanho, quantidade in sorted(
    distribuicao_grupos_subject.items()
):
    print(f"{tamanho} tickets: {quantidade} grupos")

tickets_em_grupos_subject = set()

for grupo in grupos_subject:
    tickets_em_grupos_subject.update(grupo["ticket_ids"])

print(
    f"\nTickets distintos agrupados: "
    f"{len(tickets_em_grupos_subject)}"
)

print(
    f"Tickets fora dos grupos: "
    f"{len(df_subject) - len(tickets_em_grupos_subject)}"
)

analisador_subject = vectorizer_subject.build_analyzer()

for grupo in grupos_subject:
    conjuntos_palavras = [
        set(analisador_subject(ticket["subject"]))
        for ticket in grupo["tickets"]
    ]

    palavras_comuns = set.intersection(*conjuntos_palavras)

    grupo["palavras_comuns"] = sorted(palavras_comuns)


for grupo in grupos_subject:
    print(f"\nGrupo {grupo['grupo_id']}")
    print(f"Tickets: {grupo['ticket_ids']}")
    print(f"Palavras em comum: {grupo['palavras_comuns']}")
    
    
# Mapear ticket_id para a posição correspondente na matriz TF-IDF
id_para_posicao_subject = {
    ticket_id: posicao
    for posicao, ticket_id in enumerate(df_subject["ticket_id"])
}

vocabulario_subject = vectorizer_subject.vocabulary_

# Calcular o peso TF-IDF médio dos termos comuns em cada grupo
for grupo in grupos_subject:

    posicoes = [
        id_para_posicao_subject[ticket_id]
        for ticket_id in grupo["ticket_ids"]
    ]

    termos_informativos = []

    for termo in grupo["palavras_comuns"]:

        indice_termo = vocabulario_subject[termo]

        peso_medio = float(
            X_subject[posicoes, indice_termo].mean()
        )

        termos_informativos.append((termo, peso_medio))

    grupo["termos_informativos"] = sorted(
        termos_informativos,
        key=lambda item: item[1],
        reverse=True
    )


# Exibir os resultados
for grupo in grupos_subject:
    print(f"\nGrupo {grupo['grupo_id']}")
    print(f"Tickets: {grupo['ticket_ids']}")
    print
    for termo, peso in grupo["termos_informativos"]:
        print(f"{termo}: {peso:.4f}")
        ("Termos mais informativos:")

 
plt.figure(figsize=(14, 10))

pos = nx.spring_layout(G_subject, seed=42)

# Desenhar conexões
nx.draw_networkx_edges(G_subject, pos, alpha=0.5, width=1.5)

# Desenhar nós
nx.draw_networkx_nodes(
    G_subject,
    pos,
    node_size=800,
    node_color="lightblue"
)

# Mostrar IDs
nx.draw_networkx_labels(
    G_subject,
    pos,
    font_size=9
)

# Mostrar similaridades nas arestas
rotulos_subject = nx.get_edge_attributes(G_subject, "weight")

nx.draw_networkx_edge_labels(
    G_subject,
    pos,
    edge_labels={k: f"{v:.2f}" for k, v in rotulos_subject.items()},
    font_size=8
)

plt.title("Grafo de similaridade entre tickets (Subject TF-IDF > 0.7)")
plt.axis("off")
plt.tight_layout()
plt.show()


# Calcular importância média dos termos nos grupos
importancia_termos_subject = {}

for grupo in grupos_subject:
    for termo, peso in grupo["termos_informativos"]:

        if termo not in importancia_termos_subject:
            importancia_termos_subject[termo] = []

        importancia_termos_subject[termo].append(peso)


# Calcular média dos pesos
importancia_media_subject = {
    termo: np.mean(pesos)
    for termo, pesos in importancia_termos_subject.items()
}

# Selecionar os 20 termos mais importantes
termos_importantes_subject = sorted(
    importancia_media_subject.items(),
    key=lambda item: item[1],
    reverse=True
)[:20]

termos = [item[0] for item in termos_importantes_subject]
pesos = [item[1] for item in termos_importantes_subject]


# Gráfico
plt.figure(figsize=(10, 7))

plt.barh(termos[::-1], pesos[::-1])

plt.xlabel("Peso TF-IDF médio")
plt.ylabel("Termos")
plt.title("20 termos mais importantes nos grupos de Subject")

plt.tight_layout()
plt.show()


# Termos genéricos ou pouco informativos para excluir
termos_ignorados_subject = {
    "de", "da", "do", "das", "dos", "em", "no", "na",
    "nos", "nas", "para", "por", "com", "que", "se",
    "ou", "um", "uma", "ao", "aos", "sobre", "como",
    "mais", "menos", "isso", "essa", "esse",
    "problema", "problemas", "assistência", "solicitação",
    "urgente", "necessário", "necessária", "suporte",
    "imediata", "grave", "fi", "wi"
}

# Contar em quantos grupos cada termo aparece
frequencia_termos_subject = Counter()

for grupo in grupos_subject:

    termos_filtrados = [
        termo
        for termo, peso in grupo["termos_informativos"]
        if termo not in termos_ignorados_subject
    ]

    # Cada termo conta no máximo uma vez por grupo
    frequencia_termos_subject.update(set(termos_filtrados))


# Selecionar os 20 termos mais recorrentes
termos_grafico_subject = frequencia_termos_subject.most_common(20)

termos = [item[0] for item in termos_grafico_subject]
frequencias = [item[1] for item in termos_grafico_subject]


# Gráfico
plt.figure(figsize=(10, 7))

plt.barh(termos[::-1], frequencias[::-1])

plt.xlabel("Quantidade de grupos")
plt.ylabel("Termos")
plt.title("20 termos mais recorrentes entre os grupos de Subject")

plt.tight_layout()
plt.show()



# Calcular importância média dos termos nos grupos de Body
importancia_termos_body = {}

for grupo in grupos:
    for termo, peso in grupo["termos_informativos"]:
        if termo not in importancia_termos_body:
            importancia_termos_body[termo] = []
        importancia_termos_body[termo].append(peso)

importancia_media_body = {
    termo: np.mean(pesos)
    for termo, pesos in importancia_termos_body.items()
}

termos_importantes_body = sorted(
    importancia_media_body.items(),
    key=lambda item: item[1],
    reverse=True
)[:20]

termos = [item[0] for item in termos_importantes_body]
pesos = [item[1] for item in termos_importantes_body]

plt.figure(figsize=(10, 7))
plt.barh(termos[::-1], pesos[::-1])
plt.xlabel("Peso TF-IDF médio")
plt.ylabel("Termos")
plt.title("20 termos mais importantes nos grupos de Body")
plt.tight_layout()
plt.show()


### Analise conjunta


def resumir_termos(grupos, prefixo):
    dados = {}

    for grupo in grupos:
        for termo, peso in grupo["termos_informativos"]:
            if termo not in dados:
                dados[termo] = []

            dados[termo].append(peso)

    resumo = pd.DataFrame([
        {
            "termo": termo,
            f"grupos_{prefixo}": len(pesos),
            f"tfidf_{prefixo}": np.mean(pesos)
        }
        for termo, pesos in dados.items()
    ])

    return resumo


# Resumos individuais
resumo_body = resumir_termos(grupos, "body")
resumo_subject = resumir_termos(grupos_subject, "subject")

# Unir os dois resultados
analise_lexical = resumo_body.merge(
    resumo_subject,
    on="termo",
    how="outer"
).fillna(0)

# Indicadores conjuntos
analise_lexical["recorrencia_total"] = (
    analise_lexical["grupos_body"] +
    analise_lexical["grupos_subject"]
)

analise_lexical["importancia_media"] = analise_lexical[
    ["tfidf_body", "tfidf_subject"]
].replace(0, np.nan).mean(axis=1).fillna(0)

# Termos mais recorrentes
print("\n=== TERMOS MAIS RECORRENTES ===")
print(
    analise_lexical.sort_values(
        "recorrencia_total", ascending=False
    ).head(40).to_string(index=False)
)

# Termos mais importantes
print("\n=== TERMOS MAIS IMPORTANTES ===")
print(
    analise_lexical.sort_values(
        "importancia_media", ascending=False
    ).head(40).to_string(index=False)
)


#### VALIDANDO CATEGORIAS QUE FORAM PRINTADAS



# Termos para localizar tickets candidatos a cada classe
termos_classes = {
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


# Preparar texto combinado para busca
texto_tickets = (
    df["subject"].fillna("") + " " +
    df["body"].fillna("")
).str.lower()


# Recuperar exemplos de cada classe candidata
for classe, termos in termos_classes.items():

    mascara = texto_tickets.apply(
        lambda texto: any(termo in texto for termo in termos)
    )

    exemplos = df.loc[
        mascara, ["ticket_id", "subject", "body"]
    ].head(4)

    print("\n" + "=" * 90)
    print(f"CLASSE: {classe}")
    print(f"Tickets encontrados: {mascara.sum()}")

    for _, ticket in exemplos.iterrows():
        print(f"\nTicket ID: {ticket['ticket_id']}")
        print(f"Subject: {ticket['subject']}")
        print(f"Body: {str(ticket['body'])[:500]}")
        
        
        
termos_validacao = {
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

for classe, termos in termos_validacao.items():

    mascara = texto_tickets.apply(
        lambda texto: any(termo in texto for termo in termos)
    )

    tickets_encontrados = df.loc[
        mascara, ["ticket_id", "subject", "body"]
    ]

    print(f"\n{'=' * 80}")
    print(f"{classe} — {len(tickets_encontrados)} tickets")

    for _, ticket in tickets_encontrados.iterrows():
        print(
            f"\nID: {ticket['ticket_id']}"
            f"\nSubject: {ticket['subject']}"
            f"\nBody: {str(ticket['body'])[:350]}"
        )