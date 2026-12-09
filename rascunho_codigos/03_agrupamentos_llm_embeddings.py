
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 11:08:27 2026
@author: nepor
"""
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
import os
import re
import html
import numpy as np
import pandas as pd
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import networkx as nx
import os
from groq import Groq
import matplotlib.pyplot as plt
import json


# ============================================================
# 1. LEITURA DOS DADOS
# ============================================================

diretorio = r"D:\Codigos_VSCODE\desafio_voll"
caminho_csv = os.path.join(diretorio, "classificacao_atendimento.csv")

df = pd.read_csv(caminho_csv, encoding="utf-8")

print(f"Total de tickets: {len(df)}")
print(df.head())
print(df.info())


# ============================================================
# 2. PREPARAÇÃO DOS TEXTOS
# ============================================================

df["texto_completo"] = (
    df["subject"].fillna("").str.strip() + ". " +
    df["body"].str.strip()
).str.strip()

print(df[["ticket_id", "subject", "texto_completo"]].head())


# ============================================================
# 3. EXPRESSÕES PADRONIZADAS PARA REMOÇÃO
# ============================================================


expressoes_remocao = [

    # --------------------------------------------------------
    # Vocativos compostos
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Frases de cortesia iniciais
    # --------------------------------------------------------

    r"espero que esta mensagem o encontre bem",
    r"espero que esta mensagem os encontre bem",
    r"espero que este email o encontre bem",
    r"espero que este email os encontre bem",
    r"espero que vocês estejam bem",
    r"espero que esteja tudo bem",

    # --------------------------------------------------------
    # Saudações isoladas
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Frases de agradecimento específicas
    # Manter antes das expressões genéricas
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Agradecimentos genéricos
    # --------------------------------------------------------

    r"\bagradeço\b",
    r"\bagradecemos\b",
    r"\bobrigado\b",
    r"\bobrigada\b",

    # --------------------------------------------------------
    # Fechamentos
    # --------------------------------------------------------

    r"com os melhores cumprimentos",
    r"melhores cumprimentos",
    r"\batenciosamente\b",
    r"\bcordialmente\b",
    r"\bcumprimentos\b",
    r"\bgrato\b",
    r"\bgrata\b",

    # --------------------------------------------------------
    # Pedidos genéricos de resposta
    # --------------------------------------------------------

    r"aguardo sua pronta resposta",
    r"aguardando sua pronta resposta",
    r"aguardo sua resposta",
    r"aguardo seu retorno",
    r"aguardamos sua resposta",
    r"aguardamos retorno",
    r"aguardo retorno",
    r"aguardo uma solução rápida",
    r"sinta-se à vontade para entrar em contato",

    # --------------------------------------------------------
    # Introduções genéricas
    # --------------------------------------------------------

    r"estou escrevendo para",
    r"estou entrando em contato para",
    r"estou entrando em contato a respeito de",
    r"venho por meio deste",
    r"trazer à sua atenção",
    r"chamar sua atenção",
    r"um ticket que diz respeito a",

    # --------------------------------------------------------
    # Frases padronizadas de atendimento
    # --------------------------------------------------------

    r"sentimos muito ao saber sobre",
    r"compreendemos sua preocupação",
    r"estamos atualmente investigando o problema",
    r"pedimos desculpas por quaisquer transtornos que isso possa ter ocasionado",
    r"agradecemos sua compreensão",

    # Fórmula de contato completa
    r"se você tiver mais dúvidas,?\s*entre em contato conosco pelo.*?responda este e-mail",

    # --------------------------------------------------------
    # Trechos associados a placeholders
    # --------------------------------------------------------

    # Apresentação pessoal sem informação útil para a classificação
    r"meu nome é\s+e atualmente estou supervisionando as operações no escritório de",

    # Data de detecção ausente
    r"este problema foi detectado pela primeira vez em\s*e",

    # Contato telefônico genérico
    r"entre em contato comigo pelo\s*.*?para mais discussões",

]



# ============================================================
# 4. FUNÇÃO DE LIMPEZA
# ============================================================

def limpar_texto(texto):

    texto = str(texto).lower()

    # Decodificar entidades HTML
    texto = html.unescape(texto)

    # Remover tags HTML e placeholders
    texto = re.sub(r"<[^>]*>", " ", texto)

    # Remover expressões padronizadas
    for expressao in expressoes_remocao:
        texto = re.sub(expressao, " ", texto)

    # Remover pontuação residual, preservando pontos e hífens
    # importantes em versões e identificadores
    texto = re.sub(r"[^\w\s.-]", " ", texto)

    # Normalizar espaços
    texto = re.sub(r"\s+", " ", texto)

    # Remover pontos isolados entre palavras
    texto = re.sub(r"(?<!\w)\.(?!\w)", " ", texto)

    # Normalizar espaços novamente
    texto = re.sub(r"\s+", " ", texto)

    return texto.strip()


# ============================================================
# 5. APLICAR LIMPEZA
# ============================================================

df["texto_limpo"] = df["texto_completo"].apply(limpar_texto)


# ============================================================
# 6. COMPARAÇÃO ENTRE TEXTO ORIGINAL E LIMPO
# ============================================================

tickets_amostra = [2, 28, 45, 46, 63, 71, 88, 98, 111, 117]

for ticket in tickets_amostra:

    linha = df[df["ticket_id"] == ticket]

    if not linha.empty:

        print(f"\n--- Ticket {ticket} ---")

        print("\nORIGINAL:")
        print(linha.iloc[0]["texto_completo"][:1000])

        print("\nLIMPO:")
        print(linha.iloc[0]["texto_limpo"][:1000])
        


# --------------------------------------------------------
# Geração dos embeddings semânticos
# --------------------------------------------------------

modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

textos = df["texto_limpo"].fillna("").tolist()

embeddings = modelo.encode(
    textos,
    convert_to_numpy=True,
    normalize_embeddings=True,
    show_progress_bar=True
)

print("Dimensões dos embeddings:", embeddings.shape)


# --------------------------------------------------------
# Matriz de similaridade semântica
# --------------------------------------------------------

similaridade_semantica = embeddings @ embeddings.T

print("Dimensões da matriz:", similaridade_semantica.shape)
print("\nEstatísticas da similaridade:")
print("Mínimo:", similaridade_semantica.min())
print("Máximo:", similaridade_semantica.max())
print("Média:", similaridade_semantica.mean())
print("Mediana:", np.median(similaridade_semantica))


# --------------------------------------------------------
# Distribuição da similaridade entre tickets distintos
# --------------------------------------------------------

mascara = ~np.eye(len(df), dtype=bool)

similaridades_pares = similaridade_semantica[mascara]

percentis = [0, 10, 25, 50, 75, 90, 95, 99, 100]

for p in percentis:
    print(f"Percentil {p}%: {np.percentile(similaridades_pares, p):.4f}")



# --------------------------------------------------------
# Análise de agrupamentos por limiar semântico
# --------------------------------------------------------

limiares = [0.70, 0.75, 0.80, 0.85]

for limiar in limiares:

    G = nx.Graph()
    G.add_nodes_from(range(len(df)))

    linhas, colunas = np.where(
        np.triu(similaridade_semantica >= limiar, k=1)
    )

    G.add_edges_from(zip(linhas, colunas))

    componentes = list(nx.connected_components(G))

    grupos = [c for c in componentes if len(c) > 1]
    tickets_agrupados = sum(len(c) for c in grupos)
    tickets_isolados = len(df) - tickets_agrupados
    maior_grupo = max((len(c) for c in grupos), default=0)

    print(f"\nLimiar: {limiar}")
    print("Componentes:", len(componentes))
    print("Grupos com mais de um ticket:", len(grupos))
    print("Tickets agrupados:", tickets_agrupados)
    print("Tickets isolados:", tickets_isolados)
    print("Maior grupo:", maior_grupo)
    
    

# --------------------------------------------------------
# Distribuição da similaridade semântica
# --------------------------------------------------------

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


# --------------------------------------------------------
# Clustering hierárquico dos tickets
# --------------------------------------------------------

quantidades_clusters = [8, 10, 12, 15]

resultados_clustering = {}

for n_clusters in quantidades_clusters:

    modelo_cluster = AgglomerativeClustering(
        n_clusters=n_clusters,
        metric="cosine",
        linkage="average"
    )

    labels = modelo_cluster.fit_predict(embeddings)

    resultados_clustering[n_clusters] = labels

    df[f"cluster_{n_clusters}"] = labels

    tamanhos = np.bincount(labels)

    silhouette = silhouette_score(
        embeddings,
        labels,
        metric="cosine"
    )

    print(f"\nQuantidade de clusters: {n_clusters}")
    print(f"Silhouette Score: {silhouette:.4f}")
    print("Tamanho dos grupos:")

    for cluster_id, tamanho in enumerate(tamanhos):
        print(f"Cluster {cluster_id}: {tamanho} tickets")


### vejamos o maior cluster


cluster_id = 1

tickets_cluster = df[df["cluster_8"] == cluster_id][
    ["ticket_id", "subject", "body"]
]

print(f"Total de tickets: {len(tickets_cluster)}")

for _, ticket in tickets_cluster.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Texto: {ticket['body']}")
    
###Não separa bem!

# Selecionar os tickets do maior cluster
indices_cluster = np.where(df["cluster_8"].to_numpy() == 1)[0]

embeddings_cluster = embeddings[indices_cluster]
tickets_cluster = df.iloc[indices_cluster].reset_index(drop=True)

# Similaridade de cosseno entre os 257 tickets
similaridades_cluster = embeddings_cluster @ embeddings_cluster.T

# Testar diferentes limiares
limiares = [0.70, 0.75, 0.80, 0.85]

resultados_comunidades = {}

for limiar in limiares:

    # Construir grafo
    G = nx.Graph()
    G.add_nodes_from(range(len(tickets_cluster)))

    for i in range(len(tickets_cluster)):
        for j in range(i + 1, len(tickets_cluster)):
            similaridade = similaridades_cluster[i, j]

            if similaridade >= limiar:
                G.add_edge(i, j, weight=float(similaridade))

    # Detectar comunidades por modularidade gulosa
    comunidades = nx.community.greedy_modularity_communities(
        G,
        weight="weight"
    )

    comunidades = sorted(
        comunidades,
        key=len,
        reverse=True
    )

    resultados_comunidades[limiar] = comunidades

    tamanhos = [len(comunidade) for comunidade in comunidades]
    isolados = list(nx.isolates(G))

    print(f"\n{'=' * 60}")
    print(f"Limiar: {limiar}")
    print(f"Arestas: {G.number_of_edges()}")
    print(f"Comunidades: {len(comunidades)}")
    print(f"Tickets isolados: {len(isolados)}")
    print(f"Tamanhos das comunidades: {tamanhos}")
    
    
# Maior comunidade do grafo com limiar 0.70
comunidade = resultados_comunidades[0.70][0]

# Recuperar os tickets pertencentes à comunidade
tickets_comunidade = tickets_cluster.iloc[
    sorted(comunidade)
][["ticket_id", "subject", "body"]]

# Exibir os tickets
pd.set_option("display.max_colwidth", None)
pd.set_option("display.max_rows", None)

print(f"Quantidade de tickets: {len(tickets_comunidade)}")

for _, ticket in tickets_comunidade.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Corpo: {ticket['body']}")
    
# Segunda maior comunidade do grafo com limiar 0.70
comunidade = resultados_comunidades[0.70][1]

# Recuperar os tickets pertencentes à comunidade
tickets_comunidade = tickets_cluster.iloc[
    sorted(comunidade)
][["ticket_id", "subject", "body"]]


comunidade = resultados_comunidades[0.70][2]

tickets_comunidade = tickets_cluster.iloc[
    sorted(comunidade)
][["ticket_id", "subject", "body"]]

print(f"Quantidade de tickets: {len(tickets_comunidade)}")

for _, ticket in tickets_comunidade.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Corpo: {ticket['body']}")

# Exibir os tickets
print(f"Quantidade de tickets: {len(tickets_comunidade)}")

for _, ticket in tickets_comunidade.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Corpo: {ticket['body']}")
    
    
comunidade = resultados_comunidades[0.70][3]

tickets_comunidade = tickets_cluster.iloc[
    sorted(comunidade)
][["ticket_id", "subject", "body"]]

print(f"Quantidade de tickets: {len(tickets_comunidade)}")

for _, ticket in tickets_comunidade.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Corpo: {ticket['body']}")
    
    
comunidade = resultados_comunidades[0.70][4]

tickets_comunidade = tickets_cluster.iloc[
    sorted(comunidade)
][["ticket_id", "subject", "body"]]

print(f"Quantidade de tickets: {len(tickets_comunidade)}")

for _, ticket in tickets_comunidade.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Corpo: {ticket['body']}")
    
comunidade = resultados_comunidades[0.70][5]

tickets_comunidade = tickets_cluster.iloc[
    sorted(comunidade)
][["ticket_id", "subject", "body"]]

print(f"Quantidade de tickets: {len(tickets_comunidade)}")

for _, ticket in tickets_comunidade.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Corpo: {ticket['body']}")
    
comunidade = resultados_comunidades[0.70][6]

tickets_comunidade = tickets_cluster.iloc[
    sorted(comunidade)
][["ticket_id", "subject", "body"]]

print(f"Quantidade de tickets: {len(tickets_comunidade)}")

for _, ticket in tickets_comunidade.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Corpo: {ticket['body']}")
    
    
comunidade = resultados_comunidades[0.70][7]

tickets_comunidade = tickets_cluster.iloc[
    sorted(comunidade)
][["ticket_id", "subject", "body"]]

print(f"Quantidade de tickets: {len(tickets_comunidade)}")

for _, ticket in tickets_comunidade.iterrows():
    print("\n" + "=" * 100)
    print(f"Ticket: {ticket['ticket_id']}")
    print(f"Assunto: {ticket['subject']}")
    print(f"Corpo: {ticket['body']}")
    
for i, comunidade in enumerate(resultados_comunidades[0.70][8:], start=9):

    tickets_comunidade = tickets_cluster.iloc[
        sorted(comunidade)
    ][["ticket_id", "subject", "body"]]

    print("\n" + "#" * 120)
    print(f"COMUNIDADE {i} | Quantidade de tickets: {len(tickets_comunidade)}")

    for _, ticket in tickets_comunidade.iterrows():
        print("\n" + "=" * 100)
        print(f"Ticket: {ticket['ticket_id']}")
        print(f"Assunto: {ticket['subject']}")
        print(f"Corpo: {ticket['body']}")
        
        
        
        
        
        
        
        
        

# ==========================================
# TAXONOMIA DE CLASSIFICAÇÃO
# ==========================================

# 1. DOMÍNIOS E EXEMPLOS DE PRODUTOS

dominios = {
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


# 2. PROBLEMAS

problemas = [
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


# ==========================================
# ESTRUTURA DE CLASSIFICAÇÃO DOS TICKETS
# ==========================================

df["dominios"] = [[] for _ in range(len(df))]
df["produtos"] = [[] for _ in range(len(df))]
df["problemas"] = [[] for _ in range(len(df))]

# Prioridade será calculada posteriormente pelo módulo fuzzy
df["prioridade"] = None


# Conferência da estrutura
print(df[
    [
        "ticket_id",
        "subject",
        "dominios",
        "produtos",
        "problemas",
        "prioridade"
    ]
].head())


# ==========================================
# EXPORTAÇÃO DOS TEXTOS PARA INSPEÇÃO, levar para LLM externa pra achar mais classes
# ==========================================



#arquivo_saida = Path("tickets_para_inspecao.txt")

#with open(arquivo_saida, "w", encoding="utf-8") as arquivo:
#    for _, row in df.iterrows():
#        arquivo.write(f"TICKET: {row['ticket_id']}\n")
##        arquivo.write(f"{row['texto_limpo']}\n")
#        arquivo.write("=" * 120 + "\n\n")

#print(f"Arquivo gerado: {arquivo_saida.resolve()}")


# ==========================================
# PREPARAÇÃO DOS TICKETS PARA ANOTAÇÃO
# ==========================================

df["texto"] = (
    df["subject"].fillna("").astype(str)
    + " "
    + df["body"].fillna("").astype(str)
).str.strip()



# ==========================================
# CATÁLOGO DE PRODUTOS E DOMÍNIOS
# ==========================================

catalogo_produtos = {}

for dominio, produtos in dominios.items():
    for produto in produtos:
        catalogo_produtos[produto.lower()] = dominio


def validar_dominios(produtos_identificados, dominios_identificados):

    dominios_validos = set()

    for produto in produtos_identificados:

        dominio = catalogo_produtos.get(produto.lower())

        if dominio:
            dominios_validos.add(dominio)

    dominios_informados = set(dominios_identificados)

    return {
        "validos": list(dominios_validos.intersection(dominios_informados)),
        "inconsistentes": list(dominios_informados - dominios_validos)
    }

##Teste

produtos_teste = ["Cisco"]
dominios_teste = [
    "Redes e infraestrutura",
    "Cloud e computação em nuvem"
]

resultado = validar_dominios(produtos_teste, dominios_teste)

print(resultado)

# ==========================================
# DESCRIÇÕES SEMÂNTICAS DOS DOMÍNIOS
# ==========================================

descricoes_dominios = {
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

descricoes_problemas = {
    "Incidente ou falha funcional":
        "Falha, defeito ou comportamento inesperado de um produto, "
        "equipamento, sistema ou aplicação.",

    "Indisponibilidade":
        "Serviço, sistema ou recurso que está fora do ar, inacessível "
        "ou impossibilitado de funcionar.",

    "Desempenho":
        "Degradação de velocidade, eficiência, capacidade de resposta "
        "ou consumo excessivo de recursos.",

    "Acesso e autenticação":
        "Problemas para acessar sistemas ou recursos, incluindo "
        "credenciais, senhas, permissões e autenticação.",

    "Conectividade":
        "Falhas de conexão ou comunicação entre dispositivos, redes, "
        "sistemas ou serviços.",

    "Instalação":
        "Solicitação ou problema relacionado à instalação de software, "
        "aplicações, equipamentos ou componentes.",

    "Atualização":
        "Problemas relacionados ao processo de atualização de software, "
        "firmware, sistemas ou componentes.",

    "Configuração":
        "Problemas relacionados à configuração, parametrização "
        "ou ajuste de sistemas, aplicações e equipamentos.",

    "Integração":
        "Dificuldades de comunicação ou interoperabilidade entre "
        "sistemas, aplicações, serviços ou componentes.",

    "Sincronização e armazenamento":
        "Problemas de sincronização, persistência, armazenamento, "
        "perda ou inconsistência de dados.",

    "Cobrança e faturamento":
        "Divergências em cobranças, valores faturados, pagamentos, "
        "faturas ou encargos financeiros.",

    "Troca, devolução e reembolso":
        "Solicitações de substituição ou troca de produtos, devolução "
        "de mercadorias ou reembolso de valores.",

    "Entrega e pedido":
        "Problemas relacionados a pedidos, processamento de compras, "
        "envio, transporte ou atraso na entrega.",

    "Compra e informação comercial":
        "Dúvidas ou solicitações sobre aquisição de produtos, "
        "preços, disponibilidade, condições comerciais ou vendas.",

    "Orientação e consultoria":
        "Solicitação de instruções, esclarecimentos, recomendações "
        "ou aconselhamento técnico e operacional.",

    "Melhoria ou otimização":
        "Solicitações para melhorar eficiência, reduzir custos, "
        "otimizar processos ou aprimorar o funcionamento de sistemas."
}

# ==========================================
# EMBEDDINGS DAS REFERÊNCIAS
# ==========================================

embeddings_descricoes_dominios = {}

for dominio, descricoes in descricoes_dominios.items():

    embeddings_referencia = modelo.encode(
        descricoes,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings_descricoes_dominios[dominio] = embeddings_referencia
    
    
# ==========================================
# SIMILARIDADE DOS TICKETS COM OS DOMÍNIOS
# ==========================================

similaridades_dominios = pd.DataFrame(index=df.index)

for dominio, embeddings_referencia in embeddings_descricoes_dominios.items():

    similaridades = embeddings @ embeddings_referencia.T

    # Maior similaridade entre o ticket e as descrições daquele domínio
    similaridades_dominios[dominio] = similaridades.max(axis=1)
    
    
# ==========================================
# INSPEÇÃO DAS SIMILARIDADES ---> Auditoria
# ==========================================

for indice in [0, 1, 2, 3, 4]:

    scores = similaridades_dominios.iloc[indice].sort_values(
        ascending=False
    )

    print("\n" + "=" * 80)
    print("Ticket:", df.iloc[indice]["ticket_id"])
    print("Assunto:", df.iloc[indice]["subject"])

    print("\nDomínios mais semelhantes:")

    print(scores.head(5))
    


api_key = os.getenv("GROQ_API_KEY")
cliente = Groq(api_key=api_key)

print("Cliente Groq configurado!")

# Consulta os modelos disponíveis na sua conta
modelos_disponiveis = cliente.models.list()
i
for modelo_groq in modelos_disponiveis.data:
    print(modelo_groq.id)
    
modelo_groq = "openai/gpt-oss-20b"

resposta = cliente.chat.completions.create(
    model=modelo_groq,
    messages=[
        {
            "role": "user",
            "content": "Responda em português: explique brevemente o que é um ticket de suporte técnico."
        }
    ]
)

print(resposta.choices[0].message.content)

print(df[["ticket_id", "texto"]].head(1).to_string(index=False))



ticket = df.iloc[0]

def classificar_ticket(ticket):

    prompt = f"""
Você é um especialista em classificação de tickets de suporte técnico.

Classifique o ticket abaixo utilizando EXCLUSIVAMENTE as categorias fornecidas.

DOMÍNIOS PERMITIDOS:
{json.dumps(list(dominios.keys()), ensure_ascii=False)}

PRODUTOS PERMITIDOS:
{json.dumps(list(catalogo_produtos.keys()), ensure_ascii=False)}

PROBLEMAS PERMITIDOS:
{json.dumps(problemas, ensure_ascii=False)}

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
    "ticket_id": {int(ticket['ticket_id'])},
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

    resposta = cliente.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )

    return resposta.choices[0].message.content



resultados = []

for i in range(10):
    resultado = classificar_ticket(df.iloc[i])
    resultados.append(resultado)

    print(f"\n{'='*80}")
    print(f"TICKET: {df.iloc[i]['ticket_id']}")
    print(resultado)

for i in range(10):
    ticket = df.iloc[i]

    print("\n" + "=" * 100)
    print(f"TICKET ID: {ticket['ticket_id']}")
    print("=" * 100)
    print(ticket["texto"])
    
    
embeddings_dominios = {
    dominio: modelo.encode(
        descricoes,
        convert_to_numpy=True,
        normalize_embeddings=True
    )
    for dominio, descricoes in descricoes_dominios.items()
}

embeddings_problemas = modelo.encode(
    list(descricoes_problemas.values()),
    convert_to_numpy=True,
    normalize_embeddings=True
)


def analisar_similaridade(indice):

    embedding_ticket = embeddings[indice].reshape(1, -1)

    print(f"\nTICKET: {df.iloc[indice]['ticket_id']}")

    # DOMÍNIOS
    print("\n--- DOMÍNIOS ---")

    resultados_dominios = []

    for dominio, vetores in embeddings_dominios.items():

        similaridades = cosine_similarity(
            embedding_ticket,
            vetores
        )[0]

        maior_similaridade = similaridades.max()

        resultados_dominios.append(
            (dominio, maior_similaridade)
        )

    for categoria, similaridade in sorted(
        resultados_dominios,
        key=lambda x: x[1],
        reverse=True
    ):
        print(f"{categoria}: {similaridade:.4f}")

    # PROBLEMAS
    print("\n--- PROBLEMAS ---")

    similaridades = cosine_similarity(
        embedding_ticket,
        embeddings_problemas
    )[0]

    resultados_problemas = sorted(
        zip(descricoes_problemas.keys(), similaridades),
        key=lambda x: x[1],
        reverse=True
    )

    for categoria, similaridade in resultados_problemas:
        print(f"{categoria}: {similaridade:.4f}")
        
analisar_similaridade(0)
analisar_similaridade(1)


## Desmepate


def refinar_categorias(categorias_llm, similaridades, margem=0.15):

    # Remove duplicatas, preservando a ordem
    categorias = list(dict.fromkeys(categorias_llm))

    if len(categorias) <= 1:
        return categorias

    # Ordena somente as categorias indicadas pela LLM
    ordenadas = sorted(
        categorias,
        key=lambda categoria: similaridades[categoria],
        reverse=True
    )

    maior = similaridades[ordenadas[0]]
    segunda = similaridades[ordenadas[1]]

    diferenca = maior - segunda

    if diferenca >= margem:
        return [ordenadas[0]]

    return categorias

def refinar_ticket(indice, dominios_llm, problemas_llm):

    embedding_ticket = embeddings[indice]

    # Similaridade dos domínios
    scores_dominios = {}

    for dominio, vetores in embeddings_dominios.items():

        similaridades = np.dot(vetores, embedding_ticket)

        scores_dominios[dominio] = float(similaridades.max())

    # Similaridade dos problemas
    similaridades_problemas = np.dot(
        embeddings_problemas,
        embedding_ticket
    )

    scores_problemas = dict(
        zip(
            descricoes_problemas.keys(),
            similaridades_problemas.astype(float)
        )
    )

    # Refinamento somente entre os rótulos da LLM
    dominios_refinados = refinar_categorias(
        dominios_llm,
        scores_dominios
    )

    problemas_refinados = refinar_categorias(
        problemas_llm,
        scores_problemas
    )

    return {
        "dominios_originais": dominios_llm,
        "dominios_refinados": dominios_refinados,
        "problemas_originais": problemas_llm,
        "problemas_refinados": problemas_refinados,
        "similaridades_dominios": {
            categoria: scores_dominios[categoria]
            for categoria in dominios_llm
        },
        "similaridades_problemas": {
            categoria: scores_problemas[categoria]
            for categoria in problemas_llm
        }
    }


teste_2 = refinar_ticket(
    0,
    ["Desenvolvimento de software e gestão de projetos"],
    ["Incidente ou falha funcional", "Desempenho"]
)

teste_28 = refinar_ticket(
    1,
    ["Hardware e equipamentos"],
    ["Incidente ou falha funcional", "Atualização"]
)

print("TICKET 2")
print(json.dumps(teste_2, indent=4, ensure_ascii=False))

print("\nTICKET 28")
print(json.dumps(teste_28, indent=4, ensure_ascii=False))




#ROtular


# Colunas finais da rotulagem
for coluna in ["produto", "dominio", "problema", "auditoria_rotulagem"]:
    if coluna not in df.columns:
        df[coluna] = None

if "status_rotulagem" not in df.columns:
    df["status_rotulagem"] = "pendente"


def salvar_rotulagem():
    df_exportacao = df.copy()

    # Serializa listas e dicionários como JSON para preservar a estrutura no CSV
    colunas_json = [
        "produto",
        "dominio",
        "problema",
        "auditoria_rotulagem"
    ]

    for coluna in colunas_json:
        df_exportacao[coluna] = df_exportacao[coluna].apply(
            lambda valor: json.dumps(valor, ensure_ascii=False)
            if isinstance(valor, (list, dict))
            else valor
        )

    df_exportacao.to_csv(
        "tickets_rotulados.csv",
        index=False,
        encoding="utf-8-sig"
    )
    
processados = 0

for indice in range(len(df)):

    # Não repetir tickets já processados
    if df.at[indice, "status_rotulagem"] == "concluido":
        continue

    try:
        # 1. Classificação pela LLM
        resposta = classificar_ticket(df.iloc[indice])
        resultado_llm = json.loads(resposta)

        dominios_llm = resultado_llm.get("dominios", [])
        produtos_llm = resultado_llm.get("produtos", [])
        problemas_llm = resultado_llm.get("problemas", [])
        evidencias = resultado_llm.get("evidencias", {})

        # 2. Validar produtos contra o catálogo
        produtos_validos = list(dict.fromkeys(
            produto.strip().lower()
            for produto in produtos_llm
            if produto.strip().lower() in catalogo_produtos
        ))

        # 3. Validar consistência entre produtos e domínios
        if produtos_validos:
            validacao = validar_dominios(
                produtos_validos,
                dominios_llm
            )
            dominios_validos = validacao["validos"]
        else:
            # Sem produto identificado no catálogo, preservar os domínios
            dominios_validos = dominios_llm.copy()

        # 4. Refinar domínios e problemas com embeddings
        refinamento = refinar_ticket(
            indice,
            dominios_validos,
            problemas_llm
        )

        # 5. Armazenar os rótulos finais
        df.at[indice, "produto"] = produtos_validos
        df.at[indice, "dominio"] = refinamento["dominios_refinados"]
        df.at[indice, "problema"] = refinamento["problemas_refinados"]

        # 6. Guardar informações para auditoria
        df.at[indice, "auditoria_rotulagem"] = {
            "dominios_llm": dominios_llm,
            "produtos_llm": produtos_llm,
            "problemas_llm": problemas_llm,
            "evidencias": evidencias,
            "refinamento": refinamento
        }

        df.at[indice, "status_rotulagem"] = "concluido"
        processados += 1

        print(
            f"Ticket {df.at[indice, 'ticket_id']} concluído "
            f"({processados} novos processados)"
        )

        # Salvar checkpoint a cada 10 tickets concluídos
        if processados % 10 == 0:
            salvar_rotulagem()
            print("Checkpoint salvo.")

    except Exception as erro:
        print(
            f"Erro no ticket {df.at[indice, 'ticket_id']}: {erro}"
        )

        df.at[indice, "status_rotulagem"] = "erro"
        salvar_rotulagem()

        print("Progresso salvo. Execução interrompida.")
        break

# Salvar o resultado final, inclusive se restarem menos de 10 tickets
salvar_rotulagem()

print("\nProcessamento encerrado.")
print(df["status_rotulagem"].value_counts(dropna=False))


print(df[
    ["ticket_id", "produto", "dominio", "problema", "status_rotulagem"]
].head(15))



print("\nStatus:")
print(df["status_rotulagem"].value_counts(dropna=False))

print("\nTickets ainda não concluídos:")
print(
    df.loc[
        df["status_rotulagem"] != "concluido",
        ["ticket_id", "status_rotulagem"]
    ]
)