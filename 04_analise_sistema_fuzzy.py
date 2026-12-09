
# -*- coding: utf-8 -*-
"""
Sistema fuzzy para classificação de prioridade de tickets.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ============================================================
# 1. CONFIGURAÇÕES
# ============================================================

DIRETORIO_DADOS = Path(r"D:\Codigos_VSCODE\desafio_voll")
CAMINHO_CSV = DIRETORIO_DADOS / "tickets_rotulados.csv"

COLUNAS_JSON = [
    "produto",
    "dominio",
    "problema",
    "auditoria_rotulagem"
]

COLUNAS_ENTRADA = [
    "impacto",
    "abrangencia",
    "criticidade",
    "alternativa_disponivel"
]

COLUNAS_FUZZY = COLUNAS_ENTRADA + [
    "indice_prioridade",
    "prioridade"
]


# ============================================================
# 2. LEITURA E PREPARAÇÃO DOS DADOS
# ============================================================

def reconstruir_json(valor, valor_padrao):
    """Reconstrói valores JSON armazenados em células do CSV."""

    if isinstance(valor, str) and valor.strip():
        return json.loads(valor)

    return valor_padrao


def carregar_dados(caminho):
    """Carrega os tickets e reconstrói as colunas serializadas em JSON."""

    df = pd.read_csv(caminho, encoding="utf-8-sig")

    for coluna in COLUNAS_JSON:
        if coluna in df.columns:
            valor_padrao = {} if coluna == "auditoria_rotulagem" else []

            df[coluna] = df[coluna].apply(
                lambda valor: reconstruir_json(valor, valor_padrao)
            )

    return df


def preparar_colunas_fuzzy(df):
    """Garante a existência das colunas utilizadas pelo sistema fuzzy."""

    df = df.copy()

    for coluna in COLUNAS_FUZZY:
        if coluna not in df.columns:
            df[coluna] = None

    return df


# ============================================================
# 3. EXECUÇÃO DO CARREGAMENTO
# ============================================================

df_rotulado = carregar_dados(CAMINHO_CSV)
df_rotulado = preparar_colunas_fuzzy(df_rotulado)

print(f"Arquivo carregado: {CAMINHO_CSV.resolve()}")
print(f"Total de tickets: {len(df_rotulado)}")

if "status_rotulagem" in df_rotulado.columns:
    print("\nStatus da rotulagem:")
    print(df_rotulado["status_rotulagem"].value_counts(dropna=False))

print("\nColunas disponíveis:")
print(df_rotulado.columns.tolist())

print("\nEstrutura das variáveis fuzzy:")
print(df_rotulado[["ticket_id"] + COLUNAS_FUZZY].head())




# ============================================================
# 4. AVALIAÇÕES DIDÁTICAS
# ============================================================

AVALIACOES_FUZZY = {
    2:   [6, 2, 5, 3],
    28:  [3, 1, 2, 5],
    45:  [3, 3, 4, 7],
    46:  [3, 1, 2, 4],
    63:  [5, 1, 4, 3],
    71:  [5, 4, 5, 5],
    88:  [2, 1, 2, 8],
    98:  [9, 8, 9, 1],
    111: [3, 4, 5, 7],
    117: [10, 9, 10, 0]
}


def aplicar_avaliacoes(df, avaliacoes):
    """Atribui os valores didáticos às variáveis de entrada dos tickets."""

    for ticket_id, valores in avaliacoes.items():

        mascara = df["ticket_id"] == ticket_id

        if not mascara.any():
            print(f"Aviso: ticket {ticket_id} não encontrado.")
            continue

        df.loc[mascara, COLUNAS_ENTRADA] = valores

    return df


df_rotulado = aplicar_avaliacoes(
    df_rotulado,
    AVALIACOES_FUZZY
)


# ============================================================
# 5. CONSTRUÇÃO DAS VARIÁVEIS FUZZY
# ============================================================


def criar_variaveis_fuzzy():
    """Cria as variáveis de entrada e saída do sistema Mamdani."""

    universo_entrada = np.arange(0, 10.1, 0.1)

    impacto = ctrl.Antecedent(universo_entrada, "impacto")
    abrangencia = ctrl.Antecedent(universo_entrada, "abrangencia")
    criticidade = ctrl.Antecedent(universo_entrada, "criticidade")
    alternativa = ctrl.Antecedent(universo_entrada, "alternativa")

    # Funções de pertinência do impacto.
    impacto["baixo"] = fuzz.trapmf(
        universo_entrada, [0, 0, 2, 4]
    )
    impacto["medio"] = fuzz.trimf(
        universo_entrada, [2, 5, 8]
    )
    impacto["alto"] = fuzz.trapmf(
        universo_entrada, [6, 8, 10, 10]
    )

    # Funções de pertinência da abrangência.
    abrangencia["baixa"] = fuzz.trapmf(
        universo_entrada, [0, 0, 2, 4]
    )
    abrangencia["media"] = fuzz.trimf(
        universo_entrada, [2, 5, 8]
    )
    abrangencia["alta"] = fuzz.trapmf(
        universo_entrada, [6, 8, 10, 10]
    )

    # Funções de pertinência da criticidade.
    criticidade["baixa"] = fuzz.trapmf(
        universo_entrada, [0, 0, 2, 4]
    )
    criticidade["media"] = fuzz.trimf(
        universo_entrada, [2, 5, 8]
    )
    criticidade["alta"] = fuzz.trapmf(
        universo_entrada, [6, 8, 10, 10]
    )

    # Funções de pertinência da disponibilidade de alternativa.
    alternativa["baixa"] = fuzz.trapmf(
        universo_entrada, [0, 0, 2, 4]
    )
    alternativa["media"] = fuzz.trimf(
        universo_entrada, [2, 5, 8]
    )
    alternativa["alta"] = fuzz.trapmf(
        universo_entrada, [6, 8, 10, 10]
    )

    # Variável de saída: índice de prioridade.
    prioridade = ctrl.Consequent(
        np.arange(0, 100.1, 0.1),
        "prioridade"
    )

    prioridade["P4"] = fuzz.trapmf(
        prioridade.universe, [0, 0, 15, 30]
    )
    prioridade["P3"] = fuzz.trimf(
        prioridade.universe, [20, 40, 60]
    )
    prioridade["P2"] = fuzz.trimf(
        prioridade.universe, [50, 70, 90]
    )
    prioridade["P1"] = fuzz.trapmf(
        prioridade.universe, [75, 90, 100, 100]
    )

    prioridade.defuzzify_method = "centroid"

    return impacto, abrangencia, criticidade, alternativa, prioridade



(
    fuzzy_impacto,
    fuzzy_abrangencia,
    fuzzy_criticidade,
    fuzzy_alternativa,
    fuzzy_prioridade
) = criar_variaveis_fuzzy()



# ============================================================
# 6. BASE DE REGRAS FUZZY
# ============================================================

def criar_regras_fuzzy(
    impacto,
    abrangencia,
    criticidade,
    alternativa,
    prioridade
):
    """Define as regras de inferência do sistema Mamdani."""

    regras = [

        # P1 - Prioridade crítica
        ctrl.Rule(
            impacto["alto"] &
            abrangencia["alta"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P1"]
        ),

        ctrl.Rule(
            impacto["alto"] &
            abrangencia["alta"] &
            criticidade["alta"],
            prioridade["P1"]
        ),

        # P2 - Prioridade alta
        ctrl.Rule(
            impacto["alto"] &
            abrangencia["media"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P2"]
        ),

        ctrl.Rule(
            impacto["alto"] &
            abrangencia["baixa"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P2"]
        ),

        ctrl.Rule(
            impacto["medio"] &
            abrangencia["alta"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P2"]
        ),

        ctrl.Rule(
            impacto["medio"] &
            abrangencia["media"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P2"]
        ),

        # P3 - Prioridade moderada
        ctrl.Rule(
            impacto["medio"] &
            abrangencia["baixa"] &
            criticidade["media"] &
            alternativa["baixa"],
            prioridade["P3"]
        ),

        ctrl.Rule(
            impacto["medio"] &
            abrangencia["media"] &
            criticidade["media"] &
            alternativa["media"],
            prioridade["P3"]
        ),

        # P4 - Prioridade baixa
        ctrl.Rule(
            impacto["baixo"] &
            abrangencia["baixa"] &
            criticidade["baixa"],
            prioridade["P4"]
        ),

        ctrl.Rule(
            impacto["baixo"] &
            abrangencia["media"] &
            criticidade["media"] &
            alternativa["alta"],
            prioridade["P4"]
        ),

        ctrl.Rule(
            impacto["baixo"] &
            abrangencia["baixa"] &
            criticidade["media"] &
            alternativa["alta"],
            prioridade["P4"]
        )
    ]

    return regras


# ============================================================
# 7. CONSTRUÇÃO DO SISTEMA
# ============================================================

fuzzy_regras = criar_regras_fuzzy(
    fuzzy_impacto,
    fuzzy_abrangencia,
    fuzzy_criticidade,
    fuzzy_alternativa,
    fuzzy_prioridade
)

fuzzy_sistema = ctrl.ControlSystem(fuzzy_regras)




# ============================================================
# 6. BASE DE REGRAS FUZZY
# ============================================================

def criar_regras_fuzzy(
    impacto,
    abrangencia,
    criticidade,
    alternativa,
    prioridade
):
    """Define as regras de inferência do sistema Mamdani."""

    regras = [

        # P1 - Prioridade crítica
        ctrl.Rule(
            impacto["alto"] &
            abrangencia["alta"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P1"]
        ),

        ctrl.Rule(
            impacto["alto"] &
            abrangencia["alta"] &
            criticidade["alta"],
            prioridade["P1"]
        ),

        # P2 - Prioridade alta
        ctrl.Rule(
            impacto["alto"] &
            abrangencia["media"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P2"]
        ),

        ctrl.Rule(
            impacto["alto"] &
            abrangencia["baixa"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P2"]
        ),

        ctrl.Rule(
            impacto["medio"] &
            abrangencia["alta"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P2"]
        ),

        ctrl.Rule(
            impacto["medio"] &
            abrangencia["media"] &
            criticidade["alta"] &
            alternativa["baixa"],
            prioridade["P2"]
        ),

        # P3 - Prioridade moderada
        ctrl.Rule(
            impacto["medio"] &
            abrangencia["baixa"] &
            criticidade["media"] &
            alternativa["baixa"],
            prioridade["P3"]
        ),

        ctrl.Rule(
            impacto["medio"] &
            abrangencia["media"] &
            criticidade["media"] &
            alternativa["media"],
            prioridade["P3"]
        ),

        # P4 - Prioridade baixa
        ctrl.Rule(
            impacto["baixo"] &
            abrangencia["baixa"] &
            criticidade["baixa"],
            prioridade["P4"]
        ),

        ctrl.Rule(
            impacto["baixo"] &
            abrangencia["media"] &
            criticidade["media"] &
            alternativa["alta"],
            prioridade["P4"]
        ),

        ctrl.Rule(
            impacto["baixo"] &
            abrangencia["baixa"] &
            criticidade["media"] &
            alternativa["alta"],
            prioridade["P4"]
        )
    ]

    return regras


# ============================================================
# 7. CONSTRUÇÃO DO SISTEMA
# ============================================================

fuzzy_regras = criar_regras_fuzzy(
    fuzzy_impacto,
    fuzzy_abrangencia,
    fuzzy_criticidade,
    fuzzy_alternativa,
    fuzzy_prioridade
)

fuzzy_sistema = ctrl.ControlSystem(fuzzy_regras)



# ============================================================
# 8. CLASSIFICAÇÃO DA PRIORIDADE
# ============================================================

def classificar_prioridade(indice):
    """Converte o índice de prioridade na classe correspondente."""

    if indice >= 75:
        return "P1"

    if indice >= 50:
        return "P2"

    if indice >= 25:
        return "P3"

    return "P4"


def calcular_prioridade(linha, sistema):
    """Executa a inferência fuzzy para um ticket."""

    simulador = ctrl.ControlSystemSimulation(sistema)

    simulador.input["impacto"] = float(linha["impacto"])
    simulador.input["abrangencia"] = float(linha["abrangencia"])
    simulador.input["criticidade"] = float(linha["criticidade"])
    simulador.input["alternativa"] = float(
        linha["alternativa_disponivel"]
    )

    simulador.compute()

    indice = float(simulador.output["prioridade"])
    prioridade = classificar_prioridade(indice)

    return indice, prioridade


# ============================================================
# 9. CLASSIFICAÇÃO DOS TICKETS DE TESTE
# ============================================================

def classificar_tickets_teste(df, ticket_ids, sistema):
    """Calcula e registra a prioridade dos tickets selecionados."""

    for ticket_id in ticket_ids:

        mascara = df["ticket_id"] == ticket_id

        if not mascara.any():
            print(f"Ticket {ticket_id} não encontrado.")
            continue

        linha = df.loc[mascara].iloc[0]

        indice, prioridade = calcular_prioridade(
            linha,
            sistema
        )

        df.loc[mascara, "indice_prioridade"] = indice
        df.loc[mascara, "prioridade"] = prioridade

        print(
            f"Ticket {ticket_id}: "
            f"Índice = {indice:.2f} | "
            f"Prioridade = {prioridade}"
        )

    return df


fuzzy_tickets_teste = list(AVALIACOES_FUZZY.keys())

df_rotulado = classificar_tickets_teste(
    df_rotulado,
    fuzzy_tickets_teste,
    fuzzy_sistema
)


# ============================================================
# 10. RESULTADOS DA CLASSIFICAÇÃO
# ============================================================

def exibir_resultados_fuzzy(df, ticket_ids):
    """Exibe os resultados da classificação dos tickets selecionados."""

    colunas = ["ticket_id"] + COLUNAS_FUZZY

    resultados = (
        df.loc[df["ticket_id"].isin(ticket_ids), colunas]
        .sort_values("ticket_id")
    )

    print("\nResultados da classificação fuzzy:")
    print(resultados.to_string(index=False))

    return resultados


fuzzy_resultados = exibir_resultados_fuzzy(
    df_rotulado,
    fuzzy_tickets_teste
)



# ============================================================
# 11. VISUALIZAÇÃO DAS FUNÇÕES DE PERTINÊNCIA
# ============================================================

def plotar_funcoes_pertinencia(variaveis, titulo, caminho_saida):
    """Gera gráficos das funções de pertinência das variáveis fuzzy."""

    quantidade = len(variaveis)

    fig, eixos = plt.subplots(
        1,
        quantidade,
        figsize=(6 * quantidade, 5)
    )

    if quantidade == 1:
        eixos = [eixos]

    for eixo, variavel in zip(eixos, variaveis):

        for nome, termo in variavel.terms.items():
            eixo.plot(
                variavel.universe,
                termo.mf,
                label=nome
            )

        eixo.set_title(variavel.label)
        eixo.set_xlabel("Valor")
        eixo.set_ylabel("Grau de pertinência")
        eixo.set_ylim(0, 1.05)
        eixo.grid(True, alpha=0.3)
        eixo.legend()

    fig.suptitle(titulo)
    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=300, bbox_inches="tight")

    plt.show()


# Funções de pertinência das entradas
fuzzy_entradas = [
    fuzzy_impacto,
    fuzzy_abrangencia,
    fuzzy_criticidade,
    fuzzy_alternativa
]

plotar_funcoes_pertinencia(
    fuzzy_entradas,
    "Funções de pertinência das variáveis de entrada",
    DIRETORIO_DADOS / "funcoes_pertinencia_entradas.png"
)


# Funções de pertinência da saída
def plotar_pertinencia_saida(variavel, caminho_saida):
    """Gera o gráfico das funções de pertinência da saída fuzzy."""

    fig, eixo = plt.subplots(figsize=(10, 5))

    for nome, termo in variavel.terms.items():
        eixo.plot(
            variavel.universe,
            termo.mf,
            label=nome
        )

    eixo.set_title("Funções de pertinência da prioridade")
    eixo.set_xlabel("Índice de prioridade")
    eixo.set_ylabel("Grau de pertinência")
    eixo.set_ylim(0, 1.05)
    eixo.grid(True, alpha=0.3)
    eixo.legend(title="Prioridade")

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=300, bbox_inches="tight")

    plt.show()


plotar_pertinencia_saida(
    fuzzy_prioridade,
    DIRETORIO_DADOS / "funcoes_pertinencia_saida.png"
)



# ============================================================
# 12. GRÁFICO DAS PRIORIDADES DOS TICKETS
# ============================================================

CORES_PRIORIDADE = {
    "P1": "red",
    "P2": "orange",
    "P3": "gold",
    "P4": "green"
}


def plotar_prioridades(df, ticket_ids, caminho_saida):
    """Compara os índices de prioridade dos tickets selecionados."""

    tickets = df[
        df["ticket_id"].isin(ticket_ids)
    ].copy()

    tickets = tickets.dropna(subset=["indice_prioridade"])
    tickets = tickets.sort_values("indice_prioridade")

    fig, eixo = plt.subplots(figsize=(10, 6))

    for indice_linha, ticket in enumerate(tickets.itertuples()):

        eixo.barh(
            indice_linha,
            ticket.indice_prioridade,
            color=CORES_PRIORIDADE[ticket.prioridade]
        )

        eixo.text(
            ticket.indice_prioridade + 1,
            indice_linha,
            f"{ticket.prioridade} ({ticket.indice_prioridade:.1f})",
            va="center"
        )

    eixo.set_yticks(range(len(tickets)))
    eixo.set_yticklabels(tickets["ticket_id"].astype(str))
    eixo.set_xlabel("Índice de prioridade")
    eixo.set_ylabel("ID do ticket")
    eixo.set_title("Classificação dos tickets pelo sistema fuzzy")
    eixo.set_xlim(0, 110)
    eixo.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=300, bbox_inches="tight")

    plt.show()


plotar_prioridades(
    df_rotulado,
    fuzzy_tickets_teste,
    DIRETORIO_DADOS / "tickets_classificados.png"
)


# ============================================================
# 13. VISUALIZAÇÃO DA BASE DE REGRAS
# ============================================================

def plotar_regras(regras, caminho_saida):
    """Exibe a base de regras do sistema fuzzy."""

    textos_regras = [str(regra) for regra in regras]

    fig, eixo = plt.subplots(
        figsize=(15, max(5, len(textos_regras) * 0.8))
    )

    eixo.axis("off")
    eixo.set_title(
        "Base de regras do sistema fuzzy — Mamdani",
        fontsize=14,
        pad=20
    )

    for indice, texto in enumerate(textos_regras):

        eixo.text(
            0.02,
            1 - (indice + 1) / (len(textos_regras) + 1),
            f"Regra {indice + 1}: {texto}",
            fontsize=9,
            va="center",
            wrap=True
        )

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=300, bbox_inches="tight")

    plt.show()


plotar_regras(
    fuzzy_regras,
    DIRETORIO_DADOS / "base_regras_fuzzy.png"
)



# ============================================================
# 14. SUPERFÍCIE DE DECISÃO
# ============================================================

def plotar_superficie_decisao(
    sistema,
    caminho_saida,
    criticidade=5,
    alternativa=5
):
    """Gera a superfície 3D de decisão do sistema fuzzy."""

    valores_eixo = np.arange(0, 10.1, 0.5)

    eixo_x, eixo_y = np.meshgrid(
        valores_eixo,
        valores_eixo
    )

    eixo_z = np.full(eixo_x.shape, np.nan)

    for i in range(eixo_x.shape[0]):
        for j in range(eixo_x.shape[1]):

            simulador = ctrl.ControlSystemSimulation(sistema)

            simulador.input["impacto"] = float(eixo_x[i, j])
            simulador.input["abrangencia"] = float(eixo_y[i, j])
            simulador.input["criticidade"] = float(criticidade)
            simulador.input["alternativa"] = float(alternativa)

            try:
                simulador.compute()
                eixo_z[i, j] = simulador.output["prioridade"]

            except (ValueError, KeyError):
                continue

    fig = plt.figure(figsize=(11, 8))
    eixo = fig.add_subplot(111, projection="3d")

    superficie = eixo.plot_surface(
        eixo_x,
        eixo_y,
        eixo_z,
        cmap="viridis",
        edgecolor="none",
        alpha=0.9
    )

    eixo.set_title("Superfície de decisão do sistema fuzzy")
    eixo.set_xlabel("Impacto")
    eixo.set_ylabel("Abrangência")
    eixo.set_zlabel("Índice de prioridade")

    fig.colorbar(
        superficie,
        ax=eixo,
        shrink=0.6,
        label="Índice de prioridade"
    )

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=300, bbox_inches="tight")

    plt.show()


plotar_superficie_decisao(
    fuzzy_sistema,
    DIRETORIO_DADOS / "superficie_decisao_3d.png"
)



# ============================================================
# 15. ANÁLISE DA ATIVAÇÃO DAS REGRAS
# ============================================================

def analisar_ativacao_regras(
    df,
    ticket_id,
    regras,
    sistema,
    caminho_saida
):
    """Analisa e plota o grau de ativação das regras para um ticket."""

    ticket = df.loc[df["ticket_id"] == ticket_id]

    if ticket.empty:
        raise ValueError(f"Ticket {ticket_id} não encontrado.")

    linha = ticket.iloc[0]

    simulador = ctrl.ControlSystemSimulation(sistema)

    simulador.input["impacto"] = float(linha["impacto"])
    simulador.input["abrangencia"] = float(linha["abrangencia"])
    simulador.input["criticidade"] = float(linha["criticidade"])
    simulador.input["alternativa"] = float(
        linha["alternativa_disponivel"]
    )

    simulador.compute()

    ativacoes = []

    for indice, regra in enumerate(regras):

        ativacao = regra.aggregate_firing[simulador]

        ativacoes.append(
            (f"Regra {indice + 1}", float(ativacao or 0))
        )

    ativacoes.sort(
        key=lambda item: item[1],
        reverse=True
    )

    nomes_regras = [item[0] for item in ativacoes]
    valores_regras = [item[1] for item in ativacoes]

    fig, eixo = plt.subplots(figsize=(10, 6))

    eixo.barh(
        nomes_regras[::-1],
        valores_regras[::-1]
    )

    eixo.set_title(
        f"Ativação das regras fuzzy — Ticket {ticket_id}"
    )
    eixo.set_xlabel("Grau de ativação")
    eixo.set_ylabel("Regras")
    eixo.set_xlim(0, 1)
    eixo.grid(axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(caminho_saida, dpi=300, bbox_inches="tight")

    plt.show()

    print(f"Ticket: {ticket_id}")
    print(f"Índice de prioridade: {simulador.output['prioridade']:.2f}")
    print(f"Prioridade: {linha['prioridade']}")

    return simulador, ativacoes


# ============================================================
# 16. EXECUÇÃO DA ANÁLISE DE UM TICKET
# ============================================================

TICKET_VISUALIZADO = 98

fuzzy_simulador, fuzzy_ativacoes = analisar_ativacao_regras(
    df_rotulado,
    TICKET_VISUALIZADO,
    fuzzy_regras,
    fuzzy_sistema,
    DIRETORIO_DADOS / f"inferencia_ticket_{TICKET_VISUALIZADO}.png"
)
