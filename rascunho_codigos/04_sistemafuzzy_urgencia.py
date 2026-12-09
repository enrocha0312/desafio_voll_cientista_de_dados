# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 17:03:45 2026

@author: nepor
"""
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import pandas as pd
import json
import os
import numpy as fuzzy_np
import skfuzzy as fuzzy_fuzz
from skfuzzy import control as fuzzy_ctrl

caminho_csv = r"D:\Codigos_VSCODE\desafio_voll\tickets_rotulados.csv"

df_rotulado = pd.read_csv(caminho_csv, encoding="utf-8-sig")

# Reconstruir listas e dicionários armazenados como JSON no CSV
colunas_json = [
    "produto",
    "dominio",
    "problema",
    "auditoria_rotulagem"
]

for coluna in colunas_json:
    if coluna in df_rotulado.columns:
        df_rotulado[coluna] = df_rotulado[coluna].apply(
            lambda valor: json.loads(valor)
            if isinstance(valor, str) and valor.strip()
            else ([] if coluna != "auditoria_rotulagem" else {})
        )

print("Arquivo carregado:", os.path.abspath(caminho_csv))
print("Total de tickets:", len(df_rotulado))

if "status_rotulagem" in df_rotulado.columns:
    print("\nStatus da rotulagem:")
    print(df_rotulado["status_rotulagem"].value_counts(dropna=False))

print("\nColunas:")
print(df_rotulado.columns.tolist())


# Entradas do sistema fuzzy
colunas_fuzzy = [
    "impacto",
    "abrangencia",
    "criticidade",
    "alternativa_disponivel",
    "indice_prioridade",
    "prioridade"
]

for coluna in colunas_fuzzy:
    if coluna not in df_rotulado.columns:
        df_rotulado[coluna] = None

print(df_rotulado[
    ["ticket_id"] + colunas_fuzzy
].head())

colunas_visualizacao = [
    "ticket_id",
    "subject",
    "body",
    "produto",
    "dominio",
    "problema"
]

for _, ticket in df_rotulado.head(10).iterrows():
    print("\n" + "=" * 90)
    print(f"TICKET: {ticket['ticket_id']}")
    print(f"ASSUNTO: {ticket['subject']}")
    print(f"DESCRIÇÃO: {ticket['body']}")
    print(f"PRODUTO: {ticket['produto']}")
    print(f"DOMÍNIO: {ticket['dominio']}")
    print(f"PROBLEMA: {ticket['problema']}")


###meramente didatico    
avaliacoes_fuzzy = {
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

fuzzy_colunas_entrada = [
    "impacto",
    "abrangencia",
    "criticidade",
    "alternativa_disponivel"
]

for fuzzy_ticket_id, fuzzy_valores in avaliacoes_fuzzy.items():

    fuzzy_mascara = df_rotulado["ticket_id"] == fuzzy_ticket_id

    for fuzzy_coluna, fuzzy_valor in zip(
        fuzzy_colunas_entrada,
        fuzzy_valores
    ):
        df_rotulado.loc[fuzzy_mascara, fuzzy_coluna] = fuzzy_valor
        
        
## Variaveis Fuzzy

# Universo das variáveis de entrada
fuzzy_universo_entrada = fuzzy_np.arange(0, 10.1, 0.1)

# Entradas
fuzzy_impacto = fuzzy_ctrl.Antecedent(
    fuzzy_universo_entrada, "impacto"
)

fuzzy_abrangencia = fuzzy_ctrl.Antecedent(
    fuzzy_universo_entrada, "abrangencia"
)

fuzzy_criticidade = fuzzy_ctrl.Antecedent(
    fuzzy_universo_entrada, "criticidade"
)

fuzzy_alternativa = fuzzy_ctrl.Antecedent(
    fuzzy_universo_entrada, "alternativa"
)


# Impacto
fuzzy_impacto["baixo"] = fuzzy_fuzz.trapmf(
    fuzzy_impacto.universe, [0, 0, 2, 4]
)
fuzzy_impacto["medio"] = fuzzy_fuzz.trimf(
    fuzzy_impacto.universe, [2, 5, 8]
)
fuzzy_impacto["alto"] = fuzzy_fuzz.trapmf(
    fuzzy_impacto.universe, [6, 8, 10, 10]
)

# Abrangência
fuzzy_abrangencia["baixa"] = fuzzy_fuzz.trapmf(
    fuzzy_abrangencia.universe, [0, 0, 2, 4]
)
fuzzy_abrangencia["media"] = fuzzy_fuzz.trimf(
    fuzzy_abrangencia.universe, [2, 5, 8]
)
fuzzy_abrangencia["alta"] = fuzzy_fuzz.trapmf(
    fuzzy_abrangencia.universe, [6, 8, 10, 10]
)

# Criticidade
fuzzy_criticidade["baixa"] = fuzzy_fuzz.trapmf(
    fuzzy_criticidade.universe, [0, 0, 2, 4]
)
fuzzy_criticidade["media"] = fuzzy_fuzz.trimf(
    fuzzy_criticidade.universe, [2, 5, 8]
)
fuzzy_criticidade["alta"] = fuzzy_fuzz.trapmf(
    fuzzy_criticidade.universe, [6, 8, 10, 10]
)

# Alternativa disponível
fuzzy_alternativa["baixa"] = fuzzy_fuzz.trapmf(
    fuzzy_alternativa.universe, [0, 0, 2, 4]
)
fuzzy_alternativa["media"] = fuzzy_fuzz.trimf(
    fuzzy_alternativa.universe, [2, 5, 8]
)
fuzzy_alternativa["alta"] = fuzzy_fuzz.trapmf(
    fuzzy_alternativa.universe, [6, 8, 10, 10]
)


fuzzy_prioridade = fuzzy_ctrl.Consequent(
    fuzzy_np.arange(0, 100.1, 0.1),
    "prioridade"
)

fuzzy_prioridade["P4"] = fuzzy_fuzz.trapmf(
    fuzzy_prioridade.universe, [0, 0, 15, 30]
)

fuzzy_prioridade["P3"] = fuzzy_fuzz.trimf(
    fuzzy_prioridade.universe, [20, 40, 60]
)

fuzzy_prioridade["P2"] = fuzzy_fuzz.trimf(
    fuzzy_prioridade.universe, [50, 70, 90]
)

fuzzy_prioridade["P1"] = fuzzy_fuzz.trapmf(
    fuzzy_prioridade.universe, [75, 90, 100, 100]
)

fuzzy_prioridade.defuzzify_method = "centroid"



## Regras
fuzzy_regras = [

    # P1 - Prioridade crítica
    fuzzy_ctrl.Rule(
        fuzzy_impacto["alto"] &
        fuzzy_abrangencia["alta"] &
        fuzzy_criticidade["alta"] &
        fuzzy_alternativa["baixa"],
        fuzzy_prioridade["P1"]
    ),

    fuzzy_ctrl.Rule(
        fuzzy_impacto["alto"] &
        fuzzy_abrangencia["alta"] &
        fuzzy_criticidade["alta"],
        fuzzy_prioridade["P1"]
    ),

    # P2 - Prioridade alta
    fuzzy_ctrl.Rule(
        fuzzy_impacto["alto"] &
        fuzzy_abrangencia["media"] &
        fuzzy_criticidade["alta"] &
        fuzzy_alternativa["baixa"],
        fuzzy_prioridade["P2"]
    ),

    fuzzy_ctrl.Rule(
        fuzzy_impacto["alto"] &
        fuzzy_abrangencia["baixa"] &
        fuzzy_criticidade["alta"] &
        fuzzy_alternativa["baixa"],
        fuzzy_prioridade["P2"]
    ),

    fuzzy_ctrl.Rule(
        fuzzy_impacto["medio"] &
        fuzzy_abrangencia["alta"] &
        fuzzy_criticidade["alta"] &
        fuzzy_alternativa["baixa"],
        fuzzy_prioridade["P2"]
    ),

    fuzzy_ctrl.Rule(
        fuzzy_impacto["medio"] &
        fuzzy_abrangencia["media"] &
        fuzzy_criticidade["alta"] &
        fuzzy_alternativa["baixa"],
        fuzzy_prioridade["P2"]
    ),

    # P3 - Prioridade moderada
    fuzzy_ctrl.Rule(
        fuzzy_impacto["medio"] &
        fuzzy_abrangencia["baixa"] &
        fuzzy_criticidade["media"] &
        fuzzy_alternativa["baixa"],
        fuzzy_prioridade["P3"]
    ),

    fuzzy_ctrl.Rule(
        fuzzy_impacto["medio"] &
        fuzzy_abrangencia["media"] &
        fuzzy_criticidade["media"] &
        fuzzy_alternativa["media"],
        fuzzy_prioridade["P3"]
    ),

    # P4 - Prioridade baixa
    fuzzy_ctrl.Rule(
        fuzzy_impacto["baixo"] &
        fuzzy_abrangencia["baixa"] &
        fuzzy_criticidade["baixa"],
        fuzzy_prioridade["P4"]
    ),

    fuzzy_ctrl.Rule(
        fuzzy_impacto["baixo"] &
        fuzzy_abrangencia["media"] &
        fuzzy_criticidade["media"] &
        fuzzy_alternativa["alta"],
        fuzzy_prioridade["P4"]
    ),

    fuzzy_ctrl.Rule(
        fuzzy_impacto["baixo"] &
        fuzzy_abrangencia["baixa"] &
        fuzzy_criticidade["media"] &
        fuzzy_alternativa["alta"],
        fuzzy_prioridade["P4"]
    )
]

fuzzy_sistema = fuzzy_ctrl.ControlSystem(fuzzy_regras)

fuzzy_tickets_teste = list(avaliacoes_fuzzy.keys())

for fuzzy_ticket_id in fuzzy_tickets_teste:

    fuzzy_linha = df_rotulado.loc[
        df_rotulado["ticket_id"] == fuzzy_ticket_id
    ].iloc[0]

    fuzzy_simulador = fuzzy_ctrl.ControlSystemSimulation(
        fuzzy_sistema
    )

    fuzzy_simulador.input["impacto"] = float(fuzzy_linha["impacto"])
    fuzzy_simulador.input["abrangencia"] = float(fuzzy_linha["abrangencia"])
    fuzzy_simulador.input["criticidade"] = float(fuzzy_linha["criticidade"])
    fuzzy_simulador.input["alternativa"] = float(
        fuzzy_linha["alternativa_disponivel"]
    )

    fuzzy_simulador.compute()

    fuzzy_indice = fuzzy_simulador.output["prioridade"]

    if fuzzy_indice >= 75:
        fuzzy_classe = "P1"
    elif fuzzy_indice >= 50:
        fuzzy_classe = "P2"
    elif fuzzy_indice >= 25:
        fuzzy_classe = "P3"
    else:
        fuzzy_classe = "P4"

    fuzzy_mascara = df_rotulado["ticket_id"] == fuzzy_ticket_id

    df_rotulado.loc[fuzzy_mascara, "indice_prioridade"] = fuzzy_indice
    df_rotulado.loc[fuzzy_mascara, "prioridade"] = fuzzy_classe

    print(
        f"Ticket {fuzzy_ticket_id}: "
        f"Índice = {fuzzy_indice:.2f} | "
        f"Prioridade = {fuzzy_classe}"
    )
    
    
fuzzy_resultados = df_rotulado.loc[
    df_rotulado["ticket_id"].isin(fuzzy_tickets_teste),
    [
        "ticket_id",
        "impacto",
        "abrangencia",
        "criticidade",
        "alternativa_disponivel",
        "indice_prioridade",
        "prioridade"
    ]
].sort_values("ticket_id")

print(fuzzy_resultados.to_string(index=False))

fuzzy_entradas = [
    fuzzy_impacto,
    fuzzy_abrangencia,
    fuzzy_criticidade,
    fuzzy_alternativa
]

fuzzy_fig, fuzzy_eixos = plt.subplots(2, 2, figsize=(12, 8))

for fuzzy_eixo, fuzzy_variavel in zip(
    fuzzy_eixos.flatten(), fuzzy_entradas
):
    for fuzzy_nome, fuzzy_termo in fuzzy_variavel.terms.items():
        fuzzy_eixo.plot(
            fuzzy_variavel.universe,
            fuzzy_termo.mf,
            label=fuzzy_nome
        )

    fuzzy_eixo.set_title(fuzzy_variavel.label)
    fuzzy_eixo.set_xlabel("Valor")
    fuzzy_eixo.set_ylabel("Grau de pertinência")
    fuzzy_eixo.set_ylim(0, 1.05)
    fuzzy_eixo.grid(True, alpha=0.3)
    fuzzy_eixo.legend()

fuzzy_fig.suptitle("Funções de pertinência das variáveis de entrada")
fuzzy_fig.tight_layout()

fuzzy_fig.savefig(
    os.path.join(os.path.dirname(caminho_csv), "funcoes_pertinencia_entradas.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


fuzzy_fig, fuzzy_eixo = plt.subplots(figsize=(10, 5))

for fuzzy_nome, fuzzy_termo in fuzzy_prioridade.terms.items():
    fuzzy_eixo.plot(
        fuzzy_prioridade.universe,
        fuzzy_termo.mf,
        label=fuzzy_nome
    )

fuzzy_eixo.set_title("Funções de pertinência da prioridade")
fuzzy_eixo.set_xlabel("Índice de prioridade")
fuzzy_eixo.set_ylabel("Grau de pertinência")
fuzzy_eixo.set_ylim(0, 1.05)
fuzzy_eixo.grid(True, alpha=0.3)
fuzzy_eixo.legend(title="Prioridade")

fuzzy_fig.tight_layout()

fuzzy_fig.savefig(
    os.path.join(os.path.dirname(caminho_csv), "funcoes_pertinencia_saida.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


fuzzy_tickets_grafico = df_rotulado[
    df_rotulado["ticket_id"].isin(fuzzy_tickets_teste)
].copy()

fuzzy_tickets_grafico = fuzzy_tickets_grafico.sort_values(
    "indice_prioridade"
)

fuzzy_fig, fuzzy_eixo = plt.subplots(figsize=(10, 6))

fuzzy_cores = {
    "P1": "red",
    "P2": "orange",
    "P3": "gold",
    "P4": "green"
}

for fuzzy_indice_linha, fuzzy_linha in enumerate(
    fuzzy_tickets_grafico.itertuples()
):
    fuzzy_eixo.barh(
        fuzzy_indice_linha,
        fuzzy_linha.indice_prioridade,
        color=fuzzy_cores[fuzzy_linha.prioridade]
    )

    fuzzy_eixo.text(
        fuzzy_linha.indice_prioridade + 1,
        fuzzy_indice_linha,
        f"{fuzzy_linha.prioridade} ({fuzzy_linha.indice_prioridade:.1f})",
        va="center"
    )

fuzzy_eixo.set_yticks(range(len(fuzzy_tickets_grafico)))
fuzzy_eixo.set_yticklabels(
    fuzzy_tickets_grafico["ticket_id"].astype(str)
)
fuzzy_eixo.set_xlabel("Índice de prioridade")
fuzzy_eixo.set_ylabel("ID do ticket")
fuzzy_eixo.set_title("Classificação dos tickets pelo sistema fuzzy")
fuzzy_eixo.set_xlim(0, 110)
fuzzy_eixo.grid(axis="x", alpha=0.3)

fuzzy_fig.tight_layout()

fuzzy_fig.savefig(
    os.path.join(os.path.dirname(caminho_csv), "tickets_classificados.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

fuzzy_textos_regras = [
    str(fuzzy_regra) for fuzzy_regra in fuzzy_regras
]

fuzzy_fig, fuzzy_eixo = plt.subplots(
    figsize=(15, max(5, len(fuzzy_textos_regras) * 0.8))
)

fuzzy_eixo.axis("off")
fuzzy_eixo.set_title(
    "Base de regras do sistema fuzzy — Mamdani",
    fontsize=14,
    pad=20
)

for fuzzy_i, fuzzy_texto in enumerate(fuzzy_textos_regras):
    fuzzy_eixo.text(
        0.02,
        1 - (fuzzy_i + 1) / (len(fuzzy_textos_regras) + 1),
        f"Regra {fuzzy_i + 1}: {fuzzy_texto}",
        fontsize=9,
        va="center",
        wrap=True
    )

fuzzy_fig.tight_layout()

fuzzy_fig.savefig(
    os.path.join(os.path.dirname(caminho_csv), "base_regras_fuzzy.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()


fuzzy_valores_eixo = fuzzy_np.arange(0, 10.1, 0.5)

fuzzy_X, fuzzy_Y = fuzzy_np.meshgrid(
    fuzzy_valores_eixo,
    fuzzy_valores_eixo
)

fuzzy_Z = fuzzy_np.full(fuzzy_X.shape, fuzzy_np.nan)

for fuzzy_i in range(fuzzy_X.shape[0]):
    for fuzzy_j in range(fuzzy_X.shape[1]):

        fuzzy_simulador = fuzzy_ctrl.ControlSystemSimulation(
            fuzzy_sistema
        )

        fuzzy_simulador.input["impacto"] = float(fuzzy_X[fuzzy_i, fuzzy_j])
        fuzzy_simulador.input["abrangencia"] = float(fuzzy_Y[fuzzy_i, fuzzy_j])
        fuzzy_simulador.input["criticidade"] = 5
        fuzzy_simulador.input["alternativa"] = 5

        try:
            fuzzy_simulador.compute()
            fuzzy_Z[fuzzy_i, fuzzy_j] = (
                fuzzy_simulador.output["prioridade"]
            )
        except (ValueError, KeyError):
            pass

fuzzy_fig = plt.figure(figsize=(11, 8))
fuzzy_eixo = fuzzy_fig.add_subplot(111, projection="3d")

fuzzy_superficie = fuzzy_eixo.plot_surface(
    fuzzy_X,
    fuzzy_Y,
    fuzzy_Z,
    cmap="viridis",
    edgecolor="none",
    alpha=0.9
)

fuzzy_eixo.set_title(
    "Superfície de decisão do sistema fuzzy"
)
fuzzy_eixo.set_xlabel("Impacto")
fuzzy_eixo.set_ylabel("Abrangência")
fuzzy_eixo.set_zlabel("Índice de prioridade")

fuzzy_fig.colorbar(
    fuzzy_superficie,
    ax=fuzzy_eixo,
    shrink=0.6,
    label="Índice de prioridade"
)

fuzzy_fig.tight_layout()

fuzzy_fig.savefig(
    os.path.join(os.path.dirname(caminho_csv), "superficie_decisao_3d.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

fuzzy_ticket_visualizado = 98

fuzzy_linha = df_rotulado.loc[
    df_rotulado["ticket_id"] == fuzzy_ticket_visualizado
].iloc[0]

fuzzy_simulador = fuzzy_ctrl.ControlSystemSimulation(
    fuzzy_sistema
)

fuzzy_simulador.input["impacto"] = float(fuzzy_linha["impacto"])
fuzzy_simulador.input["abrangencia"] = float(fuzzy_linha["abrangencia"])
fuzzy_simulador.input["criticidade"] = float(fuzzy_linha["criticidade"])
fuzzy_simulador.input["alternativa"] = float(
    fuzzy_linha["alternativa_disponivel"]
)

fuzzy_simulador.compute()

fuzzy_ativacoes = []

for fuzzy_i, fuzzy_regra in enumerate(fuzzy_regras):
    fuzzy_ativacao = fuzzy_regra.aggregate_firing[
        fuzzy_simulador
    ]

    fuzzy_ativacoes.append(
        (f"Regra {fuzzy_i + 1}", float(fuzzy_ativacao or 0))
    )

fuzzy_ativacoes.sort(key=lambda x: x[1], reverse=True)

fuzzy_nomes_regras = [x[0] for x in fuzzy_ativacoes]
fuzzy_valores_regras = [x[1] for x in fuzzy_ativacoes]

fuzzy_fig, fuzzy_eixo = plt.subplots(figsize=(10, 6))

fuzzy_eixo.barh(
    fuzzy_nomes_regras[::-1],
    fuzzy_valores_regras[::-1]
)

fuzzy_eixo.set_title(
    f"Ativação das regras fuzzy — Ticket {fuzzy_ticket_visualizado}"
)
fuzzy_eixo.set_xlabel("Grau de ativação")
fuzzy_eixo.set_ylabel("Regras")
fuzzy_eixo.set_xlim(0, 1)
fuzzy_eixo.grid(axis="x", alpha=0.3)

fuzzy_fig.tight_layout()

fuzzy_fig.savefig(
    os.path.join(
        os.path.dirname(caminho_csv),
        f"inferencia_ticket_{fuzzy_ticket_visualizado}.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Ticket:", fuzzy_ticket_visualizado)
print("Índice de prioridade:", fuzzy_simulador.output["prioridade"])
print("Prioridade:", fuzzy_linha["prioridade"])