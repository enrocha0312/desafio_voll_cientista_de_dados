# Desafio VOLL — Classificação de Tickets

## Arquivos principais

- `01_analise_exploratoria_lexical.py` — Exploração de similaridades lexicais por palavras, sem utilização de embeddings.
- `02_exploracao_embeddings.py` — Exploração do conjunto de dados por embeddings.
- `03_rotulacao_agrupamentos_llm.py` — Agrupamento por embeddings e rotulação com LLMs.
- `04_analise_sistema_fuzzy.py` — Sistema fuzzy para classificação de urgência dos tickets.
- `05_teste_classificacao_supervisionada.py` — Classificação supervisionada utilizando KNN, SVC e Random Forest.

## Dados

- `classificacao_atendimento.csv` — Base de dados fornecida pela empresa para o desafio.
- `tickets_rotulados.csv` — Base com 326 instâncias rotuladas, limitada pela quantidade de tokens disponível no modelo gratuito de LLM utilizado.

## Outros arquivos

- `requirements.txt` — Bibliotecas e dependências utilizadas no projeto.
- `pipeline_solucao.jpg` — Fluxograma do pipeline da solução.

## Diretórios

- `rascunho_codigos/` — Códigos de testes e explorações iniciais, sem aplicação rigorosa de boas práticas de Clean Code e SOLID.
- `documentos/` — Documentação complementar do projeto:
  - `etapas_pipeline.md` — Raciocínio e anotações sobre o pipeline executado.
  - `respostas.md` — Respostas às quatro perguntas do desafio.
  - `apresentacao.pdf` — Apresentação da solução.

## Observações

- Mantive o diretório original do meu computador no import, pois ocasionalmente o framework spyder no Anaconda costuma não ler corretamente o diretório, mas está configurado na mesma hierarquia do que foi para commit.
- A variável de ambiente token do LLM deve ser configurado na máquina de quem executa a aplicação