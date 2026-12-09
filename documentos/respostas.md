# Respostas às perguntas do desafio

## Pergunta 1: Já que as classes foram definidas por você, como você avaliaria a classificação feita em novos tickets?

### Resposta:

A avaliação seria realizada em duas frentes complementares:

#### **1. Avaliação periódica da qualidade da classificação**

Selecionar amostras de novos tickets e solicitar sua classificação por especialistas humanos, independentemente do modelo.

Comparar os rótulos atribuídos pelos especialistas com as previsões do classificador.

Calcular métricas como precisão, recall e F1-score para cada dimensão: domínio, produto e problema.

Utilizar os resultados para identificar categorias com maior incidência de erros e oportunidades de melhoria.

#### **2. Tratamento de casos incertos ou desconhecidos**

Encaminhar tickets com baixa confiança de classificação ou sem correspondência adequada nas categorias existentes para análise.

Utilizar uma LLM como ferramenta auxiliar para analisar esses casos e sugerir produtos, problemas ou categorias ainda não contemplados pela taxonomia.

Submeter as sugestões à revisão humana antes de qualquer alteração na taxonomia.

Incorporar os casos revisados à base de dados, permitindo aprimorar futuros treinamentos do modelo.

Dessa forma, a solução não apenas avalia a qualidade das classificações existentes, mas também consegue identificar possíveis lacunas na taxonomia e evoluir conforme surgem novos produtos e tipos de solicitação.

## Pergunta 2: Como monitorar a solução? Quais métricas acompanhar?

### Resposta

O monitoramento seria contínuo, dividido em quatro dimensões:

#### **1. Qualidade da classificação**

- **Precisão, recall e F1-score:** avaliar se os rótulos atribuídos estão corretos e se o modelo está identificando os casos relevantes.
- **Hamming Loss:** medir a proporção de decisões incorretas na classificação multilabel.

As métricas seriam calculadas por dimensão (domínio, produto e problema), utilizando amostras revisadas por especialistas como referência.

#### **2. Distribuição estatística dos dados**

Monitorar mudanças no perfil dos tickets ao longo do tempo:

- Frequência absoluta e relativa (%) de domínios, produtos e problemas.
- Média e desvio padrão do comprimento dos textos.
- Distribuição dos comprimentos e frequência de termos.
- Surgimento de novos produtos e termos não reconhecidos.
- Distribuição semântica dos tickets, utilizando embeddings.

Por exemplo, um aumento da participação de tickets relacionados ao serviço AWS de 15% para 40% pode indicar uma mudança no perfil das solicitações.

Para detectar essas mudanças, utilizaria:

- **PSI:** quantificar alterações nas proporções das categorias entre períodos.
- **Jensen-Shannon (JSD):** medir diferenças entre distribuições de probabilidade.
- **Kolmogorov-Smirnov (KS):** comparar distribuições de variáveis numéricas, como comprimento dos textos.
- **Qui-quadrado:** testar se as frequências de categorias mudaram significativamente entre períodos.

A escolha depende do tipo de dado analisado. Essas técnicas identificam mudanças na distribuição, mas não significam necessariamente que o classificador esteja errando.

#### **3. Incerteza e necessidade de intervenção**

- Percentual de classificações com baixa confiança.
- Percentual de tickets encaminhados para análise complementar por LLM.
- Taxa de aprovação das sugestões da LLM após revisão humana.
- Frequência de produtos e categorias desconhecidos.
- Taxa de classificações corrigidas após revisão.

#### **4. Desempenho operacional**

- Latência média, P95 e P99 de classificação.
- Taxa de falhas no processamento.
- Custo computacional por ticket.
- Volume de tickets processados.
- Taxa de reatribuição de tickets entre equipes.

#### **Ações a partir do monitoramento**

O classificador deve operar continuamente, sem depender de revisão humana de todos os tickets.

Mudanças relevantes na distribuição, aumento de classificações incertas, erros de encaminhamento ou degradação das métricas de qualidade podem disparar uma investigação.

Nesses casos, a LLM pode auxiliar na análise de tickets não reconhecidos e na identificação de possíveis novas categorias. As sugestões passam por revisão humana, podendo levar à atualização da taxonomia e à incorporação de novos exemplos à base de treinamento.

Também manteria auditorias humanas periódicas por amostragem para avaliar a qualidade real das classificações.

**Distinção importante:**  enquanto data drift representa mudanças na distribuição dos dados de entrada, o concept drift representa mudanças na relação entre os tickets e suas classificações corretas. Ambos devem ser monitorados, mas não implicam necessariamente na necessidade de retreinamento, o que torna a análise humana fundamental.

## Pergunta 3: Haveria retreinamento? Qual seria a estratégia e a periodicidade?

### Resposta

Sim. Adotaria uma estratégia de retreinamento orientada por evidências estatísticas, em vez de estabelecer uma periodicidade rígida, o que pode ser contraproducente. 

#### **Quando retreinar?**

O retreinamento seria considerado diante de:
- Queda nas métricas de qualidade, como precisão, recall e F1-score.
- Mudanças relevantes na distribuição dos tickets (*data drift*).
- Mudanças na relação entre o conteúdo dos tickets e suas categorias (*concept drift*).
- Atualizações na taxonomia para qualquer um das classes envolvidas.

A detecção de drift não implica necessariamente retreinamento, e deve ser complementada com uma análise sobre a qualidade da classificação

#### **Estratégia de retreinamento**

1. **Coleta de dados:** incorporar novos tickets e suas correções ou validações humanas.
2. **Preparação da base:** atualizar os dados de treinamento, mantendo conjuntos de validação e teste.
3. **Reavaliação do balanceamento:** verificar a distribuição dos rótulos e, conforme as prioridades do negócio, avaliar técnicas como SMOTE, oversampling, undersampling ou ponderação de classes.
4. **Treinamento e avaliação:** treinar uma nova versão e comparar seu desempenho com o modelo em produção.
5. **Implantação:** disponibilizar a nova versão gradualmente, mantendo a possibilidade de rollback.

Técnicas de balanceamento não devem ser aplicadas automaticamente. Sua escolha depende das regras de negócio e do impacto dos erros. No cenário multilabel, o desbalanceamento também deve ser analisado separadamente para domínios, produtos e problemas. Um eventual uso de uma técnica compensatória de proporção deve ter extrema cautela, já que pode alterar a classificação de outras classes. 

#### **Periodicidade proposta**

- Monitoramento contínuo.
- Avaliação de qualidade mensal, por amostragem e validação humana.
- Revisão da necessidade de retreinamento: mensal ou diante de alertas relevantes.
- Retreinamento: sob demanda, quando houver evidências que justifiquem a atualização.

Assim, evita-se retreinar sem necessidade, gerando custos adicionais ou até prejudicando o desempenho do modelo com dados insuficientes ou pouco representativos.


## Pergunta 4 (bônus): Se decidíssemos rotular 1% dos dados agora, como mudaríamos a abordagem para aprendizado semissupervisionado ou Active Learning?

### Resposta

Considerando os 473 tickets, 1% corresponderia a aproximadamente cinco exemplos rotulados. Analisemos as propostas da pergunta

#### **1. Active Learning (aprendizado ativo)**

O objetivo seria selecionar os cinco tickets mais informativos para a anotação humana, em vez de escolhê-los aleatoriamente.

Aproveitaria os embeddings e as análises de similaridade semântica já realizadas:

- **Diversidade semântica:** aplicar K-Means (ou outro agrupamento, como também já realizado) aos embeddings, com cinco agrupamentos, e selecionar um representante de cada grupo.
- **Representatividade:** priorizar tickets próximos aos centroides, evitando exemplos muito atípicos.
- **Novas rodadas:** após o treinamento inicial, selecionar tickets nos quais o classificador apresente maior incerteza, encaminhando-os para anotação humana.


#### **2. Semi-Supervised Learning (aprendizado semissupervisionado)**

A proposta seria aproveitar os cinco exemplos rotulados em conjunto com os demais tickets não rotulados, explorando diferentes fontes de informação:

- **Agrupamentos semânticos:** utilizar os embeddings e os agrupamentos já construídos para identificar padrões e relações entre os tickets.
- **Classificador supervisionado:** treinar um modelo inicialmente com os cinco exemplos rotulados, reconhecendo as limitações dessa amostra.
- **LLM:** classificar os tickets de acordo com a taxonomia definida, de forma independente.

Os resultados seriam comparados para identificar concordâncias e divergências entre as três abordagens. As classificações com maior consistência seriam candidatas à geração de pseudo-rótulos, enquanto divergências seriam investigadas e encaminhadas para validação.

Os pseudo-rótulos considerados confiáveis poderiam ser incorporados gradualmente ao conjunto de treinamento, permitindo atualizar o classificador.

#### **Limitações**

Cinco exemplos são insuficientes para representar adequadamente nossa taxonomia multilabel e treinar um classificador robusto. Além disso, previsões incorretas podem se propagar durante a geração de pseudo-rótulos. Por isso, seria necessário estabelecer critérios de confiança, realizar validações e ampliar progressivamente a base rotulada.

As duas abordagens tentam contornar essa limitação: o Active Learning busca selecionar os exemplos mais informativos, enquanto o Semi-Supervised Learning busca extrair informação dos dados que permanecem sem rótulos.