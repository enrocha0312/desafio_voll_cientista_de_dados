# Etapas e construção da solução


## Análise Exploratória

* O dataframe consiste de 473 dados. Há 419 registros de assuntos e 54 nans, enquanto todos os bodies estão preenchidos.
* Problema de aprendizado não supervisionado: Não há rótulos
* Primeiro instinto matemático natural: Procurar por uma métrica de similaridade entre os registros do conjunto. Métricas como a similaridade cosseno podem gerar indicativos importantes. São os paralelos à correlação e à distância de Bhathacharyya na parte numérica de aprendizado de máquina e processamento digital de sinais.
* A similaridade cosseno é apenas uma métrica inicial. Ela diferencia "pagamento" de "pagamentos" por exemplo, portanto é um ponto de partida.
* Textos originais dos tickets -> Matriz TF - IDF: Tickets x palavras -> Similaridade tickets x tickets -> Grupo de tickets -> Identificação dos termos relevantes



### Análise exploratória lexical do Body

A primeira análise realizada foi por similaridade cosseno, a fim de obter grupos de tickets com algum grau de correlação. Utilizou-se 0.7 para similaridade considerável.

![alt text](image.png)

* Média, mediana e moda próximos, em valores perto de 0.12, o que não indica alta similaridade.
* O conjunto tem uma assimetria pequena à direita, de 1.17, com curtose de 6.38, o que é considerável e indica que informações podem ser extraídas da cauda.
* Foram gerados, então, conjuntos de dados similares, sendo pares e conjuntos maiores, desde que houvesse similaridade entre todos os componentes.

![alt text](image-1.png)

* Grupos 2, 20 e 27: parecem envolver impressoras Canon Pixma, inclusive o modelo MG36 tenham sido separados pelo limiar de similaridade.
* Grupos 14, 24, 26 e 32: todos mencionam Dell XPS, mas representam problemas diferentes. Isso mostra que compartilhar o produto não significa necessariamente compartilhar a categoria de atendimento.
* Grupos 9, 17 e 18: apresentam indícios de incidentes e indisponibilidade de serviços AWS.
* Grupos 10, 11, 21, 22 e 30: apontam para questões financeiras e operacionais relacionadas à infraestrutura AWS.20. Há potencialmente um conjunto maior de tickets relacionados a esse produto.


Vejamos a figura abaixo, que apresenta os termos mais recorrentes por grupos. 
![alt text](image-2.png)
A figura abaixo apresenta os termos mais importantes.
![alt text](image-7.png)

### Análise exploratória lexical do Subject

* Média e Mediana baixas, em 0.063 e 0.035 respectivamente, com moda zero.
* O conjunto tem uma assimetria grande à direita, de 3.24, com curtose de 15.18, lembrando distribuições típicas de textos, como Zipf. 

![alt text](image-3.png)

Para subject há mais grupos similares

![alt text](image-4.png)

![alt text](image-5.png)

![alt text](image-6.png)

* Dell XPS: grupos 4, 27, 28, 29, 30, 43, 44, 63 e 65.
* Cisco ISR4331: grupos 12, 13, 14, 25, 26, 32, 37, 39 e 56.
* Canon PIXMA MG3620: grupos 36, 41, 42 e 50.
* HP DeskJet 3755: grupos 16, 23 e 24.
* MacBook Air M1: grupos 45 e 66.


### Breve análise conjunta 

#### Definição Inicial de Classes de Atendimento — Baseline Lexical

##### 1. Contextualização

A partir da análise lexical preliminar dos campos `subject` e `body` dos tickets, foram identificados padrões de similaridade e recorrência de termos associados a diferentes tipos de solicitações de atendimento.

Embora essa análise não represente a abordagem principal do estudo, ela permite explorar inicialmente a estrutura textual dos dados e levantar hipóteses sobre possíveis categorias de atendimento.

Com base nos termos recorrentes, nos termos com maior peso TF-IDF e na inspeção dos agrupamentos de tickets, foram propostas dez classes iniciais.

##### 2. Classes candidatas

| ID | Classe | Descrição |
|---|---|---|
| 1 | Hardware e equipamentos | Solicitações relacionadas a defeitos, falhas físicas e problemas de funcionamento de equipamentos, como computadores, notebooks e impressoras. |
| 2 | Rede e conectividade | Problemas de conexão, Wi-Fi, roteadores, instabilidade de rede e interrupções de comunicação. |
| 3 | Indisponibilidade de serviços | Incidentes envolvendo quedas, interrupções e indisponibilidade de sistemas, servidores ou serviços digitais. |
| 4 | Instalação e configuração | Solicitações de instalação, configuração, parametrização ou ajuste de dispositivos e softwares. |
| 5 | Acesso e autenticação | Problemas de login, autenticação, permissões e controle de acesso a sistemas e serviços. |
| 6 | Desempenho e otimização | Problemas de lentidão, degradação de desempenho e solicitações de otimização de sistemas, consultas ou infraestrutura. |
| 7 | Cobrança e faturamento | Solicitações relacionadas a cobranças, taxas, assinaturas, custos e divergências financeiras. |
| 8 | Devolução e substituição | Solicitações de devolução, troca, substituição ou reembolso de produtos e equipamentos. |
| 9 | Gestão de infraestrutura e cloud | Solicitações relacionadas ao gerenciamento, à configuração e à manutenção de ambientes de infraestrutura e serviços em nuvem. |
| 10 | Consultoria e suporte especializado | Solicitações de consultoria técnica, orientação especializada e suporte que não se enquadrem claramente nas demais categorias. |

##### 3. Considerações sobre a definição das classes

As classes propostas representam hipóteses iniciais sobre a natureza das solicitações, e não categorias definitivas.

Um aspecto importante identificado na análise é que a menção a um mesmo produto ou fornecedor não implica necessariamente que os tickets pertençam à mesma categoria. Por exemplo, solicitações relacionadas a um notebook podem envolver defeitos de hardware, problemas de configuração ou questões de desempenho. Da mesma forma, tickets relacionados à AWS podem tratar tanto de indisponibilidade de serviços quanto de custos ou gerenciamento de infraestrutura.

Assim, a classificação proposta prioriza a natureza da solicitação, e não simplesmente o produto, equipamento ou fornecedor mencionado.

##### 4. Limitações e próximos passos

Por se tratar de um baseline lexical, a definição das classes está sujeita às limitações da análise textual baseada em TF-IDF e similaridade cosseno. Termos recorrentes podem refletir expressões padronizadas, enquanto termos específicos podem identificar produtos ou fornecedores sem necessariamente representar categorias de atendimento.

As classes deverão ser confrontadas com os próprios tickets e, posteriormente, comparadas com os resultados das demais abordagens analíticas do estudo.

O objetivo é verificar quais hipóteses encontram suporte em diferentes análises, identificar possíveis sobreposições entre categorias e ajustar a taxonomia antes de estabelecer uma classificação definitiva.


### Análise Lexical — Conclusões e Hipóteses de Classificação

#### 1. Objetivo da análise

A análise lexical teve como objetivo identificar padrões de vocabulário, recorrências e relações de similaridade entre os tickets, buscando levantar possíveis categorias para a classificação dos atendimentos.

Foram analisados os campos `subject` e `body` separadamente, utilizando TF-IDF, similaridade cosseno e agrupamentos de tickets com alta similaridade textual.

Esta etapa representa uma **análise exploratória preliminar**. Seus resultados servem como referência para formular hipóteses de classificação, mas não devem ser considerados uma definição definitiva das classes.

#### 2. Principais observações

* O campo `body` apresenta maior diversidade textual e tende a fornecer mais contexto sobre o problema relatado.
* O campo `subject` apresenta maior concentração de assuntos e termos recorrentes, frequentemente identificando produtos, serviços ou tecnologias específicas.
* Foram identificados grupos de tickets com alta similaridade lexical, especialmente relacionados a equipamentos, produtos, conectividade, infraestrutura e serviços AWS.
* Um mesmo produto ou domínio tecnológico pode estar associado a diferentes tipos de solicitação. Por exemplo, tickets relacionados a impressoras podem envolver problemas de conectividade, instalação, configuração ou substituição.
* Da mesma forma, uma mesma natureza de problema pode envolver diferentes domínios. Problemas de conectividade, por exemplo, podem estar relacionados a redes, hardware ou aplicações.

Essas observações sugerem que uma classificação baseada em uma única dimensão pode não representar adequadamente a diversidade dos atendimentos.

#### 3. Hipótese: classificação multidimensional

Os resultados sugerem a possibilidade de organizar os tickets em duas dimensões complementares.

##### Dimensão 1 — Natureza da solicitação

**Do que o cliente precisa?**

- Incidente ou falha técnica
- Indisponibilidade
- Problema de desempenho
- Instalação ou configuração
- Acesso e autenticação
- Cobrança e faturamento
- Devolução, troca ou reembolso
- Consultoria ou orientação

##### Dimensão 2 — Domínio ou objeto envolvido

**Sobre o que é a solicitação?**

- Hardware e equipamentos
- Rede e conectividade
- Software e aplicações
- Servidores e infraestrutura
- Cloud e serviços AWS
- Serviços e assinaturas

As dimensões representam aspectos diferentes de um mesmo atendimento. Um ticket pode, por exemplo, ser classificado como:

| Natureza da solicitação | Domínio envolvido |
|---|---|
| Problema de conectividade | Rede / Cisco |
| Problema de conectividade | Hardware / HP DeskJet |
| Indisponibilidade | Cloud / AWS |
| Problema de desempenho | Servidores e infraestrutura |
| Cobrança e faturamento | Serviços e assinaturas |

Essa estrutura é uma hipótese inicial de taxonomia multidimensional, ainda sujeita a validação.

##### 4. Implicações para os algoritmos de classificação

Uma classificação com duas dimensões exige que o modelo possa prever mais de uma variável-alvo.

Entre as possibilidades estão:

- **Classificadores independentes:** um modelo para prever a natureza da solicitação e outro para prever o domínio envolvido.
- **Classificação de saída múltipla:** um único modelo que produza previsões para as duas dimensões.

A avaliação também deverá considerar cada dimensão separadamente, utilizando métricas e matrizes de confusão próprias, além de métricas conjuntas para verificar se ambas foram previstas corretamente.

##### 5. Passos complementares

A hipótese multidimensional será confrontada com outras abordagens de análise, sem assumir antecipadamente que essa é necessariamente a melhor estrutura.

Serão investigadas técnicas como:

- Agrupamento hierárquico;
- Agrupamento baseado em representações semânticas;
- Comparação entre os grupos encontrados e as dimensões propostas.

O objetivo será verificar se diferentes métodos convergem para categorias semelhantes, se identificam relações hierárquicas ou se revelam outras estruturas de classificação.

**Conclusão:** a análise lexical forneceu indícios de que os tickets podem ser organizados segundo duas dimensões complementares: a natureza da solicitação e o domínio tecnológico envolvido. Essa hipótese será utilizada como ponto de partida para as próximas análises, não como uma classificação definitiva.



## Utilizando Embeddings


Preparação dos textos (subject + body)-> Geração de embeddings -> Similaridade cosseno	-> Agrupamento hierárquico -> Dendrograma -> K-Means -> DBSCAN -> Comparação dos algoritmos -> Interpretação dos clusters -> Definição das categorias -> Propor uma taxonomia inicial -> Comparação com a análise lexical -> Identificar convergências e divergências entre as abordagens.


### Realizando o Embedding

* paraphrase-multilingual-MiniLM-L12-v2 foi o modelo utilizado
* Como são 473 tickets, temos a combinação C(473,2) pares. O percentil 95% está em aproximadamente 0.7, logo 5% dos pares possuem alta semelhança.

![alt text](image-8.png)


| Métrica | 0,70 | 0,75 | 0,80 | 0,85 |
|---|---:|---:|---:|---:|
| Grupos | 13 | 20 | 31 | 39 |
| Tickets agrupados | 457 | 441 | 407 | 328 |
| Tickets isolados | 16 | 32 | 66 | 145 |
| Maior grupo | 268 | 220 | 119 | 94 |

A tabela chama a atenção pela quantidade de componentes dos maiores grupos. Não se pode simplesmente tentar realizar o agrupamento sem antes verificar a transitividade entre os pares. Esse agrupamento foi realizado em grafos. 

Escolheu-se o maior grupo para alta similaridade, a de 0.85 para análise. Alguns resultados importantes foram observados:

* Densidade de 8,24%: existem apenas 360 conexões entre as 4.371 possíveis (94 × 93 / 2). Portanto, a maioria dos pares não apresenta similaridade acima de 0,85.

* Grau médio de 7,66: cada ticket possui, em média, aproximadamente oito conexões diretas.

* Maior grau de 20: o ticket mais conectado possui 20 vizinhos diretamente semelhantes.

* Distribuição dos graus: há tickets com apenas uma conexão e outros com 15, 18 ou 20. Isso indica uma estrutura heterogênea.

* Não existe uma conexão uniforme: alguns tickets são muito mais conectados que outros.

* Há possíveis núcleos temáticos: tickets com muitas conexões podem estar próximos de conjuntos de solicitações semelhantes.

* Os hubs podem conectar núcleos diferentes: necessário verificar se determinados tickets estão funcionando como ligações entre assuntos distintos.

#### Analisando com o Greedy Modularity

Dentro dos grupos, pode haver comunidades. Para isso, utiliza-se o Greedy Modularity que utiliza o conceito da busca gulosa para interligar comunidades dentro de grafos..


![alt text](image-9.png)


-> Comunidade 1

33 tickets

Infraestrutura, servidores e consultoria de TI

Padrões identificados:

- Administração e configuração de servidores.
- Desempenho e otimização de infraestrutura.
- Manutenção e interrupções.
- Consultoria, orientação e solicitações de informação.

É a comunidade mais heterogênea em natureza. Há solicitações técnicas e também consultas sobre serviços de consultoria.

-> Comunidade 2

30 tickets

Incidentes e indisponibilidade de serviços AWS

Padrões identificados:

- Interrupção de serviços.
- Indisponibilidade de servidores.
- Problemas de conectividade.
- Falhas de implantação.
- Problemas de infraestrutura e acesso.

É a comunidade com maior concentração de incidentes operacionais e solicitações urgentes.

-> Comunidade 3

20 tickets

Configuração, gerenciamento e otimização AWS

Padrões identificados:

- Alterações de configuração.
- Otimização de instâncias e recursos.
- Gerenciamento de infraestrutura.
- Implementação e deployment.
- Otimização de custos.

Há uma concentração de solicitações relacionadas à administração e evolução do ambiente AWS.

-> Comunidade 4

11 tickets

Custos, faturamento e gerenciamento financeiro AWS

Padrões identificados:
- Inconsistências de faturamento.
- Problemas de cobrança.
- Otimização de custos.
- Eficiência financeira da infraestrutura.

É uma comunidade menor, mas com uma identidade temática relativamente clara.



A similaridade interna das comunidades apresenta as seguintes medidas:

* Média: 0.80
* Mediana: 0.81


Há de ter cuidado, pois um subgrupo de 94 tickets não é uma amostra segura de um grupo de 473. 


Parece haver duas dimensões:

* Dimensão 1 — Domínio / produto
Qual sistema, equipamento ou serviço está envolvido?
AWS, Jira, Office 365, Google Workspace, Cisco, impressoras, notebooks, MySQL, Zoom, Consultoria de TI etc.

* Dimensão 2 — Intenção / natureza da solicitação
O que o usuário está tentando resolver ou solicitar?
Incidente, acesso, configuração, mudança, cobrança, otimização, devolução, troca, consulta etc.




#### Embeddings com Limpeza de dados

Foi realizado o mesmo procedimento limpando expressões como "oi", "olá", "Prezado", etc. Essas expressões contribuem pouco para o grau de similaridade


![alt text](image-10.png)

Foi utilizado o agrupamento hierárquico para alguns valores de clusters, utilizando a distância cosseno para similaridade e usando a média das distâncias entre todos os pares dos grupos para calcularmos as distancias entre os clusters. Se utilizou o Silhouete Score para avaliação de qualidade de agrupamento. Os valores obtidos foram baixos, mostrando que o Embedding por si só é pouco representativo. Aplicou-se novamente dentro do cluster com mais elementos a divisão em subgrupos (comunidades).


#### Complementando com LLM

Utilizou-se uma LLM externa para busca de novas características textuais. A LLM reforçou o que os padrões de agrupamento hierárquico já apontavam: A classificação deve ser de múltiplas classes, permitindo a um e-mail ter mais de uma categoria. Foram extraídas diversas categorias dessas classes.

* Domínio: Software, hardware, rede, etc.
* Produto: AWS EC2, Cisco...
* Problema: Qual a necessidade do cliente


## Processo de rotulação dos dados disponíveis

O processo de rotulação foi desenvolvido utilizando uma abordagem híbrida, combinando uma LLM com engenharia de prompt estruturada, validações determinísticas e refinamento semântico por embeddings. O objetivo foi atribuir múltiplos rótulos a cada ticket, organizados em três dimensões: domínio, produto e problema.

### 1. Classificação inicial por LLM

- Utilização de uma LLM para analisar o assunto e o corpo de cada ticket.
- Engenharia de prompt para orientar a identificação de categorias e características relevantes do texto.
- Retorno estruturado em JSON, contendo:
  - **Domínios:** áreas tecnológicas envolvidas.
  - **Produtos:** sistemas, ferramentas, equipamentos ou serviços identificados.
  - **Problemas:** natureza da necessidade ou solicitação do usuário.
  - **Evidências:** informações textuais que justificam os rótulos atribuídos.

### 2. Validação dos produtos

- Comparação dos produtos identificados pela LLM com um catálogo previamente definido.
- Remoção de duplicidades após a validação.
- Eliminação de duplicidades nos produtos identificados.

### 3. Validação de consistência entre produtos e domínios

- Verificação da compatibilidade entre os produtos reconhecidos e os domínios associados.
- Refinamento dos domínios para evitar combinações inconsistentes.
- Quando nenhum produto válido é identificado, os domínios sugeridos pela LLM são preservados para a etapa seguinte.

### 4. Refinamento semântico por embeddings

- Utilização de embeddings para representar semanticamente os textos e as categorias candidatas.
- Cálculo de similaridade cosseno entre o ticket e as categorias propostas.
- Comparação dos candidatos com base nos valores de similaridade.
- Utilização da diferença entre os dois candidatos mais semelhantes como critério de decisão:
  - Diferença igual ou superior a 0,15: seleção do candidato mais semelhante.
  - Diferença inferior a 0,15: preservação dos dois candidatos.

O refinamento é aplicado aos domínios e problemas sugeridos pela LLM, não aos produtos, que passam pela validação do catálogo.

### 5. Armazenamento e auditoria da rotulagem

- Armazenamento dos rótulos finais nas dimensões de produto, domínio e problema.
- Registro das respostas originais da LLM, das evidências textuais e dos resultados do refinamento semântico.
- Controle do status de processamento de cada ticket.
- Salvamento periódico de checkpoints para preservar o progresso e permitir a retomada da execução.

### Resultado do processo

Cada ticket passa a possuir uma classificação estruturada e potencialmente multilabel, com três dimensões complementares:

- **Domínio:** em qual área tecnológica a solicitação está inserida?
- **Produto:** qual sistema, ferramenta, equipamento ou serviço está envolvido?
- **Problema:** o que o usuário precisa resolver ou solicitar?

A combinação dessas dimensões permite representar solicitações que envolvem simultaneamente diferentes produtos, domínios e problemas, preservando também informações que possibilitam auditar as decisões de rotulagem.



## Sistema fuzzy para priorização de tickets

Foi desenvolvido um sistema de inferência fuzzy utilizando o modelo **Mamdani**, com defuzzificação pelo método do centroide, para estimar a prioridade de atendimento dos tickets.

### 1. Variáveis de entrada

Foram definidas quatro variáveis, com valores entre 0 e 10:

- **Impacto:** consequência do problema para o usuário ou operação.
- **Abrangência:** extensão do problema e quantidade de usuários afetados.
- **Criticidade:** gravidade da situação.
- **Alternativa disponível:** possibilidade de contornar o problema. Valores menores representam menor disponibilidade de alternativas.

Cada variável possui três funções de pertinência: baixa, média e alta.

![alt text](image-11.png)

### 2. Inferência fuzzy

- Definição de 11 regras linguísticas para relacionar as entradas à prioridade.
- Classificação da saída em quatro níveis: P1 (crítica), P2 (alta), P3 (moderada) e P4 (baixa).
- Agregação das regras ativadas e defuzzificação pelo centroide, produzindo um índice contínuo entre 0 e 100.

![alt text](image-12.png)

![alt text](image-13.png)

### 3. Demonstração

- Aplicação do sistema a dez tickets selecionados.
- Atribuição ilustrativa de valores às quatro variáveis de entrada.
- Cálculo do índice de prioridade e enquadramento nas classes P1 a P4.
- Visualização das funções de pertinência, regras, superfície de decisão e ativações para um ticket de exemplo.

**Observação:** os valores de entrada foram definidos manualmente para fins demonstrativos. A aplicação operacional dependeria de critérios consistentes para avaliar impacto, abrangência, criticidade e disponibilidade de alternativas.

![alt text](image-14.png)

### Verificação

#### Texto do Ticket 117 (mais urgente)

"Caro Suporte ao Cliente,

Estou escrevendo para informá-los sobre um problema técnico de alta prioridade que estamos enfrentando com o Roteador Cisco ISR4331. O erro associado a este equipamento levou a uma interrupção total do serviço que afeta vários clientes, necessitando de atenção e resolução imediatas.

Este problema foi detectado pela primeira vez em <date>, e impactou severamente nossa entrega de serviços. Recebemos inúmeros relatórios de clientes que não conseguem acessar seus serviços, e isso está causando grandes interrupções operacionais para eles. Parece que o roteador é incapaz de manter a conectividade e essa interrupção é consistente em várias redes conectadas. Verificamos todas as conexões e configurações para garantir que o problema não está em nossos sistemas internos. Consequentemente, suspeitamos fortemente de uma falha originada no hardware ou firmware do roteador que precisa de uma investigação urgente.

Dada a natureza crítica deste problema, estamos escalando isso para a mais alta prioridade. Nossos clientes dependem de nós para um serviço confiável, e é imperativo que essa interrupção seja resolvida rapidamente para minimizar perdas adicionais e restaurar a confiança dos afetados. Agradeceríamos se vocês pudessem despachar uma equipe técnica sênior para avaliar e tratar a causa raiz o mais cedo possível.

Vocês poderiam, por favor, confirmar o recebimento desta comunicação e fornecer orientações sobre os próximos passos? Confiamos em sua proficiência e contamos com sua experiência para nos ajudar a restaurar a funcionalidade total o mais rápido possível.

Para fins de documentação, nosso número da conta é <acc_num>. Por favor, entre em contato conosco por este e-mail ou pelo <tel_num> caso necessitem de mais informações ou esclarecimentos.

Obrigado pela sua atenção rápida a este problema crítico.

Atenciosamente,

<name>
Equipe de Serviços de TI"


#### Texto do 88 (menos urgente)

"Caro Time de Suporte de TI,

Estou escrevendo para relatar um valor de faturamento incorreto na minha assinatura do Google Workspace Business Standard sob a conta <acc_num>. Por favor, revise e ajuste a fatura. Aguardando sua pronta resposta.

Atenciosamente, <name>"
