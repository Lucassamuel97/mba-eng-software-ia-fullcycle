# Módulo 4 - Architecture Decision Record (ADR)

## Sumário

- [Aula 1: Introdução a ADRs](#aula-1-introdução-a-adrs)

- [Aula 2: Estrutura clássica](#aula-2-estrutura-clássica)

- [Aula 3: MADRs](#aula-3-madrs)

- [Aula 4: Status, Metadados e Fluxos](#aula-4-status-metadados-e-fluxos)

- [Aula 5: Boas práticas e dicas importantes](#aula-5-boas-práticas-e-dicas-importantes)

- [Aula 6: Quando é recomendável utilizar ADRs](#aula-6-quando-é-recomendável-utilizar-adrs)

- [Aula 7: Quando ADRs são opcionais](#aula-7-quando-adrs-são-opcionais)

- [Aula 8: Quando não devemos usar ADRs](#aula-8-quando-não-devemos-usar-adrs)

- [Aula 9: Agente de mapeamento na prática](#aula-9-agente-de-mapeamento-na-prática)

- [Aula 10: Criando potenciais ADRs](#aula-10-criando-potenciais-adrs)

- [Aula 11: Gerando ADRs com IA](#aula-11-gerando-adrs-com-ia)

- [Aula 12: Linkando e relacionando ADRs](#aula-12-linkando-e-relacionando-adrs)

- [Aula 13: Considerações finais](#aula-13-considerações-finais)


## Aula 1: Introdução a ADRs

Esta aula apresenta o **ADR (Architecture Decision Record)** como o documento que registra **decisões arquiteturais e, sobretudo, o porquê** delas. O código mostra o "o quê"; o ADR preserva restrições, trade-offs e pressões que motivaram a escolha — virando **memória técnica explícita** que sobrevive ao tempo e à rotatividade do time. Em ambientes com IA, esse registro deixa o modelo trabalhar sobre **contexto declarado** em vez de inferir motivos a partir do código.

---

### 1. ADR como registro do porquê arquitetural
* **Registra decisão + motivo:** Documenta decisões arquiteturais relevantes e, principalmente, **por que** foram tomadas.
* **Código não basta:** Ele mostra o que foi implementado, mas raramente preserva restrições, trade-offs e pressões que levaram à escolha.
* **Memória técnica explícita:** Transforma o raciocínio em registro acessível mesmo anos depois.
* **Evita tradição oral:** Reduz a perda de contexto e impede que decisões importantes virem só lembrança do time.

### 2. Memória técnica explícita e continuidade ao longo do tempo
* **Sistemas duram, pessoas rotacionam:** O projeto evolui por anos enquanto gente entra e sai.
* **Risco da memória individual:** Depender da lembrança de poucos gera interpretações incompletas, retrabalho e reversões mal informadas.
* **Continuidade do raciocínio:** Registrar preserva a escolha final **e** o porquê de ela ter feito sentido naquele momento.
* **Valor crescente:** Aumenta conforme a vida útil do sistema cresce.

### 3. Valor histórico da documentação arquitetural
* **Timeline arquitetural:** O histórico de decisões mostra a arquitetura como uma **sequência de escolhas**, não uma fotografia estática.
* **O que ajuda a entender:** Por que partes do sistema mudaram, quais direções foram priorizadas e quais consequências já eram conhecidas.
* **Manutenção mais segura:** Documentar o percurso torna evolução e manutenção menos arriscadas.

### 4. Quando ADR se torna especialmente útil
* **Impacto estrutural:** Mais valioso quando a decisão afeta múltiplas partes do sistema ou tende a gerar dúvidas no futuro.
* **Casos típicos:** Mudanças arquiteturais relevantes, escolhas com trade-offs importantes e decisões cujo motivo não fica evidente no código.
* **Nem tudo vira ADR:** Decisões operacionais corriqueiras não precisam — o foco é o que influencia a arquitetura.
* **Critério central:** Se **esquecer o porquê** prejudica a evolução do sistema, vale registrar.

### 5. Relação entre ADR e IA
* **IA opera melhor com contexto explícito:** Modelos rendem mais com registro claro do que com artefatos dispersos.
* **O que a IA faz com ADRs:** Recupera intenção arquitetural, relaciona mudanças ao longo do tempo e apoia análise, geração e revisão.
* **Sem registro:** A IA infere motivos a partir do código e de sinais indiretos — mais frágil.
* **Com memória documentada:** A IA deixa de **adivinhar** e passa a trabalhar sobre **contexto declarado**.

## Aula 2: Estrutura clássica

Esta aula detalha o **template clássico de Michael Nygard**: campos simples e suficientes para preservar o raciocínio arquitetural — **identificador + título, contexto, decisão, alternativas/trade-offs, consequências e referências**. Posiciona o ADR no ecossistema documental (não substitui PRD/HLD/LLD) e usa o caso **RabbitMQ × Kafka** para mostrar como o template explica *por que* a arquitetura seguiu um caminho.

---

### 1. ADR no ecossistema documental
* **Registra o porquê:** O ADR documenta por que uma decisão técnica relevante foi tomada.
* **Não substitui os demais:** PRD e HLD descrevem **o que** a solução é e **como** se estrutura em alto nível; o LLD detalha **como** implementar no código.
* **Papel próprio:** O ADR preserva a **justificativa** da escolha arquitetural — cada documento responde a uma pergunta diferente.

### 2. Quando criar um ADR
* **Critério:** Decisão que foi **debatida**, envolveu **trade-offs** e afeta o design/arquitetura do sistema.
* **Evita o trivial:** Concentra esforço nas decisões cujo motivo tende a se perder com o tempo.
* **Baixo custo:** Formato curto e simples — manutenção barata frente ao valor histórico.
* **Timeline arquitetural:** Cada ADR adiciona um ponto explícito na evolução do sistema.

### 3. Template clássico de Michael Nygard
* **Campos simples e suficientes:** Organiza o ADR para preservar o raciocínio sem burocracia.
* **Começo padronizado:** Identificador numérico + título descritivo, ex: "ADR-001 — Usar Redis como cache distribuído".
* **Facilita o uso:** Referência cruzada, ordenação histórica e leitura rápida em repositórios com muitos registros.
* **Baseline:** Serve de fundação conceitual para templates posteriores mais elaborados.

### 4. Identificador numérico e título
* **Número = identidade estável:** Independe de mudanças futuras no texto.
* **Título específico:** Nomeia a decisão de forma precisa — vira ponto de entrada para buscas, links e discussões.
* **Bom × vago:** "Usar Redis como cache distribuído" é melhor que "Decisão de cache".
* **Resultado:** Transforma o ADR numa **unidade documental** fácil de citar e relacionar.

### 5. Contexto
* **O cenário da decisão:** Descreve problema, motivação, restrições e forças em jogo no momento.
* **O que entra:** Limitações técnicas, conhecimento do time, custos, infraestrutura e condições do negócio.
* **Objetivo:** Mostrar em que **cenário concreto** aquela decisão fazia sentido — não defender uma tecnologia em abstrato.
* **Sem ele:** A decisão vira conclusão solta, sem as condições que a justificaram.

### 6. Decisão
* **Registra o caminho adotado:** A partir do contexto apresentado.
* **Direta:** O valor não está em esconder a escolha, mas em **conectá-la** às condições que a tornaram aceitável.
* **Sem ambiguidade:** Deixa claro o compromisso técnico assumido pelo time.
* **Núcleo do documento:** Mas só faz sentido completo lido junto com contexto, alternativas e consequências.

### 7. Alternativas e trade-offs
* **O que foi considerado:** Quais opções existiam e por que não foram escolhidas.
* **Por que é essencial:** Arquitetura quase nunca tem solução perfeita — envolve troca entre benefícios, custos, risco, prazo e capacidade operacional.
* **No exemplo:** RabbitMQ pode ser inferior em algum aspecto isolado, mas ser a melhor decisão sob restrições reais de custo, infraestrutura e conhecimento interno.
* **Ganho:** Torna os trade-offs explícitos para que o futuro interprete a escolha com **justiça técnica**.

### 8. Consequências
* **Efeitos e implicações:** Ganhos esperados, limitações aceitas, impactos operacionais e custos futuros.
* **Decisão não é gratuita:** Mostra o que o time aceitou **em troca** do benefício principal.
* **Apoia revisões:** Mudanças arquiteturais costumam surgir quando essas consequências **deixam de ser aceitáveis**.

### 9. Referências entre documentos
* **Conecta artefatos:** Liga o ADR a outras ADRs, documentos de produto, HLDs e RFCs.
* **Rede navegável:** Transforma documentos isolados em uma teia de raciocínio técnico e histórico.
* **Reduz ambiguidade:** Quando uma decisão depende de outra ou altera uma anterior, o vínculo explícito acelera a investigação.
* **Em sistemas longevos:** Essas conexões são tão importantes quanto o próprio texto do ADR.

### 10. Exemplo aplicado da estrutura
* **Caso RabbitMQ × Kafka:** O template clássico organiza a decisão em camadas claras.
* **Contexto:** Restrições de custo, infraestrutura disponível e conhecimento do time.
* **Decisão / Alternativas:** Adoção do RabbitMQ; Kafka aparece como opção considerada e descartada.
* **Consequências:** Benefícios operacionais e limitações aceitas — um documento curto, mas **suficiente** para explicar o caminho da arquitetura.

## Aula 3: MADRs

Esta aula apresenta o **MADR (Markdown ADR)**: um formato padronizado em Markdown, **legível por pessoas e parseável por máquina**. Ele não muda o conteúdo lógico da decisão — muda a **disciplina documental**: metadados estruturados (`status`, `date`, `supersedes`, `superseded by`, `amends`) e seções fixas que viabilizam **busca, validação, automação em CI/CD** e uso por IA. O critério final é **consistência suficiente**, adaptável ao contexto da organização.

---

### 1. MADR como operacionalização do ADR
* **Formato padronizado em Markdown:** Registra decisões de forma legível para pessoas e parseável por máquina.
* **Não substitui o conceito:** Torna o registro mais previsível, reduzindo variação de estrutura entre autores.
* **A diferença central:** Está menos no conteúdo lógico da decisão e mais na **disciplina documental** aplicada ao arquivo.

### 2. Padronização e parseabilidade por máquina
* **Problema da variação:** Campos, nomes e seções diferentes a cada autor fragilizam busca, validação e automação.
* **A solução:** Campos recorrentes e estrutura fixa, interpretáveis por ferramentas sem leitura humana caso a caso.
* **O que habilita:** Documento processável em pipelines, CLIs, indexadores e fluxos assistidos por IA.

### 3. Metadados estruturados
* **Semântica explícita:** `status`, `date`, `tags`, `supersedes`, `amends` e `superseded by`.
* **Não são ornamento:** Permitem saber se a decisão está ativa, quando foi registrada, quais temas cobre e como se relaciona com outras.
* **Sem eles:** A timeline arquitetural existe, mas fica **implícita** e difícil de consultar automaticamente.

### 4. Relações entre ADRs
* **Vínculos explícitos:** O MADR materializa relações em vez de deixá-las no texto corrido.
* **Os campos:** `supersedes` (substitui outra), `superseded by` (é substituída), `amends` (complementa/ajusta parcialmente).
* **Resultado:** Transforma arquivos soltos em uma **rede navegável** de decisões.

### 5. Estrutura padronizada do conteúdo
* **Seções típicas:** `Context and Problem Statement`, `Decision Drivers`, `Considered Options`, `Decision Outcome`, `Pros and Cons of the Options`, `Consequences` e `References`.
* **Refina o clássico:** Separa melhor motivadores, opções avaliadas e efeitos da escolha.
* **O ganho:** Não é burocracia — é consistência para leitura rápida, comparação entre ADRs e extração automatizada.

### 6. Exemplo de substituição explícita de decisão
* **Cenário:** Uma ADR adota gRPC no lugar de REST e declara `supersedes ADR 02`.
* **Sem ambiguidade:** Informa que a decisão anterior deixou de ser a referência principal para aquele contexto.
* **Ciclo completo:** Se no futuro outra abordagem substituir o gRPC, o `superseded by` fecha o ciclo **sem apagar o histórico**.

### 7. Integração com ferramentas
* **Ecossistema:** ADR Tools, ADR Log, scripts CLI e extensões de editor.
* **O que um CLI faz:** Cria nova ADR com a próxima numeração, aplica template consistente e prepara os campos de relacionamento/rastreabilidade.
* **Dependência:** Essas ferramentas exigem **convenções estáveis** — sem elas, automatizar vira uma coleção de exceções.

### 8. Validação estrutural e automação em pipeline
* **Formato previsível = validável:** O repositório pode rodar lint e checagens estruturais em CI/CD.
* **Exemplo (GitHub Actions):** Verificar campos obrigatórios, nomenclatura correta e integridade dos links entre documentos.
* **Benefício:** Reduz **deriva documental** e mantém a consistência do acervo conforme ele cresce.

### 9. Uso por IA
* **Contexto explícito + estruturado:** O ganho aumenta quando o contexto também é estruturado, não só presente.
* **O que um conjunto de MADRs permite:** Identificar quais decisões substituíram outras, quais temas se repetem e quando certas escolhas foram feitas.
* **Efeito:** A IA opera sobre uma **memória arquitetural** com relações e metadados claros, em vez de inferir tudo do código.

### 10. Adaptação ao contexto da organização
* **Padrão, não ritual:** MADR é útil, mas não imutável.
* **Variações possíveis:** Templates, campos adicionais e papéis como `Informed` e `Consulted` — fazem sentido em alguns times, são excesso em outros.
* **Critério:** Preservar **consistência suficiente** para leitura, governança e automação, ajustando ao contexto real da empresa.

## Aula 4: Status, Metadados e Fluxos

Esta aula detalha o **ciclo de vida** de um ADR pelos seus **status** (`Draft`, `Proposal`, `Accepted`, `Rejected`, `Withdrawn`, `Deprecated`, `Superseded`) e pelos **metadados de relação** (`supersedes`/`superseded by`, `amends`, `relatesTo`, `dependsOn`). A regra de ouro: **status reflete o estado real** da decisão e **links refletem a relação real** entre documentos — usar o vínculo errado distorce a leitura histórica do acervo.

---

### 1. Proposal, Draft e o início formal da decisão
* **Não são sinônimos:** `Draft` é documento ainda em elaboração (pode circular de forma restrita); `Proposal` indica que a decisão já entrou em discussão/aprovação.
* **Diferença de governança:** Um rascunho pode existir **fora** do processo decisório; uma proposta já entra no **fluxo institucional** da arquitetura.

### 2. Accepted e a vigência da decisão
* **Referência oficial:** `Accepted` marca o ponto em que a decisão passa a valer.
* **Não é "implementado":** Significa que o direcionamento foi aprovado e deve orientar novas mudanças, não que tudo já foi construído.
* **Na timeline:** É o marco que torna a decisão **vigente** no acervo.

### 3. Rejected versus Withdrawn
* **Rejected:** A proposta foi analisada e **descartada** após avaliação — negativa deliberada.
* **Withdrawn:** A decisão foi **retirada de pauta** antes de seguir/ser aprovada, por mudança de contexto, prioridade ou interesse.
* **Por que distinguir:** Um registra discordância técnica; o outro registra **interrupção do processo**, não necessariamente discordância.

### 4. Deprecated como legado ainda válido
* **Não apaga nem invalida:** A decisão deprecada não invalida automaticamente o que já foi construído com ela.
* **O que comunica:** A escolha **não deve mais ser adotada** em novos contextos, mas segue relevante para interpretar legados.
* **No exemplo:** Pode deixar de ser recomendada hoje **sem exigir migração imediata** de tudo que a usou.

### 5. Superseded e substituição explícita
* **Substituição por outra:** `Superseded` indica que uma decisão anterior foi trocada por uma mais recente.
* **Pareamento de vínculos:** Vem com `superseded by` (aponta o sucessor); o novo documento declara `supersedes` (indica quem substituiu).
* **Benefício:** Evita ambiguidade sobre **qual ADR está vigente** e preserva a leitura histórica.

### 6. Metadados como estrutura da evolução histórica
* **Status × metadados:** O status diz a situação atual; os metadados dizem como o documento **se conecta** ao acervo.
* **Os campos-chave:** `supersedes`, `superseded by` e `amends` transformam ADRs isolados em sequência interpretável.
* **O que permitem:** Reconstruir a evolução arquitetural **sem depender da memória** do time.

### 7. Amends e alteração parcial
* **Quando usar:** A decisão antiga **continua existindo**, mas recebe um ajuste parcial.
* **Não é substituição:** Registra correção, extensão ou refinamento que altera só **parte** do conteúdo ou escopo.
* **Evita falsa ruptura:** Comunica **continuidade com modificação localizada**, não troca total.

### 8. RelatesTo versus DependsOn
* **relatesTo:** Relação técnica **sem dependência obrigatória** — ex: duas ADRs sobre gateways de pagamento que compartilham contexto, mas existem independentes.
* **dependsOn:** Mais forte — a decisão atual **só faz sentido/funciona** porque uma anterior já foi tomada.
* **A escolha do vínculo:** Define se há acoplamento real entre as decisões.

### 9. Fluxo de aprovação e governança do documento
* **Início:** `Draft`, nem sempre público; às vezes ocupa o espaço de uma RFC.
* **Submissão:** Ao time, tech lead ou diretoria, vira **proposta**; se aprovado, torna-se `Accepted`.
* **Depois:** A governança continua — permanecer vigente, virar `Deprecated` para novos usos ou ser `Superseded` por uma decisão posterior.

### 10. Regras de aplicação dos status e links
* **Reflitam a realidade:** Status = estado real da decisão; links = relação real entre documentos.
* **Deprecated × Superseded:** Não use `Deprecated` quando houve **substituição explícita** — aí `Superseded` com referência cruzada comunica melhor.
* **relatesTo × dependsOn:** Não use `relatesTo` para esconder dependência estrutural — se uma decisão **sustenta** a outra, o vínculo correto é `dependsOn`.

## Aula 5: Boas práticas e dicas importantes

Esta aula consolida o que mantém um acervo de ADRs **útil ao longo do tempo**: uma decisão por documento, escrita objetiva, nomenclatura rastreável, **governança por pull request** e **links bidirecionais** com HLD/FDD. Reforça a regra de **não reescrever o passado** (marcar, não apagar) e o alerta central da era da IA: **documentação errada pode ser pior que ausência**, porque o agente a consome como contexto válido e propaga o erro.

---

### 1. Uma ADR por decisão
* **Granularidade certa:** Registra **uma única** decisão arquitetural, não o sistema inteiro.
* **Evita:** Documentos longos, vagos e difíceis de manter — e torna a timeline mais precisa.
* **Decisão recorrente:** Consolidar em um ADR próprio e **referenciá-lo**, em vez de duplicar o raciocínio em vários lugares.

### 2. Escrita objetiva e técnica
* **Registro, não narrativa:** É o raciocínio que levou à escolha, não uma história extensa.
* **Contexto a serviço da decisão:** Indispensável, mas existe para **sustentar** a escolha, não para deixar o texto prolixo.
* **Quanto mais direto:** Mais fácil revisar, comparar alternativas e usar em busca, automação e IA.

### 3. Nomenclatura consistente e rastreabilidade
* **Identificadores estáveis:** ADR001, ADR002 e variações por domínio/módulo/componente — só funcionam com **convenção previsível**.
* **Objetivo operacional:** Localizar, ordenar, citar e relacionar decisões sem ambiguidade (não é estética).
* **Sem isso:** Se o time não acha o ADR rápido, o repositório vira um **diretório de arquivos**, não memória técnica.

### 4. Revisão e governança por pull request
* **Mesmo rigor do código:** Pull request, comentários, aprovação e histórico de mudanças.
* **O que gera:** Artefato governado, menos decisões mal formuladas e **responsabilização** sobre o que entra no acervo.
* **Mais crítico com IA:** Prompts, instruções e documentos alteram diretamente o comportamento do agente sobre o sistema.

### 5. Links bidirecionais entre ADR, HLD e FDD
* **Apontar nos dois sentidos:** O ADR aponta para os artefatos de requisito/desenho, e eles apontam **de volta** para a decisão.
* **O que cria:** Navegação confiável entre motivo, impacto estrutural e origem funcional da escolha.
* **Sem o encadeamento:** O leitor encontra peças soltas, mas **não reconstrói** o raciocínio completo.

### 6. Encadeamento documental e contexto de decisão
* **Decisão não nasce isolada:** Pode depender de um requisito em FDD, de uma restrição em HLD ou de outra decisão anterior aceita.
* **Encadear = explicitar:** Dependências e relações de leitura, formando uma **malha coerente** em vez de arquivos independentes.
* **Vale para humanos e IA:** Agentes inferem melhor quando as conexões **já estão declaradas**.

### 7. Não reescrever o passado
* **Histórico preservado:** Decisões antigas permanecem como foram tomadas, mesmo quando deixam de valer.
* **Ao mudar:** Criar um **novo ADR** e ajustar o status/relação do anterior — não reescrever o documento antigo.
* **Benefício:** Mantém a evolução **auditável** e não apaga o contexto que justificou decisões passadas.

### 8. ADR desatualizada deve ser marcada, não apagada
* **Sinalizar explicitamente:** Decisão que deixa de valer precisa ser marcada como substituída, não ficar ambígua.
* **Papel operacional do `superseded`:** Impedir que leitores e ferramentas tratem uma decisão antiga como atual.
* **Em acervos com IA:** Essa marcação reduz respostas incorretas baseadas em documentação obsoleta.

### 9. Documentação errada pode ser pior que ausência
* **Falsa confiança:** Documentação incompleta, contraditória ou mal conectada engana.
* **Humano × agente:** Pessoas podem desconfiar e investigar; a IA tende a usar o texto como **contexto válido** e propagar o erro em código, sugestões e análises.
* **Conclusão:** Qualidade documental é **requisito operacional**, não luxo editorial.

### 10. IA exige padronização e revisão disciplinada
* **Não elimina entendimento:** Gerar com IA não dispensa conhecer o tipo de documento nem a governança.
* **Sem prompt claro, convenção e revisão:** O resultado tende a ser prolixo, inconsistente e contraditório com o acervo.
* **Dependência direta:** A utilidade da IA depende da **qualidade estrutural** dos ADRs e dos vínculos com os demais documentos.

## Aula 6: Quando é recomendável utilizar ADRs

Esta aula define **quando um ADR é altamente recomendado**: decisões com **impacto arquitetural**, que **permanecem por muito tempo** e cujo **motivo deixará de ser óbvio** no futuro. Percorre os casos clássicos — tecnologias-base, padrões de comunicação, persistência, auth, observabilidade, deploy/infra, resiliência, versionamento de API, lock-in e substituição de componentes críticos — sempre pela mesma lente: o quanto a escolha é **sistêmica e cara de reverter**.

**Situações que merecem um ADR**

| Situação | Por que merece um ADR |
| --- | --- |
| Escolha de tecnologias base (banco de dados, linguagem, framework principal, mensageria) | Afeta todo o ciclo de vida do sistema, performance e custos. |
| Padrões de comunicação (REST, gRPC, eventos, GraphQL) | Define como os serviços interagem e como o sistema se expande. |
| Estratégia de persistência (SQL, NoSQL, Redis, etc.) | Envolve trade-offs de consistência, disponibilidade e complexidade. |
| Autenticação e autorização (JWT, OAuth2, OpenID Connect) | Impacta segurança e compatibilidade entre componentes. |
| Observabilidade e telemetria (OpenTelemetry, Prometheus, tracing) | Crucial para monitoramento e debugging entre times. |
| Estratégia de deploy e infraestrutura (Kubernetes, ECS, Cloud Run, Terraform) | Define como o sistema escala, é versionado e mantido. |
| Padrões de resiliência e fallback (retry, circuit breaker, timeout) | Determinam confiabilidade sob falhas e carga alta. |

---

### 1. Critério central de elegibilidade
* **Os três sinais:** Impacto arquitetural + permanência por bastante tempo + motivo que deixará de ser óbvio no futuro.
* **Não é qualquer escolha:** Registra o que **altera a estrutura** do sistema ou condiciona sua evolução.
* **Custo de perder o contexto:** A decisão segue influenciando código, operação, integrações e times muito depois da implementação.

### 2. Decisões estruturais e impacto arquitetural
* **Quando aparece:** A escolha afeta vários componentes, módulos ou times — não um trecho isolado.
* **Cria restrições duradouras:** Muda interfaces, dependências, operação, observabilidade, segurança ou forma de escalar.
* **Quanto mais difícil reverter:** Mais sistêmica a consequência, mais forte a justificativa para um ADR.

### 3. Tecnologias-base como decisões de longa duração
* **Moldam o ciclo de vida:** Banco principal, linguagem, framework central e mensageria.
* **O que influenciam:** Performance, custo operacional, contratação, ecossistema de bibliotecas e como o time resolve problemas.
* **Caras de trocar:** Migração custosa e arriscada — o ADR preserva **por que** a base foi adotada e quais alternativas foram descartadas.

### 4. Padrões de comunicação
* **Contratos de interação:** REST, gRPC, eventos, GraphQL, MCP e A2A não são detalhes locais.
* **Tendem a permanecer:** Orientam novas integrações, tooling e observabilidade mesmo quando o comportamento evolui.
* **Novo padrão = novas regras:** A arquitetura passa a conviver com trade-offs adicionais, o que justifica um ADR específico.

### 5. Estratégias de persistência
* **Mais que escolher produto:** Define consistência, disponibilidade, latência e complexidade operacional.
* **Trade-offs explícitos:** Postgres × MySQL só faz sentido quando o time explica o **porquê**, não como preferência pessoal.
* **Central e cara de substituir:** A estratégia de dados costuma ser duradoura — apropriada para ADR.

### 6. Autenticação e autorização
* **Segurança e interoperabilidade:** JWT, OAuth2 e OpenID Connect afetam compatibilidade entre componentes internos e externos.
* **O que definem:** Como identidades circulam, como permissões são verificadas e quais integrações futuras serão mais simples ou difíceis.
* **Mudanças se propagam:** Envolvem risco operacional amplo — o racional precisa ficar explícito em ADR.

### 7. Observabilidade e telemetria como ADR
* **Como o sistema é entendido em produção:** A organização da stack de telemetria é decisão arquitetural.
* **O que muda:** OpenTelemetry, Collector, sidecar, envio direto ao vendor ou intermediário alteram custo, acoplamento, padronização e evolução.
* **Tracing com/sem sampling:** Muda volume de dados, precisão diagnóstica e viabilidade econômica — não deve ficar implícito.

### 8. Deploy e infraestrutura como ADR
* **Modelo operacional, não só ferramenta:** Kubernetes, ECS, Cloud Run e Terraform definem como escalar, versionar e manter.
* **O que determinam:** Grau de automação, complexidade da plataforma, forma de rollout e conhecimento que o time precisa sustentar.
* **Dependências difíceis de remover:** Afetam todo o ambiente produtivo — racional merece registro formal.

### 9. Resiliência e fallback como ADR
* **Comportamento sob falha:** Circuit breaker, retry e timeout definem como o sistema reage a degradação e alta carga.
* **Não são cosméticos:** Alteram confiabilidade percebida, consumo de recursos, propagação de erro e experiência operacional.
* **Postura sistêmica:** Escolher um padrão de resiliência é definir uma posição diante de falhas — precisa ser documentado.

### 10. Versionamento de API
* **Controla compatibilidade contratual:** Decisão arquitetural sobre como evoluir sem quebrar consumidores.
* **O que define:** Quanto legado manter e como introduzir mudanças incompatíveis.
* **Efeito acumulado:** Impacta múltiplas integrações por anos — o ADR evita perder o motivo da política escolhida.

### 11. Lock-in técnico e operacional
* **Além de depender de uma tecnologia:** Frameworks, middlewares ou vendors proprietários trazem custos futuros de migração, treinamento, renegociação e adaptação de processos.
* **Vira parte da arquitetura:** Quando um API Gateway proprietário estrutura tráfego e segurança, a **dificuldade de substituição** passa a ser estrutural.
* **Deve ser registrado:** Para que o custo do lock-in seja uma decisão consciente.

### 12. Substituição de componentes críticos
* **Mexe nas fundações:** Trocar RabbitMQ por Kafka, substituir um SDK corporativo ou alterar um componente central.
* **Reversão cara:** O impacto se espalha por múltiplos serviços e o sucesso depende de entender por que o anterior deixou de atender.
* **ADR como memória da transição:** Referência para futuras revisões ou novas substituições.

## Aula 7: Quando ADRs são opcionais

Esta aula trata a **zona cinzenta**: decisões que existem, mas cujo efeito pode ser **local, reversível ou já absorvido** pela cultura do time. O critério deixa de ser "houve decisão" e passa a ser "isso precisa virar **memória arquitetural explícita**?" — pesando o **custo de documentar o óbvio**. O fio condutor é o **contrato público** e a **ruptura de paradigma**: o que sobe de nível merece ADR; o que é convenção local, não.

---

### 1. Regra geral e zona cinzenta
* **Forte candidato:** Decisão com implicações em performance, segurança, custo, interoperabilidade ou manutenção.
* **A zona cinzenta:** Quando o efeito é local, reversível ou já absorvido pela cultura técnica.
* **Critério deslocado:** De "houve decisão" para "essa decisão precisa virar **memória arquitetural explícita**".
* **Custo conta:** Registrar o óbvio consome tempo sem aumentar entendimento futuro.

### 2. Padrão arquitetural local versus mudança de paradigma
* **Padrão local:** Convenção de implementação do time (MVC, Clean Architecture, hexagonal) usada de forma recorrente.
* **Redundante documentar:** Se já é o boilerplate normal e estável da empresa, a decisão está institucionalizada.
* **Quando muda:** Ruptura de paradigma — ex: migrar de MVC estrito para Clean Architecture + orientação a eventos altera responsabilidades, fronteiras e evolução.
* **Sobe de nível:** Aí deixa de ser convenção local e justifica ADR.

### 3. Modelagem de domínio versus estilo de modelagem
* **Não por item:** Entidades, agregados e regras isoladas mudam com frequência — não pedem um ADR cada.
* **O que merece registro:** O **estilo de modelagem** adotado — a forma estrutural de organizar o domínio.
* **Exemplo:** DDD com decisões explícitas sobre Aggregate Root, árvore de dependências e Value Objects, quando é uma forma incomum ou deliberadamente diferente.
* **Função:** Registrar a **opção estrutural** que orienta várias regras, não catalogar cada regra.

### 4. Organização de pastas e módulos como caso opcional
* **Melhor em docs operacionais:** `README` ou `CONTRIBUTING.md` orientam contribuição cotidiana com menos atrito.
* **ADR só quando:** A organização expressa uma decisão arquitetural mais profunda, não só convenção de navegação.
* **Reflete padrão conhecido:** Formalizar em ADR gera burocracia.
* **Materializa nova separação:** Se traz nova modularização ou responsabilidades, o caso sobe de nível.

### 5. Decisões menores e critério de contratos públicos
* **Design não vira ADR sozinho:** Strategy, Adapter ou certas interfaces não exigem ADR só por serem design.
* **Ponto de elevação — contrato público:** Quando a interface passa a ser consumida por outros sistemas, APIs ou SDKs, cria dependências externas.
* **Por que registrar:** Mudanças futuras podem **quebrar consumidores** ou gerar acoplamentos difíceis de desfazer.
* **Sem contrato público:** Continua sendo detalhe local de implementação.

### 6. SDKs e exposição arquitetural
* **Contrato pesa mais que o tamanho do código:** Mesmo com implementação simples, a superfície pública define como terceiros integram.
* **Impacto desproporcional:** A exposição carrega peso arquitetural maior que a complexidade interna.
* **O que registrar:** Por que certos contratos foram expostos e por que aquela abordagem — reduz ambiguidade na evolução.
* **Dependentes externos:** Tornam o caso muito mais forte (nem todo SDK exigirá).

### 7. Configurações específicas como decisão contextual
* **Normalmente não é ADR:** Timeout, batch size e afins pertencem a FDD, LLD ou HLD — ajustes operacionais que variam.
* **Quando sobe:** Ao deixar de ser tuning local e virar **restrição sistêmica** ou estratégia incomum.
* **Exemplo:** Um timeout crítico que sustenta carga pesada, impõe comportamento fora do padrão ou força compensações relevantes.
* **Critério:** Não é o número, mas o **papel estrutural** que ele desempenha.

### 8. Contexto do time e do projeto
* **Mesma escolha, decisões diferentes:** Maturidade do time, padrões consolidados e tipo de sistema mudam o custo-benefício.
* **Stack consolidada:** Redocumentar a convenção pouco acrescenta.
* **Time migrando de paradigma:** A documentação alinha linguagem, fronteiras e expectativas.
* **O julgamento:** Depende menos da tecnologia e mais do quanto a decisão **precisa ser explicada** para continuar compreendida.

### 9. Trade-offs de documentação
* **Os dois extremos:** Documentar demais vira burocracia; de menos apaga o raciocínio das decisões relevantes.
* **O equilíbrio:** Evitar o documento óbvio **e** a omissão de mudanças estruturais.
* **Exemplos:** Migrar de MVC para DDD + Clean Architecture **merece** (houve ruptura); trocar Repository por DAO em um microserviço pequeno com duas tabelas **não** compensa.
* **O valor real:** O ADR vale quando preserva **contexto que não permanecerá evidente** no código ou na cultura.

## Aula 8: Quando não devemos usar ADRs

Esta aula marca os limites: ADR **não é log operacional**, não é lugar de refatorações triviais, decisões temporárias, bugs ou hotfixes. Apresenta a **regra dos 3 Es** (estrutural, evidente, estável) como filtro prático e alerta contra a **"documentacite"** — o impulso de documentar tudo, que infla o acervo e, em ambientes com IA, vira **ruído** que compete com os documentos realmente importantes. O lema: **documentar melhor, não documentar mais**.

---

### 1. ADR não é log operacional
* **Decisão, não execução:** Registra escolha arquitetural, não o histórico do trabalho diário.
* **Já coberto por outros artefatos:** Commits, PRs, issues, code review e changelog cobrem alterações operacionais e justificativas locais.
* **Sintoma de erro:** Quando o documento nasce para explicar uma feature (não uma escolha estrutural), **duplica** informação existente.
* **Resultado:** Ruído documental — mais texto para manter, sem ganho de memória arquitetural.

### 2. Refatorações de baixo impacto e ajustes triviais
* **Refatoração interna:** Efeito restrito ao código local — explica-se no próprio PR ou em docs de engenharia.
* **Linters, formatter, convenções:** Funcionam melhor como guideline em `README`, `CONTRIBUTING.md` ou padrões internos.
* **A pergunta útil:** A mudança altera **como o sistema evolui** ou só **como o time escreve código**?
* **Se for a segunda:** ADR tende a ser excesso.

### 3. Decisões temporárias como anti-caso
* **ADR é para o duradouro:** Decisões temporárias são anti-caso clássico.
* **Exemplo:** "Vamos usar Redis só para testar" é prova de conceito/experimento, não decisão estabilizada.
* **Risco:** Registrar como ADR **congela prematuramente** algo que talvez nem sobreviva às próximas semanas.
* **Documento correto:** Issue, RFC leve, nota de experimento ou registro do spike técnico.

### 4. Estabilidade da decisão
* **Muda toda hora ≠ ADR:** Ainda não atingiu maturidade para compor a memória arquitetural.
* **Estabilidade ≠ imutabilidade:** É **expectativa razoável de permanência** por meses ou anos.
* **Por que importa:** O valor do ADR aparece quando alguém precisa entender no futuro por que uma direção foi adotada e mantida.
* **Se oscila a cada iteração:** O documento formal **envelhece antes** de gerar valor.

### 5. Bugs, hotfixes e incidentes
* **Pertencem à manutenção:** Bug, hotfix e ajuste operacional vão para changelog, issue, postmortem ou documento de incidente.
* **O fato relevante ali:** O problema ocorrido e sua correção imediata.
* **A exceção:** Quando o incidente revela a necessidade de uma mudança **arquitetural estável** — aí nasce um ADR para a resposta estrutural.
* **Não substitui:** O ADR documenta a **resposta** ao incidente, não o incidente em si.

### 6. Regra dos 3 Es
* **Estrutural:** Afeta construção ou integração do sistema.
* **Evidente:** Outras pessoas precisarão entender seu racional no futuro.
* **Estável:** Expectativa de durar meses ou anos.
* **Filtro prático:** Quando um dos três falta, o valor do ADR cai bastante — não é lei absoluta, mas separa memória arquitetural de documentação transitória.

### 7. Documentacite e excesso documental
* **O impulso:** "Documentacite" é documentar tudo só porque documentação parece sempre boa.
* **Efeito oposto:** O acervo cresce, a manutenção piora e fica difícil distinguir o que orienta a arquitetura.
* **Perda de confiança:** Documentos importantes se misturam com registros irrelevantes.
* **Boa governança:** Exige **poda**, não apenas produção.

### 8. Ruído documental e efeito na IA
* **Excesso não é neutro:** Documentação demais compete por atenção com os documentos importantes.
* **Risco para a IA:** ADRs sobre detalhes operacionais/triviais fazem o modelo inferir relevância arquitetural onde não há.
* **Consequências:** Mais ambiguidade, pior recuperação de contexto e respostas baseadas em sinais fracos.
* **A dupla face:** ADR bom **organiza** a memória do sistema; ADR irrelevante **piora** essa memória.

### 9. Aplicando o filtro no cenário recorrente
* **Nem toda mudança sobe ao nível de ADR:** Ajustar um formatter, mudar um valor operacional, fazer hotfix ou testar uma tecnologia provisoriamente **não** é escolha arquitetural estável.
* **Quando o ADR entra:** Ao deixar de ser experimento/operação e passar a **orientar a estrutura** por tempo suficiente para exigir memória explícita.
* **O objetivo:** Não documentar mais, e sim **documentar melhor**.

## Aula 9: Agente de mapeamento na prática

Esta aula apresenta o **ADR Analyzer**: um agente para **descobrir ADRs em sistemas legados**, reconstruindo decisões a partir de estrutura, contexto e histórico. O fluxo tem duas fases — **mapear o codebase** (gerando o `mapping.md`) e **identificar ADRs potenciais** — com heurísticas por categoria, **red flags** para podar falsos candidatos, **pontuação** (`must document` × `consider`) e uso do **Git** para reconstruir a timeline. O objetivo não é gerar ADRs prontos, mas transformar o repositório em uma **fila racional de candidatos**.

> 🔌 **Plugin/doc do agente** (outro repositório): [adrs-management / USAGE.md](https://github.com/Lucassamuel97/claude-plugins/blob/main/plugins/adrs-management/USAGE.md)

---

### 1. ADR Analyzer e o problema do legado
* **Passo intermediário:** Entre código bruto e documentação formal.
* **Novo × legado:** Projeto novo registra decisões desde o início; legado precisa **reconstruí-las** a partir de estrutura, contexto e histórico.
* **Função do Analyzer:** Automatizar a descoberta inicial e tornar o codebase **evidência navegável**.
* **Objetivo imediato:** Não gerar ADRs já, mas **localizar candidatos** plausíveis por sinais arquiteturais.

### 2. Fase 1: mapeamento do codebase
* **Visão estrutural:** Percorre o repositório para entender como o sistema é composto.
* **O que identifica:** Diretórios, módulos, padrões, tecnologias, banco, mensageria, caching, cloud services, integrações e elementos cross-cutting.
* **Cruza com contexto:** Usa documentos do projeto para enriquecer a interpretação.
* **Incremental se preciso:** Em codebases grandes, mas com a mesma função — produzir base confiável para análise.

### 3. `mapping.md` como artefato intermediário
* **Retrato técnico consumível:** Por pessoas e por agentes.
* **O que reúne:** Nome, propósito, overview, stack, notas de contexto, insights, módulos, localização de componentes, dependências, padrões, arquivos principais, escopo e referências cross-cutting.
* **Não é ADR:** Funciona como **inventário estruturado** para a próxima etapa, sem substituir documentação de arquitetura.
* **Qualidade importa:** Influencia diretamente a precisão da identificação de decisões.

### 4. Contexto adicional e enriquecimento semântico
* **Além da sintaxe:** Arquivos de contexto ajudam a interpretar o código por trás da superfície.
* **Cross-reference:** Liga intenção declarada (docs) à implementação observada.
* **`addContextNotes`:** Registra inferências úteis que não aparecem claramente na estrutura.
* **Efeito:** Reduz falsos positivos e aumenta a chance de detectar decisões realmente arquiteturais.

### 5. Fase 2: identificação de ADRs potenciais
* **O que faz:** Lê o `mapping.md`, consulta ADRs existentes e reanalisa os arquivos mais relevantes.
* **Saída intermediária:** Documentos com informação suficiente para justificar uma ADR formal depois — não ADRs finais.
* **Por que separar:** Mapeamento não basta para escrever decisão completa com contexto, trade-offs e consequências.
* **Ordem:** Primeiro identifica o candidato, depois formaliza a decisão.

### 6. Categorias de decisão que o agente procura
* **Heurísticas por categoria:** Infraestrutura, framework, plataforma, data layer, APIs, protocolos, autenticação, pagamentos, AI, real time, media processing e IoT.
* **Para que servem:** Concentrar a análise em escolhas com efeito **sistêmico e duradouro**.
* **Não são fixas:** Adaptáveis ao domínio e à stack da empresa.
* **Foco:** Ensinar o agente a procurar **decisões estruturais**, não detalhes locais.

### 7. Red flags e exclusão de falsos candidatos
* **Filtros automáticos:** Impedem promover ruído ao nível de ADR.
* **O que desqualificar:** Modelagem de domínio, entidades de negócio, workflows operacionais, configs triviais, implementações locais e detalhes granulares — salvo quando viram estilo estrutural explícito.
* **Evita inflar o acervo:** Com classes, parâmetros e regras que pertencem a outros artefatos.
* **Tão importante quanto detectar:** Sem poda, o agente documenta demais e mal.

### 8. Pontuação e classificação entre `must document` e `consider`
* **Score após os filtros:** Baseado em escopo, impacto e aderência aos critérios de ADR.
* **Duas faixas:** `must document` (claramente precisa) e `consider` (exige julgamento humano).
* **Evita a falsa dicotomia:** Entre "gera ADR" e "ignora" — que produz excesso ou omissão.
* **Organiza a fila:** Prioriza o que tem maior valor arquitetural.

### 9. Git como reconstrução temporal da arquitetura
* **Dimensão temporal:** O estado atual do código não mostra sozinho.
* **Ferramentas:** `git log`, `--follow`, diffs e busca por keywords revelam quando módulos surgiram, mudaram ou foram substituídos.
* **Benefícios:** Reconstrói a timeline arquitetural, reduz duplicação de ADRs e melhora a detecção de relações.
* **Sem Git:** A análise continua, mas perde evidência histórica importante.

### 10. Fluxo operacional completo
* **Quatro passos:** Mapear o codebase → gerar `mapping.md` → identificar ADRs potenciais → produzir ADRs formais.
* **No Rate Limiter:** O primeiro resultado útil é um **mapa** (módulos, storage, middleware, bootstrap, componentes centrais e trade-offs), não uma decisão pronta.
* **Em sistemas maiores:** Ordena por onde começar, indicando módulos prioritários para análise profunda.
* **Efeito:** Transforma o legado em uma **fila racional de candidatos**, em vez de depender da memória oral do time.

## Aula 10: Criando potenciais ADRs

Esta aula detalha o **Potential ADR**: o **dossiê intermediário** entre detectar uma decisão e escrever a ADR formal. Mais rico em **evidências, timeline (Git) e perguntas abertas**, ele prepara o julgamento humano e a geração posterior. A análise pode rodar **por módulo em paralelo**, classificando candidatos em `must document` × `consider` e materializando tudo em uma pasta `potential-adrs` — só então faz sentido formalizar.

---

### 1. Potential ADR como artefato intermediário
* **Entre detecção e formalização:** Dossiê técnico que reduz o salto entre código bruto e documentação final.
* **Função:** Reunir contexto suficiente para decidir **se** formalizar e **como** escrever.
* **Mais rico que a ADR final:** Pode ter evidências, perguntas abertas e histórico — porque prepara o julgamento humano e a geração.

### 2. Seleção de módulos e análise paralela
* **Após o `mapping.md`:** A identificação pode rodar por módulo ou componente.
* **Paralelismo:** Cada módulo recebe um agente dedicado — acelera e evita misturar decisões de áreas diferentes.
* **Mais precisão:** Cada agente trabalha com contexto local, caminhos de código e responsabilidades específicas.

### 3. Estrutura do documento potencial
* **Cabeçalho:** Título da decisão candidata, módulo, categoria arquitetural, prioridade e data de identificação.
* **Descrição:** O que foi detectado, qual estratégia está em uso e onde ela aparece no código.
* **Efeito:** Transforma um candidato abstrato em **objeto inspecionável**, com escopo claro e pronto para revisão.

### 4. Evidências de código e rastreabilidade
* **A força vem das evidências:** Arquivos, trechos, configurações, tabelas e referências cruzadas.
* **Mostra, não só afirma:** Onde a decisão está materializada e como afeta o comportamento.
* **Reduz alucinação:** Facilita validar se a interpretação da IA corresponde à arquitetura implementada.

### 5. Timeline via Git e reconstrução de contexto
* **Origem rastreável:** Aponta quando a decisão surgiu, em qual commit e com que mensagem.
* **Recupera contexto perdido:** Especialmente em legados onde a motivação original não está em documentos vigentes.
* **Memória mais confiável:** A decisão é lida como **evolução histórica**, não só estado atual do código.

### 6. Must Document versus Consider
* **`Must document`:** A evidência já sustenta formalização **prioritária**.
* **`Consider`:** Há zona cinzenta — o julgamento humano confirma relevância, estabilidade ou impacto.
* **Equilíbrio:** Evita tanto a omissão de decisões estruturais quanto a inflação com casos marginais.

### 7. Trade-offs, impacto e implicações futuras
* **Mais que localizar código:** Organiza o raciocínio em torno de impacto, trade-offs, complexidade, conhecimento exigido e consequências.
* **Exemplo:** Cache orientado por ambiente — simplificar o dev local pode **reduzir a paridade** com produção.
* **Antes da ADR formal:** Essa tensão precisa aparecer, porque é ela que **justifica** a decisão e orienta a revisão.

### 8. Perguntas abertas para futura formalização
* **Explicitar o não resolvido:** Um bom documento mostra o que ainda está em aberto.
* **Exemplos:** "Substitui uma decisão anterior?", "É obrigatório em todos os ambientes?", "Há risco se o fallback divergir de produção?".
* **Função:** Preparar a ADR final **sem fingir certeza** — funcionam como checklist de validação.

### 9. Leitura prática dos exemplos detectados
* **No Rate Limiter:** A camada nova é a **pré-documentação** da decisão.
* **`In-Memory Map-Based Storage`:** Registra que é thread-safe, usa `mutex`, oferece TTL e troca simplicidade por risco de consumo de memória.
* **`Client Key Extraction Strategy`:** Mostra que identificar o cliente **não é detalhe local** — altera a semântica do rate limiting.
* **O valor:** Transformar recorrências do código em **decisões argumentadas**, com evidência, impacto e perguntas pendentes.

### 10. Saída operacional do processo
* **Pasta `potential-adrs`:** Separada por prioridade e por módulo.
* **Permite inspecionar:** O que merece ADR imediata e o que ainda depende de análise, ajuste de prompt ou fórmula de priorização.
* **Só então formalizar:** A ADR chega com **contexto reconstruído** e menos espaço para ambiguidade.

## Aula 11: Gerando ADRs com IA

Esta aula apresenta o **ADR Generator**: o agente que converte um **Potential ADR** em **ADR formal (MADR)**. A ordem importa — primeiro evidência, depois formalização — para reduzir especulação. A geração foca em `Must Document`, é controlada por prompt/parâmetros (nível arquitetural, sem dumps de código) e usa o marcador **`Needs Input`** para sinalizar lacunas que **exigem complemento humano** em vez de alucinar. O critério central: distinguir o que é **inferível** do que **depende de contexto de negócio**.

---

### 1. ADR Generator
* **Intermediário → formal:** Usa o dossiê da Potential ADR como entrada e produz um documento MADR (contexto, decisão, opções, consequências, referências).
* **Converte evidência em padrão:** Documentação estruturada **sem começar do zero**.
* **Condição de confiança:** Só é confiável quando a decisão pode ser **inferida** de código, histórico e documentos de apoio.

### 2. Geração formal a partir de artefato intermediário
* **Menos especulação:** A escrita não parte do codebase cru, mas do dossiê levantado.
* **O que o agente lê:** Categoria, prioridade, score, datas, decisões extraídas e contexto histórico — reorganizados em template estrito.
* **Ordem deliberada:** Primeiro levantar evidência, depois formalizar.
* **Se invertida:** A IA preenche lacunas com texto **plausível, mas não necessariamente verdadeiro**.

### 3. Escopo de geração: Must Document versus Consider
* **Foco no forte:** A automação pode se limitar a `Must Document`, deixando `Consider` fora do fluxo padrão.
* **Filtro operacional:** Formaliza primeiro o que já tem evidência forte de impacto arquitetural.
* **Expansível:** Um parâmetro adicional pode incluir casos intermediários quando necessário.
* **Efeito:** Evita inflar o acervo com ADRs **fracas ou prematuras**.

### 4. Configuração do gerador e controle do output
* **Depende de prompt e parâmetros:** Idioma, limite de arquivos de referência, remoção de code blocks e nível de escrita.
* **Nível arquitetural:** Enfatizar padrões, tecnologias high-level, trade-offs e fatores de negócio.
* **Por quê:** Impedir que a ADR vire colagem de trechos de código ou descrição local demais.
* **Resultado esperado:** Um documento legível como **decisão**, não como dump técnico.

### 5. Needs Input
* **Marcador de lacuna:** Sinaliza, dentro da ADR, onde falta evidência para sustentar o racional.
* **Onde aparece:** Fatores de negócio, estratégia, stakeholders, iniciativa ou custo.
* **Em vez de alucinar:** O agente aponta exatamente onde o **complemento humano é obrigatório**.
* **Ganho:** Transforma incerteza em **item revisável** — mais seguro que esconder a ausência de contexto.

### 6. ADR inferível versus ADR que exige input humano
* **Inferível:** Código, histórico de Git e documentos deixam claros o problema, a escolha e parte dos trade-offs.
* **Exige input:** Depende de motivações não materializadas — restrições contratuais, decisões executivas, contexto competitivo ou critérios comerciais da época.
* **Distinção operacional:** Define se o agente conclui sozinho ou **interrompe com perguntas abertas**.
* **Evita o erro:** Tratar toda decisão arquitetural como se fosse puramente técnica.

### 7. Uso de datas, Git e contexto histórico
* **Datas ancoram a decisão:** No momento em que ela fez sentido — não são cosméticas.
* **O que o Git reconstrói:** First commit, evolução de arquivos e relações temporais — quando a escolha surgiu, o que substituiu e com o que se conecta.
* **Benefício:** Melhora o contexto e reduz ADRs **anacrônicas**.
* **Sem histórico:** A formalização perde precisão temporal e parte do racional enfraquece.

### 8. Relações entre ADRs e evolução da decisão
* **Registra vínculos:** Dependências, substituições e alterações parciais entre decisões.
* **Exemplo (pagamentos):** Uma decisão inicial baseada em PayPal pode ser parcialmente alterada por outra ligada ao Pagar.me, **preservando a linha evolutiva**.
* **Decisões complementares:** Auditoria por webhooks ou ajustes de confiabilidade em mensageria.
* **Efeito:** Transforma ADRs isoladas em **memória arquitetural navegável**.

### 9. Parte prática: como o fluxo de geração funciona
* **Passos:** Executar o comando → ler as Potential ADRs priorizadas → disparar agentes por candidato → produzir arquivos formais na pasta de saída.
* **Numeração provisória:** O template pode usar `XXX` enquanto a ordem definitiva do acervo não é consolidada.
* **Revisão humana:** Verifica contexto, datas, relações, trade-offs e campos `Needs Input`.
* **Só então:** O documento deixa de ser draft automatizado e vira **ADR confiável**.

### 10. Leitura crítica dos resultados gerados
* **Projeto pequeno, sem Git:** A IA monta contexto, opções, prós, contras e referências, mas o resultado é mais **raso**.
* **Repositório com histórico:** A qualidade sobe — recupera datas, decisões relacionadas e sinais de evolução ao longo dos anos.
* **No RabbitMQ:** A formalização não para na adoção inicial; registra decisões posteriores (ex: confirmações para aumentar confiabilidade).
* **O limite permanece:** Perguntas como "por que checkout com e-mail corporativo?" ou "qual restrição motivou autenticação básica em 2013?" continuam exigindo **complemento humano**.

## Aula 12: Linkando e relacionando ADRs

Esta aula apresenta o **ADR Linker**: a etapa que transforma ADRs isoladas em um **grafo histórico navegável** de decisões. Ele analisa o acervo (mapeamento, Potential ADRs, ADRs formais) para inferir vínculos — `dependsOn`, `relatesTo`, `supersedes`, substituição parcial — consolidando as etapas anteriores em vez de substituí-las. O resultado é **memória arquitetural navegável**: entrar em uma ADR e alcançar antecedentes, dependências e desdobramentos — sempre com **revisão humana** como fechamento.

---

### 1. ADR Linker
* **De isoladas a conectadas:** Transforma ADRs soltas em um acervo conectado.
* **Mais que listar:** Analisa o conjunto de ADRs, o mapeamento e os artefatos gerados para inferir vínculos.
* **Estrutura navegável:** Mostra como uma decisão depende, complementa ou substitui outra.
* **Reduz o risco:** De tratar cada ADR como registro solto e sem contexto histórico.

### 2. Como a linkagem automatizada funciona
* **Parte do que já existe:** Mapeamento, Potential ADRs e ADRs formais.
* **O que identifica:** `dependsOn`, `relatesTo`, `supersedes`, substituição parcial e estado atual — usando sinais já levantados.
* **Depende da base:** A qualidade da linkagem segue a qualidade das evidências acumuladas — **consolida**, não substitui.
* **Base boa:** Permite reconstruir conexões que não aparecem em um único documento.

### 3. Navegação entre ADRs como grafo histórico
* **De pasta a grafo:** Cada ADR vira um **nó** conectado a decisões anteriores e posteriores.
* **Navegar a evolução:** Sem depender da memória oral do time.
* **Exemplo (autenticação):** A decisão de 2014 aparece como base para escolhas posteriores — JWT para API em 2021, integrações com Google e GitHub.
* **Leitura encadeada:** Mostra não só o que foi decidido, mas **como uma escolha abriu caminho** para outras.

### 4. Leitura temporal do racional arquitetural
* **Sequência, não documentos estáticos:** Conectadas por tempo e relação, a IA interpreta uma **trilha** de decisões.
* **Melhora recuperação de contexto:** Associa motivação, consequência e continuidade ao longo dos anos.
* **Em legados:** A timeline reduz a perda de racional quando o código permanece mas o motivo some.
* **Ganho não é só histórico:** Influencia a qualidade das próximas sugestões e análises.

### 5. Papel das Potential ADRs e do histórico na linkagem
* **Não nasce do nada:** Depende dos indícios capturados antes — Potential ADRs e histórico do repositório.
* **O que habilita boas conexões:** Datas, evidências, perguntas em aberto e sinais de evolução.
* **Por isso o caso auth funciona:** Decisão inicial + pontos de `Needs Input` + introdução de JWT formam uma trilha coerente.
* **Sem preparo:** A automação gera relações **fracas ou arbitrárias**.

### 6. Valor prático para times e para IA
* **Sem links escala mal:** Os documentos crescem mais rápido que a capacidade humana de lembrar conexões.
* **Para pessoas:** Entrar em uma ADR e navegar para antecedentes, dependências e desdobramentos sem reconstruir tudo.
* **Para a IA:** O contexto vira **rede semântica** em vez de arquivos independentes — mais precisão.
* **Efeito:** Menos reinvenção documental e mais capacidade de entender **por que** o sistema chegou ao estado atual.

### 7. Exemplo de navegação em acervo pequeno
* **Vale mesmo sem Git completo:** Se há ADRs suficientes para inferir relações.
* **Exemplo:** Uma `DR01` dependente de outra decisão e relacionada a uma terceira já cria um caminho de navegação.
* **Organiza em sequência lógica:** Estratégias e middleware, sem ler tudo do zero.
* **Sem data:** Reduz a precisão histórica, mas não elimina o **benefício estrutural** da rede.

### 8. Limites e revisão humana
* **Ponto de partida, não verdade final:** Baseada em código, histórico e inferência, precisa de revisão.
* **O que revisar:** Se as relações fazem sentido **arquitetural**, não apenas textual.
* **Ganho real:** Evitar começar do zero e revelar decisões, trade-offs e consequências que já existiam, mas dispersos.
* **Custo-benefício:** Revisar um grafo inicial é muito mais barato que reconstruir manualmente anos de arquitetura.

## Aula 13: Considerações finais

Esta aula fecha o módulo consolidando o ADR como **memória arquitetural operacional** e defendendo a **integração ao fluxo de features** (documentar junto com a evolução, não em recuperação tardia). Reforça o **prompt como camada de controle**, os **limites realistas** da automação (a revisão humana valida o racional), o **convite à adaptação organizacional** e a **melhoria contínua** — nenhum workflow de ADR com IA nasce pronto.

---

### 1. ADR como memória arquitetural operacional
* **Preserva o racional:** E torna a timeline arquitetural legível ao longo do tempo.
* **Ganho estratégico:** Quando sustenta **entendimento compartilhado** de por que o sistema evoluiu assim, não só um registro isolado.
* **Reduz perda de contexto:** Entre pessoas, times e ciclos de mudança.
* **Vira ativo:** Sobretudo em ambientes com alta rotatividade ou múltiplos stakeholders.

### 2. IA integrada ao fluxo de criação de features
* **Não é esporádico:** O útil é integrar a criação de ADRs ao **workflow normal** de desenvolvimento.
* **Disparo pelo pipeline:** Quando uma feature introduz decisão estrutural, o processo aciona análise, rascunho e revisão — sem depender só da disciplina individual.
* **Continuidade:** A documentação **nasce junto** com a evolução do sistema.
* **Efeito:** ADR vira prática recorrente, não esforço de recuperação tardia.

### 3. Prompt como linguagem de programação contextual
* **Mecanismo de controle:** Deixa de ser instrução informal e passa a governar o comportamento do sistema.
* **O que define:** Escopo, formato, critérios de evidência, estilo de saída e limites de inferência.
* **"Nova linguagem":** Parte da lógica migra da implementação para a **especificação intencional** do que o agente deve fazer.
* **O trabalho muda de forma:** Exige precisão editorial e técnica, não desaparece.

### 4. Limites realistas da automação
* **Não é documentação perfeita:** Continua trabalhoso e depende de contexto suficiente.
* **Sofre com diferenças:** De maturidade entre codebases, times e acervos.
* **Postura operacional:** Usar a IA como **ponto de partida confiável** para acelerar, sem delegar a ela a validação final do racional.
* **Revisão humana:** É o que transforma draft em **memória técnica confiável**.

### 5. Convite à adaptação organizacional
* **Começa trazendo contexto para dentro:** Em vez de esperar uma solução universal pronta.
* **O que pode significar:** Alimentar a IA com documentos internos, conectar ao fluxo de feature, envolver liderança técnica e ajustar o nível de formalização.
* **Não copiar modelo fechado:** Adaptar o workflow ao ambiente real (consultoria, produto ou plataforma).
* **Utilidade cresce:** Quando o processo conversa com a **cultura e as restrições** da organização.

### 6. Documentação como ativo de comunicação e produtividade
* **Continua sendo uma dor:** Exige esforço contínuo — mas o valor aumenta quando melhora comunicação, qualidade e velocidade.
* **Evita reinterpretação:** Informação arquitetural bem registrada reduz o custo de reentender decisões antigas.
* **Para todos os papéis:** Devs, tech leads e diretores ganham menos dependência de memória informal e mais previsibilidade.
* **Acessível à IA:** O ganho se estende à recuperação de contexto e ao suporte à decisão.

### 7. Revisão e melhoria contínua
* **Nenhum workflow nasce pronto:** É um processo **iterativo**.
* **O ciclo:** Começar imperfeito → observar onde a geração falha → ajustar prompts → melhorar fontes de contexto → refinar critérios.
* **Sustentabilidade:** Esse ciclo é o que mantém a prática viável no longo prazo.
* **Maturidade:** Não vem de acertar tudo no início, mas de **melhorar continuamente** sem abandonar a governança.
