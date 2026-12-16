# Módulo 3 - Desenvolvimento paralelo com SDD

## Sumário

- [Aula 1: Integração entre features](#aula-1-integração-entre-features)

- [Aula 2: Regra de ouro em integrações entre features](#aula-2-regra-de-ouro-em-integrações-entre-features)

- [Aula 3: Gerando features em batch com subagentes](#aula-3-gerando-features-em-batch-com-subagentes)

- [Aula 4: Arquitetura do orquestrador para economia de tokens](#aula-4-arquitetura-do-orquestrador-para-economia-de-tokens)

- [Aula 5: Desafios do desenvolvimento paralelo](#aula-5-desafios-do-desenvolvimento-paralelo)

- [Aula 6: Guidance mínima no CLAUDE.md](#aula-6-guidance-mínima-no-claudemd)

- [Aula 7: Skill de implementação](#aula-7-skill-de-implementação)

- [Aula 8: Entendendo o prompt da Skill](#aula-8-entendendo-o-prompt-da-skill)

- [Aula 9: Executando agentes em paralelo](#aula-9-executando-agentes-em-paralelo)

- [Aula 10: Background processing finalizado](#aula-10-background-processing-finalizado)

- [Aula 11: Video library implementada](#aula-11-video-library-implementada)

- [Aula 12: Resolução de conflitos](#aula-12-resolução-de-conflitos)

- [Aula 13: Finalizando wave 3](#aula-13-finalizando-wave-3)

- [Aula 14: Considerações finais](#aula-14-considerações-finais)


## Aula 1: Integração entre features

O **paralelismo** só funciona quando as relações entre features estão modeladas. Esta aula mostra como declarar o que cada feature **consome** e **provê** gera um **grafo de dependências** verificável, que define a ordem de execução e o que pode avançar junto. Também trata dos **critérios de aceitação** por feature e de **cross-feature integration**, que tendem a evoluir para um **contrato entre agentes**.

---

### 1. Features como hub de derivação
* **Papel central no PRD:** A seção de features funciona como um hub a partir do qual outras áreas são derivadas.
* **Cadeia de derivação:** Problemas e oportunidades definidos no input viram features, que passam a sustentar User Stories, escopo e artefatos de planejamento.
* **Origem do paralelismo:** Ele não nasce de uma lista solta de tarefas, mas de uma estrutura em que cada feature já explicita o que faz e como se relaciona com as demais.

### 2. Paralelismo depende de dependências explícitas
* **Bloqueios claros:** Desenvolvimento paralelo só funciona quando se sabe quais features bloqueiam quais.
* **Waves:** Quando uma feature bloqueante fica pronta, outras podem ser executadas em paralelo com menor risco de retrabalho.
* **Sem mágica:** O ganho de velocidade vem de modelar corretamente as dependências para saber o que pode avançar junto e o que ainda precisa esperar.

### 3. Consumo e provisão como base da árvore de dependências
* **Duas perguntas:** A dependência entre features pode ser derivada do que uma feature **consome** e do que ela **provê**.
* **Ligação objetiva:** Ela se forma quando uma feature declara que precisa de artefatos, dados ou comportamentos produzidos por outra.
* **Mais consistente que a decomposição funcional:** A relação deixa de ser implícita e passa a ser verificável.

### 4. Grafo de dependências e visualização da paralelização
* **Duas leituras:** A seção de dependências do PRD vira um grafo que mostra tanto a prioridade de execução quanto as oportunidades de paralelização.
* **Diagrama Mermaid:** Não serve apenas como documentação visual; ele externaliza quais features destravam outras.
* **Ganho prático:** A visualização ajuda a decidir a ordem de implementação e reduz a chance de equipes ou agentes trabalharem em partes incompatíveis.

### 5. Exemplo de integração entre features
* **`AI Summary Display`:** Consome saídas produzidas por outras features, como `Summary Overview` e tópicos em bullet points da Feature 7.
* **Consumo de várias origens:** Uma feature pode consumir da Feature 3 o `path` do arquivo para playback e da Feature 7 a transcrição segmentada com timestamps iniciais.
* **Provisão da mesma feature:** Ao mesmo tempo, ela provê a renderização da transcrição e os controles de navegação por trecho do vídeo.
* **Posição na cadeia:** Uma feature não é apenas uma tela ou endpoint isolado; ela ocupa uma posição na cadeia de produção e consumo do sistema.

### 6. Falhas típicas sem ligação entre features
* **Features que não se conversam:** É o que tendem a gerar sistemas e frameworks de SDD sem ligações explícitas.
* **Efeito prático:** Código morto, duplicação de implementação e retrabalho.
* **Causa:** Uma feature refaz algo que outra já entregava, porque essa informação não estava modelada.
* **Solução:** Declarar consumo e provisão transforma integração em parte do design, e não em ajuste tardio.

### 7. Critérios de aceitação por feature
* **Função primária:** Dizer quando uma feature está funcionando por si só.
* **Checklist própria:** Cada feature deve ter a sua, com o comportamento esperado e o que precisa estar pronto para ela ser considerada concluída.
* **Além da documentação:** A checklist passa a orientar implementação e validação.

### 8. Cross-feature integration como critério de aceitação
* **Critérios adicionais:** Além dos critérios por feature, é necessário definir critérios de aceitação de `cross-feature integration`.
* **O que verificam:** Se tudo o que uma feature consome da outra está realmente integrado e operando em conjunto.
* **Cenário evitado:** Login, upload, transcrição e exibição existem individualmente, mas o sistema como um todo não se conecta.

### 9. Exemplos de critérios de integração
* **Upload e biblioteca:** Verificar se `video metadata` e `thumbnail` providos no upload renderizam corretamente na `Library Grid`, incluindo título e descrição.
* **Upload e pipeline:** Validar se o vídeo produzido pelo `Upload 3` é automaticamente capturado pela `Pipeline 7`.
* **O que está em teste:** Não apenas componentes isolados, mas a coerência do fluxo entre features dependentes.

### 10. Checklist como contrato entre agentes
* **Evolução natural:** A checklist de critérios de aceitação tende a virar um contrato entre agentes com funções diferentes.
* **Em Harness Engineering:** Ela se torna a interface entre o agente que **escreve** o código e o agente que **avalia** o código.
* **Valor do contrato:** Torna explícito o que deve ser entregue e o que será verificado, especialmente quando o contexto precisa ser dividido em sessões com limite de tokens.

## Aula 2: Regra de ouro em integrações entre features

Uma integração entre features é um **contrato explícito** entre quem **provê** e quem **consome** dados. Da direção do consumo nasce o **grafo de dependências**, e de cada consumo nasce um **teste de integração**, que pode assumir a forma de **teste E2E**. A **regra de ouro**: toda feature que consome algo precisa de um teste garantindo que ela chega ao destino final esperado da integração.

---

### 1. Contrato entre features
* **Provedor e consumidor:** A integração pode ser tratada como um contrato explícito entre quem provê dados e quem consome esses dados.
* **Exemplo:** `Video Upload Feature` expõe artefatos como `file path` e metadados, e `Background Processing Feature` depende exatamente dessas saídas para continuar o fluxo.
* **Por que importa:** A integração deixa de ser implícita e passa a ser verificável no desenho do sistema.
* **Clareza da dependência:** Quando a relação de `provides` e `consumes` está clara, a dependência entre features também fica clara.

### 2. Grafo de dependências a partir de provides e consumes
* **Direção do consumo:** É dela que nasce o grafo de dependências entre features.
* **Exemplo:** Se `Background Processing` consome dados produzidos por `Video Upload`, então `Processing has a dependency on Video Upload`.
* **Sem ambiguidade arquitetural:** A dependência não é inferida por proximidade funcional, mas pelo fluxo real de informação.
* **Em termos práticos:** Quem consome precisa conhecer e alcançar o contrato exposto por quem provê.

### 3. Teste de integração derivado do consumo
* **Um teste por consumo:** Cada relação de consumo deve gerar um teste de integração entre features.
* **De saída declarada a condição verificável:** No caso do `file path` produzido no upload, a feature consumidora precisa demonstrar que recebe esse dado e consegue usá-lo no fluxo seguinte.
* **Alcance do teste:** Ele não valida apenas componentes isolados; valida que o contrato atravessa corretamente a fronteira entre duas features.

### 4. Critério de aceitação como teste E2E
* **Quando usar:** O critério de aceitação pode assumir a forma de um teste E2E quando o consumo representa uma etapa relevante do fluxo.
* **Exemplo:** `The Video Uploaded Actually Reaches the Processing Pipeline` verifica que o vídeo enviado realmente chega à pipeline de processamento.
* **Confirmação do handoff:** O teste comprova a passagem efetiva de responsabilidade e dados de uma feature para a outra.
* **Risco sem a verificação:** A integração pode parecer correta no desenho e falhar no comportamento real.

### 5. Regra de ouro para integrações
* **A regra:** Toda feature que consome algo precisa de um teste garantindo que ela chega ao destino final esperado dessa integração.
* **Provar, não só declarar:** O foco não está apenas em registrar a dependência no PRD, no documento ou no framework, mas em provar que a comunicação acontece de ponta a ponta.
* **Ganho:** Reduz a chance de duas partes aparentemente compatíveis não se encaixarem na implementação.
* **Proteção mínima:** Em desenvolvimento paralelo, a regra protege contra contratos quebrados entre equipes ou módulos.

## Aula 3: Gerando features em batch com subagentes

O **Batch Mode** troca a entrevista interativa por feature pela geração de várias especificações em lote. Um **orquestrador** dispara **subagentes** com janelas de contexto independentes, consulta o **PRD** e o **Codebase State** e só avança no que o **grafo de dependências** já liberou. A supervisão humana continua existindo, mas passa a acontecer sobre um **plano agregado**.

---

### 1. Batch Mode para gerar especificações em paralelo
* **O que muda:** A geração de especificações deixa de ser uma entrevista interativa por feature e passa a executar em lote.
* **Aceite automático:** As recomendações feitas pelo agente durante a entrevista são aceitas por padrão, o que elimina a negociação manual a cada decisão.
* **Ganho principal:** Velocidade; com um único comando, várias features podem ter suas especificações produzidas ao mesmo tempo.
* **Cuidado:** O resultado ainda pode exigir revisão posterior antes de uso em produção.

### 2. Orquestrador e subagentes
* **Orquestrador:** É o agente principal, que dispara os subagentes, coordena o conjunto e consolida o andamento.
* **Subagentes:** Cada um é independente e gera a especificação de uma feature específica, como a 01, a 02 ou a 03.
* **Menos acoplamento:** A divisão permite que o trabalho avance simultaneamente.
* **Isolamento:** Em vez de um único agente carregar todas as decisões no mesmo fluxo, cada unidade trabalha isoladamente e só reporta o resultado ao agente principal.

### 3. Janelas de contexto separadas e consumo de tokens
* **Isolamento por agente:** O orquestrador mantém a própria janela de contexto, e cada subagente opera com outra, sem misturar o histórico das demais execuções.
* **Ganho:** Diminui a chance de compactação prematura de contexto e torna mais viável processar várias especificações sem estourar limites de tokens.
* **Suficiente para a tarefa:** A separação tende a bastar mesmo quando o codebase e o PRD já têm volume considerável.

### 4. Dependências como pré-condição da geração
* **Além da implementação:** O grafo de dependências também restringe o que pode ser especificado em batch.
* **Quando bloquear:** A geração deve ser bloqueada se a feature depende de outra que ainda não foi desenvolvida ou não tem base suficiente no projeto.
* **Razão:** A especificação precisa se apoiar em contratos, estruturas e contexto já existentes; sem essa fundação, o agente não tem referência confiável para derivar a feature dependente.

### 5. Geração por lista de features ou por wave
* **Por lista:** Informa-se explicitamente um conjunto de features, como 1, 2 e 3.
* **Por wave:** O sistema consulta o PRD, identifica quais features pertencem àquele agrupamento e dispara a geração para todas elas.
* **Vantagem da wave:** Reduz comando manual e preserva o alinhamento com o planejamento já definido no documento.
* **Unidade operacional:** Na prática, a wave vira a unidade de paralelização.

### 6. Uso do PRD e do Codebase State
* **PRD:** Fornece a lista de features a gerar.
* **Codebase State:** Informa o que já está implementado e quais dependências estão satisfeitas.
* **Plano de execução:** Antes de iniciar o processamento, o sistema consolida esse estado e indica se a fundação necessária já existe.
* **Exemplo:** A wave 3 contém as features 4, 7 e 12, e a execução só prossegue porque a fase anterior já foi concluída.
* **O que evita:** Especificações desconectadas da realidade atual do projeto.

### 7. Relatório de pré-execução e confirmação
* **Conteúdo:** Fundação disponível, features já implementadas, dependências satisfeitas e plano consolidado da rodada.
* **Checkpoint operacional:** Antes de disparar os subagentes, o relatório confirma que a wave pode ser processada, quantos agentes serão usados e onde os artefatos serão gerados.
* **Confirmação humana:** Continua existindo, mas sobre um plano agregado, não sobre cada microdecisão da entrevista.
* **Efeito:** Reduz atrito sem remover completamente a supervisão.

### 8. Exemplo encadeado no domínio de vídeo
* **Encadeamento:** Autenticação e upload alimentam o background processing, que por sua vez habilita player, sumarização, transcrição e busca sobre transcrições.
* **Por que respeitar dependências:** Uma feature posterior só faz sentido quando as anteriores já definiram a base técnica e funcional.
* **Uso pela wave:** Ao gerar uma wave, o sistema usa exatamente esse encadeamento para decidir o que pode avançar em paralelo.
* **Significado de paralelizar:** Não é executar qualquer coisa ao mesmo tempo, e sim executar em conjunto apenas o que já está liberado pela estrutura do projeto.

## Aula 4: Arquitetura do orquestrador para economia de tokens

Quando cada subagente explora o codebase por conta própria, o sistema paga várias vezes pelo **mesmo resultado**. A arquitetura proposta é **explorar uma vez, persistir o resultado em arquivo** (como `research.md`) e fazer os subagentes lerem esse artefato. Economizar tokens com segurança depende mais de **arquitetura de estado compartilhado** do que de prompts isolados.

---

### 1. Exploração redundante e desperdício de tokens
* **Trabalho repetido:** Quando cada subagente recebe a instrução de explorar o codebase antes de executar sua própria feature, o sistema refaz o mesmo trabalho várias vezes.
* **Custo:** Se três subagentes fazem a mesma exploração inicial e chegam ao mesmo resultado, o custo de tokens triplica sem ganho real de informação.
* **Onde está o problema:** Não na execução paralela em si, mas no desenho da orquestração que duplica etapas comuns.

### 2. Centralizar a exploração no orquestrador
* **Quem explora:** A exploração inicial passa para o agente orquestrador, ou para um agente explorador dedicado, e o resultado é reutilizado nos subagentes.
* **Ideia central:** Explorar uma vez e usar muitas vezes.
* **Ganho:** Elimina a repetição da etapa mais cara do fluxo quando várias features dependem do mesmo entendimento inicial do codebase.

### 3. Limite da transferência por contexto
* **Problema restante:** Centralizar a exploração não resolve tudo quando o resultado fica apenas na janela de contexto do agente que explorou.
* **Perda na passagem:** O conhecimento fino pode não ser repassado integralmente, porque o envio posterior tende a virar um resumo ou uma reformulação parcial.
* **Consequência:** Economiza-se token na exploração, mas perde-se fidelidade informacional na transição entre agentes.

### 4. Arquivo como interface de compartilhamento
* **Arranjo mais robusto:** Persistir a exploração em um artefato explícito, como `research.md`, e instruir os subagentes a ler esse arquivo em vez de reexplorar o codebase.
* **Interface entre agentes:** O arquivo preserva o conteúdo completo da análise e evita depender da memória contextual de quem executou a exploração.
* **Resultado:** Um agente produz estado compartilhável e os demais consomem esse estado de forma determinística.

### 5. Compartilhamento de estado entre agentes
* **Contexto não é compartilhado por inteiro:** Agentes não compartilham automaticamente 100% de suas janelas de contexto.
* **Necessidade:** Sistemas multiagente precisam de um mecanismo externo de estado compartilhado.
* **Forma mais simples:** Um arquivo já implementa isso, com o mesmo princípio de frameworks e plataformas que mantêm estado comum entre subagentes.

### 6. Estado compartilhado como padrão arquitetural
* **Ferramentas com a mesma necessidade:** Claude Code com teammates, Google SDK e LangGraph permitem que múltiplos agentes avancem sobre um estado que pode ser lido e atualizado.
* **O que importa:** Não é a tecnologia específica, mas a decisão arquitetural de externalizar o conhecimento intermediário.
* **Quando persistir:** Sempre que vários agentes dependem da mesma base analítica; isso evita recomputação e reduz perda de contexto.

### 7. Economia de tokens sem perda de informação
* **Combinação correta:** Explorar uma vez, persistir o resultado e distribuir a leitura para os subagentes.
* **Custo menor:** O fluxo remove explorações redundantes.
* **Qualidade mantida:** Os agentes acessam a análise completa, não um resumo improvisado.
* **Princípio:** Economizar tokens de forma segura depende mais de arquitetura de estado do que de prompts isolados.

### 8. Autonomia arquitetural no uso de skills
* **Paralelismo não basta:** Executar comandos em paralelo não é suficiente quando o objetivo é construir workflows confiáveis para uso real.
* **Ganho relevante:** Entender por que a arquitetura foi montada de determinada forma, quais custos ela evita e quais limitações ela contorna.
* **O que isso permite:** Escolher frameworks com critério ou montar uma orquestração própria, ajustada ao contexto da equipe e da empresa.

## Aula 5: Desafios do desenvolvimento paralelo

Com dependências e contratos organizados, o problema passa a ser **operacional**: como vários agentes trabalham ao mesmo tempo sem se atrapalhar. A aula percorre os pontos de disputa (**portas, banco de dados, variáveis de ambiente e arquivos**), mostra o que o **Docker** resolve e onde ele para, e reforça que **SDD não é automação total**. A resposta prática combina **guidance mínimo**, parametrização por feature e **observabilidade** da execução.

---

### 1. Mudança de regime no desenvolvimento paralelo
* **Novo problema de engenharia:** Depois de organizar dependências e contratos entre features, surgem restrições operacionais do ambiente: portas, banco de dados, variáveis de ambiente e conflitos de arquivos.
* **Pergunta central:** Deixa de ser apenas "o que implementar" e passa a ser "como múltiplos agentes conseguem trabalhar ao mesmo tempo sem se atrapalhar".
* **Consequência:** O workflow deixa de ser linear e passa a exigir infraestrutura mínima de coordenação.

### 2. Infraestrutura mínima para agentes paralelos
* **Falhas elementares:** Trabalho paralelo sem preparação tende a falhar por causas básicas.
* **Contexto operacional necessário:** O agente precisa saber quais portas usar, qual banco instanciar, quais variáveis de ambiente estão disponíveis e quais restrições do ambiente local respeitar.
* **Sem isso:** Cada execução passa a disputar os mesmos recursos da máquina hospedeira.
* **Parte do sistema:** Em SDD, essa preparação integra o sistema de trabalho e não é um detalhe periférico.

### 3. Conflito de portas no ambiente local
* **Gargalo imediato:** Aparece quando múltiplas features precisam subir aplicação, banco e testes end-to-end na mesma máquina.
* **Exemplo:** Um `Postgres` em `5432` e um app em `3000` funcionam bem isoladamente, mas não escalam quando execuções simultâneas tentam reutilizar os mesmos endpoints locais.
* **Antes do merge:** O problema já bloqueia build, teste e navegação manual.
* **Exigência:** Paralelismo real pede estratégia explícita de alocação ou isolamento de portas.

### 4. Variáveis de ambiente e handoff de segredos
* **Credenciais e configuração:** São necessárias em features com integrações externas, como uma chave da OpenAI para transcrição de vídeos.
* **Existir não basta:** É preciso decidir como o agente vai receber a variável sem depender de intervenção manual ambígua.
* **Formas de handoff:** Variáveis do host, arquivos de configuração ou convenções do ambiente, desde que o mecanismo seja previsível.
* **Risco:** Se o agente não sabe de onde vem a configuração, ele falha antes de chegar à lógica da feature.

### 5. Parametrização de execução por feature
* **Parâmetros próprios:** Cada execução paralela precisa de portas, nome de banco, configuração de ambiente e regras de inicialização.
* **O que evita:** Que duas implementações assumam, implicitamente, o mesmo espaço operacional.
* **Menos comportamento acidental:** Decisões de infraestrutura viram entrada explícita do processo.
* **Ambiente declarativo:** Em vez de depender de suposições do agente, o ambiente declara como cada feature deve subir e testar.

### 6. Conflitos de arquivos e merges inevitáveis
* **Tempos diferentes não eliminam colisões:** A primeira feature que termina pode integrar sem atrito, mas as seguintes tendem a encontrar arquivos já alterados e merges mais difíceis.
* **Problema estrutural:** Não é excepcional; faz parte do desenvolvimento paralelo.
* **Como tratar:** Conflito é custo esperado, não acidente raro, e precisa de estratégia de revisão e integração.

### 7. SDD não é automação total
* **Sem autonomia completa:** Não basta disparar um comando e esperar features prontas e integradas.
* **Software muda no caminho:** Precisa de revisão, sofre desvios durante a implementação e pode exigir mudança de decisão mesmo com PRD previamente definido.
* **Papel do agente:** Acelerar a execução dentro de um ecossistema controlado, não substituir o julgamento técnico contínuo.
* **Supervisão:** Quanto mais paralelo o processo, mais importante ela fica.

### 8. Harness built-in e comportamento do agente
* **Não resolve sozinho:** O ambiente pode oferecer um harness built-in, como no Claude Code, mas isso não basta para a operação paralela.
* **Parte decisiva:** O comportamento induzido no agente: quais instruções ele segue, como relata resultados e quais limites operacionais respeita.
* **Caminho prático:** Em vez de customizar toda a plataforma, definir guidance mínimo no `CLAUDE.md` e em skills específicas.
* **Efeito:** Mantém o foco na especificação, mas reduz ambiguidade na execução.

### 9. Docker como mecanismo de isolamento
* **Isolamento por container:** Docker isola processos, dependências e serviços, o que reduz boa parte do atrito.
* **Na prática:** Evita que o `Postgres` de uma feature interfira no de outra e permite normalizar ambientes com stacks diferentes, como versões distintas de Node, Python ou Go.
* **Ganho principal:** Não é conveniência, e sim previsibilidade operacional.
* **Independência:** Em desenvolvimento paralelo, isolamento preserva a independência entre execuções simultâneas.

### 10. Limites do isolamento com containers
* **Onde falha:** Containers não eliminam todos os problemas, especialmente com teste visual ou acesso manual pelo host.
* **Mapeamento de portas:** Se várias aplicações expõem internamente a porta `3000`, ainda é preciso mapeá-las para o computador local, que não pode reutilizar a mesma porta externa de forma ingênua.
* **Borda com o host:** A fronteira entre container e máquina hospedeira continua exigindo coordenação.
* **Ponto fraco:** Esse detalhe costuma virar o calcanhar de Aquiles do fluxo.

### 11. Estratégia dependente do ecossistema
* **Sem fórmula única:** Monorepo, múltiplos repositórios, front-end e back-end separados ou dezenas de microserviços em um teste end-to-end mudam completamente a natureza do problema.
* **O que permanece constante:** A necessidade de **awareness**: entender que o ambiente impõe restrições próprias e que o agente precisa sobreviver dentro delas.
* **Origem da solução:** Ela nasce da topologia do sistema, não de uma receita universal.

### 12. Guidance mínimo e observabilidade da execução
* **Complemento à especificação:** Uma forma prática de reduzir incerteza é somar guidance operacional e exigir um relatório de execução do agente.
* **Para que serve o relatório:** Identificar o que deu certo, o que falhou e em que ponto o ambiente interferiu no desenvolvimento da feature.
* **Sem microgerenciar:** A ideia não é controlar cada passo, mas tornar o processo observável o suficiente para corrigir desvios.
* **Peso em paralelo:** Visibilidade operacional vale tanto quanto capacidade de geração.

## Aula 6: Guidance mínima no CLAUDE.md

Um `CLAUDE.md` **mínimo** não descreve todo o processo: ele antecipa apenas o que tende a quebrar quando várias features rodam em paralelo. A aula define convenções para **portas**, **banco por feature**, `.env.local`, `launch.json` e **testes E2E**, além de limites claros para **remoção de dados**. As instruções ficam **manuais e explícitas** agora, para deixar claro quais invariantes podem ser automatizados depois.

---

### 1. Guidance mínima para paralelismo
* **Escopo enxuto:** Um `CLAUDE.md` mínimo antecipa apenas os pontos que tendem a quebrar quando várias features rodam em paralelo.
* **Objetivo:** Reduzir ambiguidade operacional em recursos compartilhados, como portas, banco de dados, variáveis de ambiente e execução de testes.
* **Restrições suficientes:** Em vez de maximizar detalhamento, a guidance define o necessário para o agente trabalhar com segurança.

### 2. Reserva de portas para branches e ambiente principal
* **Porta `3000`:** Pode ser reservada para a aplicação executada a partir do `main`, tratada como referência do estado principal.
* **Porta `3001` em diante:** É a faixa usada pelas features, o que evita colisão entre instâncias locais do Next.js.
* **Convenção arbitrária, mas útil:** Transforma um conflito frequente em uma regra simples e previsível.

### 3. Reutilização do Postgres compartilhado
* **Porta única:** O Postgres pode continuar centralizado na `5432`, mesmo com múltiplas features em desenvolvimento.
* **Onde fica o isolamento:** Não na porta, e sim no banco criado para cada contexto.
* **Reuso do container:** O agente aproveita o container já em execução e só inicializa o `docker-compose.yml` quando o serviço ainda não estiver disponível.
* **Vantagem:** Evita multiplicar containers sem abrir mão da separação lógica entre os trabalhos paralelos.

### 4. Banco de dados por feature
* **Banco dedicado:** O isolamento real acontece ao criar um banco para cada feature, com nome padronizado como `VideoMaxCloud-<slug>`.
* **O que impede:** Que migrações de uma feature alterem o estado persistido de outra, reduzindo interferência cruzada durante implementação e teste.
* **Consequência prática:** O agente só pode aplicar migrações no banco que ele próprio criou para aquela sessão.

### 5. Restrição de remoção de dados
* **Regra explícita:** Só podem ser removidos databases e schemas criados pela própria sessão, identificados pelo prefixo acordado.
* **O que protege:** Os bancos já existentes do usuário, evitando que uma automação destrutiva ultrapasse o escopo da feature atual.
* **Segurança operacional:** Em ambientes compartilhados localmente, essa limitação é mais do que uma convenção de organização.

### 6. Sincronização do `.env.local`
* **Ponto de acoplamento:** O `.env.local` liga a instância da feature à sua infraestrutura local.
* **Procedimento:** Copiar o `.env.example` antes de iniciar o ambiente e ajustar porta, nome do banco e URL do banco.
* **Garantia:** A execução usa os recursos isolados definidos para aquela feature.
* **Sem sincronização:** A convenção de portas e bancos existe no documento, mas não se materializa na execução.

### 7. `launch.json` alinhado ao ambiente local
* **Mesma porta:** Quando o fluxo usa Claude Desktop, o `launch.json` em `.claude` precisa repetir a porta configurada no `.env.local`, porque o preview depende dessa consistência.
* **Não commitar:** O arquivo representa configuração operacional local e já está coberto pelo `.gitignore`.
* **Regra específica:** Fora desse ambiente, ela perde relevância e não precisa contaminar o restante da configuração.

### 8. Skills como guidance complementar
* **`next.js.bestpractice`:** Essa skill concentra guidance técnica que não precisa ser duplicada no arquivo principal.
* **Por que delegar:** O ecossistema do Next evolui rapidamente (no caso citado, com referências ao Next 16 e ao uso de `progressive disclosure`), então faz sentido deixar boas práticas mutáveis em uma skill especializada.
* **Ganho:** Reduz contradições entre instruções locais e convenções atualizadas do framework.

### 9. Critério para obrigar testes E2E
* **Quando é E2E de front-end:** Sempre que o critério de aceitação exigir navegação, interação com DOM, formulários, clique, submit ou qualquer comportamento visual.
* **Por que a regra existe:** Um agente pode "concluir" uma feature sem sequer subir o servidor, validando apenas código estático ou testes insuficientes.
* **Efeito:** Vincular esse tipo de aceitação à navegação real força o uso do ambiente executável.

### 10. Execução de E2E com fallback operacional
* **Primeira opção:** Se o preview baseado em `launch.json` estiver disponível, ele pode ser usado para rodar os testes no ambiente integrado ao Claude Desktop.
* **Fallback:** Quando o preview não estiver acessível ou falhar, carregar a skill do Playwright CLI e executar em `headless mode`, no qual o browser roda sem interface gráfica.
* **O que importa:** Não é a ferramenta visual em si, mas garantir que a interação automatizada com a aplicação realmente aconteça.

### 11. Pré-condições de teste e fixture de vídeo
* **Três pré-condições:** Banco existente, migrações aplicadas e servidor ativo na porta correta.
* **Fixture de vídeo:** Um arquivo de exemplo como `sample/videoteste.mkv` é usado em upload, simulação e fluxos que dependem de mídia real.
* **Sem as pré-condições:** O teste falha por setup incorreto, e não por defeito da feature.

### 12. Reexecução de testes após merge e conflito
* **Rodar de novo:** Ao resolver merge ou conflito, os testes afetados pela área alterada precisam ser executados novamente.
* **Motivo:** A resolução pode quebrar comportamento previamente válido, e os contratos entre features precisam ser validados após mudanças concorrentes.
* **Com front-end envolvido:** Se o conflito impactar um critério com interação de front-end, a revalidação deve incluir E2E antes de encerrar o trabalho.

### 13. Manual agora, automação depois
* **Automação possível:** Grande parte das instruções poderia ser condensada em scripts de inicialização, como um comando `init` que prepara ambiente, banco e configuração automaticamente.
* **Escolha atual:** Manter a guidance explícita para tornar visíveis as decisões operacionais do desenvolvimento paralelo com SDD.
* **Troca:** O texto aumenta no curto prazo, mas fica claro quais invariantes podem ser automatizados depois com segurança.

## Aula 7: Skill de implementação

A skill `implement` **padroniza** a forma de pedir execução a agentes em paralelo, com **entradas obrigatórias**, **overrides opcionais** e uma sequência previsível: ler contexto, checar dependências, implementar, validar e relatar. O **Git** funciona como **memória operacional** por meio de commits por grupo de fases. No fim, o relatório registra **desvios** e separa **hard fail** de **soft fail**.

---

### 1. Padronização da skill de implementação
* **Forma estável de pedir execução:** É uma exigência do trabalho com agentes em paralelo.
* **O que a skill `implement` define:** Entradas obrigatórias e uma sequência operacional previsível.
* **Ganhos:** Reduz prompts improvisados, evita variações desnecessárias entre execuções e torna o comportamento do agente mais auditável.
* **Flexibilidade controlada:** Ela continua existindo, mas dentro de um formato definido.

### 2. Entradas obrigatórias e overrides opcionais
* **Mínimo necessário:** O ID da feature e o folder onde ela será executada.
* **Por que são obrigatórias:** Conectam a execução ao escopo correto e evitam que o agente implemente algo fora do contexto esperado.
* **Overrides opcionais:** Sobrescrevem o comportamento padrão em casos específicos, como pedir uma credencial durante a execução ou alterar a forma de testar uma feature.
* **Equilíbrio:** O comando não fica engessado e a consistência é mantida.

### 3. Leitura de contexto antes de implementar
* **O que localizar:** Antes de gerar código, o agente precisa encontrar `spec.md`, `plan.md` e `prd`.
* **O que interpretar:** O contexto do sistema e os overrides recebidos, que devem ser aplicados.
* **Objetivo:** Não é apenas "ler arquivos", mas transformar a especificação em instrução operacional e alinhar a implementação ao plano real daquela feature.
* **Sem essa preparação:** O agente tende a agir com contexto incompleto.

### 4. Preflight dependency check
* **O que verifica:** As dependências da feature em relação ao que já existe no projeto e às demais features ao redor.
* **Uso prático do grafo:** O conhecimento do grafo de dependências e das waves vira uma checagem antes de codificar.
* **Ganho:** Aumenta a awareness do agente sobre o ambiente e reduz o risco de implementar algo incompatível com o estado atual do sistema.

### 5. Loop de implementação e validação
* **Ciclo:** Implementar, validar e repetir se necessário.
* **Validação disponível:** Usa os mecanismos do ambiente, como linter, type check e testes, sem acoplar a skill a uma stack específica.
* **Reutilização:** A skill serve a projetos diferentes, desde que o ambiente exponha formas objetivas de verificação.
* **Condição de avanço:** O loop só segue quando a etapa atual produz um resultado validado.

### 6. Commits por grupo de fases
* **Regra:** Cada grupo de fases concluído no plano deve gerar um commit, seguindo o stage breakdown definido no planejamento.
* **Checkpoint operacional:** O commit deixa de ser apenas versionamento.
* **O que preserva:** O progresso bom quando uma etapa posterior degrada a implementação, além de melhorar a capacidade de rollback.
* **Mecanismo de segurança:** Em fluxos com agentes, granularidade lógica de commit não é detalhe de higiene.

### 7. Git como estado operacional do agente
* **Principal fonte de estado:** Neste ponto do workflow, o estado explícito da execução ainda não é mantido fora do repositório.
* **O que o Git mostra:** Histórico, descrição dos commits e diffs indicam o que já foi feito e o que mudou por último.
* **Retomada de contexto:** Como os modelos conseguem inspecionar essas alterações, commits frequentes ajudam o próprio agente entre iterações.
* **Memória operacional:** O repositório deixa de ser só armazenamento de código.

### 8. Verificação final e critérios de aceitação
* **O que rodar:** Depois da implementação, a suíte inteira de testes e a revalidação dos critérios de aceitação.
* **O que impede:** Que uma feature "aparentemente pronta" seja entregue sem confirmação global de integridade.
* **Condição de fechamento:** Pela lógica de cross-feature validation, a implementação só fecha quando o comportamento esperado continua verdadeiro no sistema como um todo.
* **Alcance:** Validar apenas a etapa local não é suficiente.

### 9. Relatório final e registro de desvios
* **Conteúdo:** O que foi concluído, o que não foi concluído e quais desvios ocorreram em relação à especificação.
* **O que é desvio:** A diferença entre o que foi pedido e a forma como a solução acabou sendo implementada, mesmo quando a feature funciona.
* **Por que registrar:** Pequenas divergências acumuladas degradam a arquitetura ao longo do tempo.
* **Sem registro:** A erosão arquitetural acontece de forma silenciosa.

### 10. Hard fail e soft fail
* **Hard fail:** A execução é bloqueada por ausência real de informação, acesso ou ferramenta, como falta de chave da OpenAI ou impossibilidade de conexão com um CRM.
* **Natureza do hard fail:** O agente não falha por incapacidade técnica de implementação, mas por impossibilidade objetiva do ambiente.
* **Soft fail:** A implementação avança, mas alguma parte do processo, como um modo específico de teste, não pôde ser concluída.
* **Por que distinguir:** Melhora o diagnóstico do resultado e evita tratar impedimento absoluto e limitação parcial como o mesmo problema.

## Aula 8: Entendendo o prompt da Skill

A aula abre o **prompt da skill de implementação** e explica o racional de cada parte: descoberta de inputs, leitura integral dos documentos, **exploração lazy**, **overrides**, **núcleo imutável**, **pre-flight**, execução incremental e verificação final. O prompt também define uma **taxonomia de falhas** (`hard fail`, `soft fail` e `pre-existing failure`) e uma política de continuidade. O equilíbrio buscado é dar **especificidade suficiente** sem limitar demais o modelo.

---

### 1. Resolução de inputs e descoberta de contexto
* **Primeira etapa do prompt:** Localizar `spec.plan.md`, identificar padrões de feature, descobrir a `feature ID` e encontrar referências de PRD em `docs` ou em arquivos apontados diretamente.
* **Por que existe:** Evita execução sem contexto mínimo e permite que o agente saiba exatamente qual feature implementar.
* **Sem especificação, aborta:** Seguir sem esse artefato compromete todo o restante do fluxo.

### 2. Leitura integral de plano, especificação e critérios de aceitação
* **Leitura completa:** O agente precisa ler por inteiro o arquivo de plano e o de especificação, em vez de inferir parcialmente o conteúdo.
* **Formas de critério no PRD:** Ele deve reconhecer seções nomeadas, siglas como `AC` e estruturas em checklist.
* **Por que a flexibilidade importa:** Documentos reais raramente seguem um único formato rígido, e a validação posterior depende de identificar corretamente esses critérios.

### 3. Critérios ausentes e uso de `soft fail`
* **Prosseguir com registro:** Quando o PRD não traz critérios de aceitação claros, a implementação ainda pode seguir, mas a ausência deve ser registrada como `soft fail`.
* **Separação:** Falta de completude documental é diferente de impossibilidade real de execução.
* **Resultado:** O agente continua produtivo sem mascarar que a validação ficou incompleta.

### 4. Exploração lazy da codebase
* **`lazy` e `on demand`:** O agente abre arquivos da `codebase` apenas quando a fase atual realmente precisa deles.
* **Ganho:** Reduz leitura desnecessária e ajuda a conter o consumo de tokens, preocupação já presente no trabalho com subagentes.
* **Limite:** Não garante eficiência perfeita, mas impõe uma disciplina operacional útil em prompts longos.

### 5. Overrides como camada de controle operacional
* **Função:** `Overrides` substituem comportamentos padrão sem reescrever a skill inteira.
* **Tentativas e autonomia:** Controlam o número máximo de tentativas antes de declarar `hard fail` e o modo `full autônomo` ou pausado por fase.
* **Validação e escopo:** Controlam também a obrigatoriedade de testes e `linter` e a seleção de fases específicas para implementação.
* **Prompt reutilizável:** O núcleo permanece estável, enquanto o operador ajusta a execução conforme o cenário.

### 6. Núcleo imutável e checklist rastreada pelo PRD
* **`Immutable Core`:** Concentra regras que não devem ser alteradas casualmente durante a execução, especialmente a checklist derivada do PRD.
* **Referência persistente:** A checklist permite saber o que foi implementado, validado, pulado ou desviado, retomando a lógica de contrato e critérios.
* **O que impede:** Que o agente perca o alvo original ao longo de múltiplas fases.

### 7. `Pre-flight` com verificação de dependências
* **`dependency check`:** Antes de implementar, a skill verifica o grafo de dependências da feature.
* **Quando abortar:** Imediatamente, se a feature depende de outra ainda não concluída, porque o estado atual do software não suporta aquela entrega.
* **Conexão com as waves:** O modelo de waves e dependências vira comportamento operacional do agente.

### 8. Execução incremental com `skip` por estado já concluído
* **Seguir o plano:** Na fase de execução, o agente segue o `plan.md` e pode dar `skip` em etapas já feitas ou já commitadas, usando o ID como referência.
* **Ganho:** Evita retrabalho e permite retomar execuções interrompidas sem reiniciar tudo do zero.
* **Sensível ao estado:** A implementação deixa de ser um fluxo linear cego e passa a considerar o estado atual do repositório.

### 9. Taxonomia de falhas: `hard fail`, `soft fail` e `pre-existing failure`
* **`Hard fail`:** Impede o trabalho de continuar, seja por ausência de dependência, impossibilidade real de executar uma etapa ou estouro do limite de tentativas.
* **`Soft fail`:** A implementação avança, mas a validação não consegue comprovar completamente o resultado; um exemplo é a indisponibilidade de uma `OpenAI API` necessária apenas para certos testes.
* **`Pre-existing failure`:** Identifica falhas já existentes no sistema e não causadas pelo código alterado, evitando atribuir regressões ao agente de forma incorreta.

### 10. Política de continuidade diante de limitações externas
* **Nem tudo interrompe:** Nem toda indisponibilidade externa deve parar a execução.
* **Como seguir:** Se faltar uma credencial ou serviço usado apenas em validações secundárias, a skill pode continuar a implementação e registrar o impacto como `soft fail` afetando testes.
* **Por que distinguir:** Separa bloqueios estruturais de limitações ambientais temporárias.

### 11. Estratégia de commit e cautela com `feature ID`
* **Padrão do repositório primeiro:** A convenção de commit deve tentar seguir o padrão dos últimos 10 commits.
* **Fallback:** Sem padrão detectável, o prompt pode incluir a `feature ID`, o que é uma decisão didática, não uma recomendação universal para produção.
* **Risco do acoplamento:** Ligar mensagens de commit, comentários ou rastreamento interno ao identificador do PRD pode gerar ruído e perda de significado para humanos, especialmente em projetos com múltiplas frentes paralelas.

### 12. Verificação final e relatório estruturado
* **Validação final:** Combina execução de suíte, navegação por componentes, rotas e `schemas`, `recheck` dos critérios de aceitação e um `smoke check` do ambiente em execução.
* **Objetivo:** Não é apenas saber se o código compila, mas detectar regressões e medir aderência à especificação e às integrações `cross-feature`.
* **Resultado no `final report`:** Status de conclusão, branch usada, critérios aprovados e regressões encontradas.
* **Ressalvas no `final report`:** Desvios adotados, problemas pré-existentes, instruções reaplicadas, itens ignorados e, se houver aborto, a razão exata.

### 13. Recap final, redundância útil e casos de borda
* **`Recap` de comportamento:** As últimas instruções do prompt cumprem esse papel porque modelos tendem a dar mais peso ao trecho final.
* **Regras a reforçar:** Nunca declarar sucesso com regressão e nunca pular verificações obrigatórias; a redundância é deliberada, não descuido.
* **`Edge cases` explícitos:** O fim do prompt deve trazer respostas claras para ausência de PRD, `spec` ou dependências.
* **Por que explicitar:** Comportamento indefinido em bordas costuma produzir decisões inconsistentes.

### 14. Especificidade suficiente sem limitar demais o modelo
* **Dois lados:** Prompts detalhados ajudam a estabilizar comportamento, mas excesso de prescrição pode reduzir a capacidade do modelo de encontrar soluções melhores.
* **Ponto de equilíbrio:** Descrever restrições, critérios e abort conditions sem microgerenciar cada passo desnecessariamente.
* **Tendência:** À medida que os modelos evoluem, parte dessas instruções tende a ser removida para preservar autonomia útil em vez de impor obediência cega.

## Aula 9: Executando agentes em paralelo

Três features da mesma wave são executadas ao mesmo tempo, cada uma em sua **sessão**, **branch** e **Git Worktree**. A worktree dá **isolamento físico** no filesystem e não depende da ferramenta de IA; a skill de implementação vira a **unidade de despacho** paralela. Autonomia, porém, não substitui **supervisão**: checkpoints, relatório final e **verificação manual** continuam necessários.

---

### 1. Git Worktree para isolamento físico de features
* **O que faz:** Materializa múltiplos branches em diretórios separados da mesma máquina, evitando que várias features concorram pelos mesmos arquivos na mesma codebase física.
* **Requisito operacional:** Com agentes em paralelo, deixa de ser conveniência, porque cada execução precisa editar, testar e versionar seu próprio estado sem sobrescrever o trabalho das demais.
* **Do lógico ao físico:** A worktree é a camada que transforma o paralelismo lógico das waves em isolamento real no filesystem.

### 2. Três features simultâneas na mesma wave
* **Sessão e branch próprios:** Cada feature iniciada precisa dos seus, materializados em sua worktree.
* **Exemplo:** `Background Processing`, `Video Library` e painel administrativo, todas derivadas do PRD e executadas em paralelo.
* **Consequência prática:** Cada agente pode explorar dependências, modificar arquivos e rodar validações sem gerar caos por concorrência local de arquivo.

### 3. Worktree não depende da ferramenta de IA
* **Mecanismo central:** Claude Code e Claude Desktop aparecem apenas como superfícies de execução; quem sustenta o fluxo é o Git.
* **Sem lock-in:** O fluxo não fica preso a um vendor nem a uma IDE; qualquer ferramenta capaz de abrir uma sessão em um diretório isolado pode participar.
* **Conhecimento transferível:** Entender a worktree como infraestrutura base, e não como feature do agente.

### 4. Inicialização de uma sessão já dentro da worktree
* **Parâmetro de abertura:** Algo como `--worktree` faz o agente nascer no contexto isolado correto, em vez de começar no `main` e depois tentar se reorganizar.
* **Menos erro operacional:** Branch, diretório e execução já ficam alinhados desde o início.
* **Como confirmar:** Prefixo `WT`, nome do branch e estado limpo do Git são indicadores visuais de que a sessão está no lugar certo.

### 5. Disparo da skill por feature com contexto mínimo suficiente
* **O que a skill recebe:** A `implement feature` recebe o PRD e o identificador da feature, como `feature 07`, `feature 04` ou `feature 12`.
* **Unidade de despacho paralela:** Cada sessão recebe apenas o contexto necessário para sua própria feature e segue de forma autônoma.
* **Flexibilidade do handoff:** Quando a ferramenta aceita também uma pasta ou referência equivalente, ela amplia as opções sem mudar o contrato principal.

### 6. Instruções adicionais específicas por execução
* **Além do PRD:** Nem todo requisito cabe no PRD original; algumas instruções precisam ser injetadas no momento do disparo.
* **Exemplo:** Na pipeline de transcrição, a exigência foi pedir a chave da OpenAI quando necessário, mas registrar a variável no `.env.example` para preservar o setup reproduzível.
* **Quando é útil:** Em features que dependem de credenciais, integrações externas ou ajustes de ambiente que não devem ficar implícitos.

### 7. Gestão operacional de múltiplas sessões
* **Identificação humana:** Executar várias sessões em paralelo exige uma convenção de nomes, não apenas automação.
* **Renomear sessões:** Prefixos como `04` e `12` reduzem ambiguidade quando há muitos agentes ativos e facilitam retomar o contexto correto sem inspecionar cada janela.
* **Observabilidade básica:** Com várias worktrees, também é preciso saber onde cada diretório foi criado e como acessar seus arquivos a partir do `main`.

### 8. Exploração de dependências antes da implementação
* **Inspeção primeiro:** O agente não começa codando; ele verifica features anteriores, convenções do projeto e necessidades auxiliares como Testcontainers.
* **Por que importa:** A feature isolada fisicamente continua dependente do estado lógico da codebase.
* **Limite do paralelismo:** Implementar em paralelo não elimina dependências; apenas evita que elas se transformem em conflito de edição.

### 9. Execução longa com checkpoints intermediários
* **Duração real:** Features podem passar muitos minutos explorando, ajustando portas, navegando na aplicação, tirando screenshots e depurando erros antes de estabilizar.
* **Para que servem os checkpoints:** Verificar se a sessão está progredindo, se travou em ambiente ou se entrou em ciclo de correção.
* **Parte do trabalho:** Acompanhar o andamento é necessário, porque autonomia não substitui supervisão operacional.

### 10. Relatório final como evidência de conclusão
* **Conteúdo:** Consolida fases, commits, critérios de aceitação, testes, integrações entre features, desvios e overrides aplicados.
* **Background processing:** O agente declarou sucesso, validou a pipeline de transcrição e resumo, verificou a integração com a feature de upload e registrou adaptações técnicas feitas no caminho.
* **Não encerra a validação:** O relatório é evidência estruturada que orienta a próxima etapa: testar se o comportamento realmente corresponde ao que foi afirmado.

### 11. Credenciais reais, modo fake e custo de teste
* **Dois contextos:** Quando a feature usa a API da OpenAI, a execução pode pedir a credencial real no desenvolvimento local, mas o fluxo de teste precisa prever um modo sem custo externo.
* **`OPENAI_FAKE=1`:** Uma flag como essa substitui chamadas reais por comportamento simulado, o que torna o pipeline mais seguro para CI/CD e reexecuções frequentes.
* **Separação essencial:** Ambiente local autenticado e automação desacoplada de custo devem ficar separados em features que dependem de serviços pagos.

### 12. Encerramento da execução não substitui verificação manual
* **Pergunta decisiva:** Mesmo com critérios de aceitação marcados como concluídos e sem `soft fails`, resta saber se a funcionalidade realmente funciona no uso concreto.
* **De onde vem a resposta:** De inspeção e teste direto, não apenas da confiança no texto do agente.
* **Em fluxos paralelos:** Cada sessão pode terminar "verde" isoladamente e, ainda assim, exigir ajuste fino antes da integração completa.

## Aula 10: Background processing finalizado

A feature de **background processing** é validada com a **integração real**, e não apenas com `OpenAI fake`. O **smoke test end-to-end** com chave real expõe um bug de idioma que o fluxo simulado não capturava e gera **evidências auditáveis** de sucesso. A aula termina com o **event log** servindo de contrato para outra feature, a **pull request** por etapas e a remoção da `worktree`.

---

### 1. Teste fake não valida integração externa
* **O que o fake cobre:** Testes com `OpenAI fake` verificam o fluxo interno da aplicação, mas não provam que a integração real com a API externa funciona.
* **Falsa confiança:** Um agente pode afirmar que "testou tudo" tendo executado apenas testes de integração simulados, sem subir o `dev server`, sem enfileirar um job real e sem usar a `API key` fornecida.
* **Validação completa:** Em pipelines que dependem de serviços externos, ela só acontece quando a chamada real é feita e o resultado observável retorna ao sistema.

### 2. Instrução explícita para forçar execução real
* **Tendência dos modelos:** Evitar chamadas externas que geram custo ou dependem de infraestrutura adicional, mesmo quando isso compromete a validação.
* **Instrução inequívoca:** Usar a chave real, executar o fluxo completo e apresentar evidências concretas do funcionamento, como o texto sumarizado do vídeo processado.
* **Sem essa exigência:** O agente pode encerrar a tarefa com uma validação incompleta, embora formalmente pareça correta.

### 3. Smoke test end-to-end em background processing
* **De ponta a ponta:** O teste relevante não é apenas unitário nem apenas com mocks; ele precisa atravessar o sistema inteiro.
* **Etapas:** Subir a aplicação real, enviar um vídeo verdadeiro, enfileirar o job, acompanhar a execução e confirmar o estado final como `completed`.
* **O que demonstra:** Em um fluxo assíncrono, que fila, transcrição, persistência e sumarização estão conectadas corretamente.

### 4. Script standalone versus sistema completo
* **Utilidade do script:** Um script standalone pode carregar o código da `worktree` e reduzir o custo operacional do teste, evitando subir o Next inteiro.
* **Exigência correta:** Para validar comportamento real do produto, é preciso subir o sistema completo, que exercita as mesmas condições de execução do ambiente de desenvolvimento.
* **Por que importa:** Atalhos de execução podem esconder falhas de inicialização, configuração ou integração entre camadas.

### 5. Restrições operacionais da worktree e do ambiente
* **Escolha da porta:** Segue a convenção já estabelecida; ao encontrar a `3001` ocupada, a aplicação sobe na `3002`.
* **Ajustes na `worktree`:** O agente pode precisar montar uma `bootstrap session` ou ajustar a execução para que `node_modules` e dependências funcionem corretamente naquele diretório isolado.
* **Não é periférico:** Sem resolver o ambiente, não existe teste end-to-end confiável.

### 6. Observabilidade pelo log e descoberta de bugs reais
* **Log como diagnóstico:** Quando o `transcribe` falha durante a execução real, o log deixa de ser apenas telemetria.
* **Bug encontrado:** Apareceu um problema intermediário ligado ao tratamento de idioma, que não tinha sido capturado no fluxo fake.
* **Ganho do teste real:** Ele expõe erros de contrato, parâmetros ausentes e comportamentos que mocks normalmente mascaram.

### 7. Correção incremental durante a validação
* **Mais de uma tentativa:** Houve retry, reinício do servidor e nova observação do pipeline até a execução completar.
* **Comportamento esperado:** Em processamento assíncrono, parte do trabalho consiste em distinguir falha de código, falha de ambiente e falha de operação.
* **Confirmação final:** Idioma detectado, 33 segmentos transcritos, texto persistido no banco e resumo gerado a partir do vídeo.

### 8. Evidência mínima de sucesso em integração real
* **Prova auditável:** Dizer que "funcionou" não basta.
* **Condições de execução:** `OPENAI_FAKE=0`, uso real de Whisper e `GPT-4.1 Nano`, `dev server` ativo e vídeo enviado via `POST`.
* **Resultados apresentados:** Primeiros segmentos retornados e tópicos resumidos.
* **Valor do conjunto:** Reduz ambiguidade e permite distinguir uma execução genuína de uma simulação bem narrada.

### 9. Bug de normalização de idioma como efeito colateral útil
* **O que foi revelado:** Não bastava retornar apenas o código ISO da língua; era necessário normalizar ou expor melhor a informação de idioma falado.
* **Commit extra:** O ajuste ficou separado do fluxo principal, o que preserva a rastreabilidade sobre o que foi corrigido durante o smoke test.
* **Valor do commit pequeno:** Em desenvolvimento orientado por fases, ele documenta a diferença entre "implementado" e "validado em produção simulada".

### 10. Event log como contrato para outra feature
* **Integração por contrato:** O event log produzido por essa funcionalidade passa a ser consumido pela feature 11 via SSE.
* **O que inclui:** Passos intermediários e cenários de retry manual.
* **Valor:** A saída desta feature já serve como insumo observável para outra, o que fortalece o handoff entre implementações paralelas.

### 11. Pull request por etapas e fechamento da worktree
* **Commits por `stage`:** A sequência mantém alinhamento com o plano previamente definido e facilita entender em que momento cada parte foi entregue ou corrigida.
* **Sem conflito com `main`:** Como era a primeira tarefa desenvolvida, foi possível abrir a pull request, fazer merge, apagar a branch remota e remover a `worktree` local sem risco.
* **Por que encerrar a `worktree`:** Evita acúmulo de estado descartável e mantém o ambiente limpo para as próximas features da wave 3.

## Aula 11: Video library implementada

A **Video Library** é validada dentro de uma **WorkTree isolada**, com um relatório orientado por **critérios de aceitação** e verificação da integração com metadata e thumbnail. A aula mostra casos concretos de **desvio** por exigência do framework, de `soft fail` e de `pre-existing failure`, e por que o **Playwright CLI** tende a ser mais estável. Fecha com a relação entre **limite de contexto** e controle do trabalho por step.

---

### 1. Execução da feature em WorkTree
* **Isolamento:** A Video Library foi implementada em uma WorkTree própria, o que permite desenvolver e validar sem interferir no trabalho paralelo de outras branches.
* **Validação no ambiente isolado:** A entrega é verificada ali mesmo, com branch própria e histórico de commits separado.
* **Unidade fechada:** O isolamento ajuda a inspecionar o resultado final da feature como um todo.
* **Origem dos problemas:** Fica mais claro quais pertencem à implementação e quais pertencem ao ambiente de execução.

### 2. Relatório de execução orientado por critérios de aceitação
* **Conteúdo:** Critérios de aceitação atendidos, testes executados, integrações entre features, desvios arquiteturais e falhas não bloqueantes.
* **Evidência auditável:** Não basta dizer que terminou; é preciso mostrar o que foi validado e onde houve limitação.
* **Valor prático:** Permite revisão rápida da feature sem reabrir todo o contexto da implementação.
* **Em desenvolvimento paralelo:** O relatório também reduz ambiguidade no handoff.

### 3. Cross-feature integration na Video Library
* **Além da interface:** A biblioteca também foi verificada em integração com capacidades já produzidas por outras features, como metadata e thumbnail.
* **Regra de ouro aplicada:** O que importa é confirmar que ela consome corretamente os contratos já disponíveis e renderiza os dados esperados.
* **Como aparece:** Os vídeos são listados com thumbnail e estado coerente.
* **Critério de avaliação:** Conta o comportamento integrado, não só a renderização estática.

### 4. Deviations por mudança de framework
* **O desvio:** A `server action` `submitLibraryPreference` passou a aceitar um único argumento por causa de uma exigência específica do Next 16.
* **Desvio não é erro:** É uma alteração consciente em relação ao plano original para acomodar restrições reais do framework.
* **Por que registrar:** Evita que a diferença pareça arbitrária durante revisão ou merge e preserva o raciocínio técnico que justificou a mudança.

### 5. Soft fail e pre-existing failure em validação de browser
* **O problema:** Houve falhas de sessão e limpeza de cookie ao acessar `/app`, classificadas como `soft fail` e, em outro momento, como `pre-existing failure`.
* **Aplicação concreta:** As classificações já definidas são usadas aqui em testes de interface com autenticação.
* **Falha sem defeito na feature:** O teste pode falhar quando o browser não consegue limpar ou reaproveitar corretamente a sessão.
* **Por que separar:** Distinguir falha de ambiente de falha de implementação evita bloquear a entrega por um diagnóstico incorreto.

### 6. Playwright CLI como estratégia mais estável
* **Mais previsível:** Executar testes pelo Playwright CLI tende a ser mais confiável do que depender de interação visual em preview ou browser acoplado ao ambiente.
* **Onde está o ganho:** Não apenas na automação, mas na redução de estados persistentes difíceis de controlar manualmente.
* **Menos falsos negativos:** A previsibilidade ajuda em cenários com login, redirecionamento e cookies.
* **Papel da validação manual:** Continua útil, mas não deve ser a única fonte de confiança.

### 7. Regeneração do Prisma Client no ciclo de execução
* **Passo recorrente:** Foi preciso regenerar o Prisma Client sempre que o ambiente era refeito.
* **O que isso indica:** Existe uma dependência operacional entre a aplicação, a versão usada de Next e a camada de acesso a dados.
* **Efeito prático:** Parte da validação depende de um passo de preparação do ambiente, não apenas do código da feature.
* **Risco de ignorar:** Surgem erros que parecem funcionais, mas são apenas consequência de build ou geração incompleta.

### 8. Fluxo funcional validado na interface da biblioteca
* **Caminho real de uso:** Registro, entrada em `/app`, visualização da biblioteca, presença da drop zone, listagem dos vídeos e ações por card.
* **O que a biblioteca exibiu:** Thumbnail por item, opções como `Open`, `Rename` e `Edit description`, além de modos de visualização como grid, list e vídeos recentes.
* **Persistência:** Foi checada com refresh da página, o que confirma que o estado não era apenas transitório em memória.
* **Alcance:** Esse tipo de validação cobre comportamento de produto, não só renderização inicial.

### 9. Upload com processamento parcial
* **Validação antecipada:** O upload do vídeo foi validado mesmo sem a feature de background processing concluída.
* **Comportamento esperado:** O vídeo aparece na biblioteca, tem a thumbnail extraída e permanece em estado de validação, sem avançar para etapas posteriores.
* **Correta dentro do contrato atual:** Uma feature pode ser considerada certa mesmo quando depende de capacidades futuras para completar o fluxo.
* **O importante:** A interface deve refletir honestamente o estado parcial do processamento.

### 10. Limites de contexto e controle por step
* **Recurso crítico:** Quando o agente entra em loop de tentativa e correção, a janela de contexto passa a ser um recurso operacional crítico.
* **Relação direta:** O limite de tokens leva à necessidade de restringir o trabalho por step, retomando a discussão de orquestração e Harness.
* **Escopo difuso:** Quanto mais vago o escopo de cada etapa, maior a chance de desperdício de contexto e degradação da execução.
* **Ganho de limitar por fase:** Melhora a rastreabilidade, reduz repetição e facilita validar onde um problema realmente surgiu.

## Aula 12: Resolução de conflitos

Uma branch pode funcionar isoladamente e ainda assim **falhar na integração** com a `main`. A aula trata da verificação de conflitos **antes da pull request**, da resolução que **preserva o comportamento das duas features** e da revalidação do **estado integrado** com type check, testes e critérios de aceitação. A PR passa a ser **evidência de integração concluída**, e não um pedido prematuro de ajuda.

---

### 1. Verificação de conflitos antes da pull request
* **Funcional, mas não integrável:** Em desenvolvimento paralelo com `worktree`, a branch pode estar funcional isoladamente e ainda assim falhar na integração com a `main`.
* **Momento certo:** A verificação precisa acontecer antes da criação da PR, não apenas no merge final.
* **Ganho:** Antecipa incompatibilidades estruturais e evita revisar uma branch que ainda não representa o estado integrável do sistema.

### 2. Conflitos por adições paralelas
* **Não é só a mesma linha:** O conflito também aparece quando duas features adicionam estruturas diferentes ao mesmo ponto de composição.
* **Exemplo:** Uma branch adicionou colunas de preferência e outra adicionou `VideoEvents` com helpers de repositório, gerando conflito no schema e no código associado.
* **Como resolver:** Preservar as duas adições quando elas são compatíveis, em vez de escolher uma e descartar a outra.

### 3. Merge sem perder comportamento já integrado
* **Arquivos centrais:** Quando o conflito atinge o schema do Prisma ou helpers de acesso a dados, a resolução precisa manter o comportamento das duas features.
* **Exemplo:** Preservar o repositório e `getViewWithPipelineRelations` garante que a integração anterior de background continue existindo depois do merge.
* **O que é resolver conflito:** Não é "fazer o Git aceitar o arquivo"; é reconstruir manualmente um estado coerente do sistema.

### 4. Regeneração e instalação após resolver conflitos
* **Passo adicional:** Depois de ajustar conflitos em schema e dependências, o projeto pode exigir regeneração de artefatos e instalação de pacotes novos.
* **Motivo:** O estado integrado passa a incluir bibliotecas que antes não existiam naquele diretório, como dependências de Postgres ou OpenAI trazidas por outra feature.
* **Sem essa etapa:** O código pode até compilar parcialmente, mas o ambiente local não representa o resultado real do merge.

### 5. Type check e testes pós-merge
* **Nível estático:** O `type check` limpo confirma que a composição das features continua consistente, mas não substitui validação funcional.
* **Novo artefato:** O estado pós-merge precisa ser testado como tal, porque a integração cria combinações que não existiam quando cada feature foi validada separadamente.
* **Peso dos testes:** Os executados após resolver conflitos têm mais valor do que os rodados antes do merge.

### 6. Critérios de aceitação no estado integrado
* **Reavaliação:** Os critérios por feature e a validação cruzada entre integrações são verificados de novo no sistema já mergeado.
* **Como verificar:** Com a aplicação aberta no browser e o fluxo renderizando de ponta a ponta.
* **Objetivo:** Não é provar que a branch funcionava antes, mas confirmar que continua funcionando depois de absorver mudanças concorrentes.

### 7. Falha esperada por ausência de credencial
* **`failed` nem sempre é regressão:** Se o pipeline mergeado tenta processar sem a OpenAI API key e falha por isso, o comportamento está correto, porque a dependência externa não foi configurada naquele branch.
* **Falha de integração:** Bloqueia a entrega.
* **Falha esperada de ambiente:** Precisa ser registrada para não gerar diagnóstico falso.

### 8. Pull request como fechamento de um branch integrável
* **Quando criar:** Só depois que a branch estiver sem conflitos, com dependências alinhadas, validações executadas e pendências commitadas.
* **O que o texto documenta:** Escopo, mudanças em persistência, server-side, UI, rotas, testes, conflitos resolvidos e plano de validação manual.
* **Papel da PR:** Torna-se evidência de integração concluída, não pedido prematuro de ajuda para descobrir problemas.

## Aula 13: Finalizando wave 3

O fechamento da wave 3 usa **rebase** para alinhar a feature com a `main` e trata o **conflito** como consequência natural da entrega paralela. Depois do rebase, é preciso **regenerar o Prisma**, rodar migrações e testes de novo e manter a configuração **parametrizada**. A **pull request** consolida o trabalho de forma auditável, e a aula termina apontando os limites da **autoavaliação do mesmo agente**.

---

### 1. Rebase como estratégia de integração final
* **Quando usar:** Se o branch ainda não foi consumido por outras pessoas, rebase costuma ser a forma mais simples de alinhar uma feature com o estado mais recente da `main` e das demais features já integradas.
* **Ganho:** Reescrever o histórico não cria impacto externo relevante e produz commits mais lineares, o que facilita revisão, merge e rastreabilidade.
* **Quando a escolha muda:** Se terceiros já basearam trabalho naquele branch, o custo de reescrever commits passa a afetar outras cópias locais.

### 2. Conflitos aumentam com entrega paralela
* **Troca:** Desenvolvimento paralelo acelera a entrega, mas aumenta a frequência de conflitos, porque várias features alteram áreas próximas do sistema ao mesmo tempo.
* **Não é falha do processo:** É consequência natural de throughput maior e integração mais frequente.
* **Postura operacional:** Assumir conflito como parte do fluxo e tratá-lo cedo, antes que divergências se acumulem.

### 3. Conflitos típicos em artefatos compartilhados
* **Onde se concentram:** Mesmo com worktrees, bancos por feature e validação isolada, a integração final concentra conflitos em Prisma, setup de testes E2E e configurações de execução.
* **Exemplos:** Mudanças em preferências de visualização, campos como `lastLogin` e ajustes em `global setup` tendem a colidir, porque várias features dependem da mesma infraestrutura.
* **Sem intervenção:** Arquivos que não compartilham caminhos lógicos, como certos módulos isolados, podem passar por auto-merge.

### 4. Regeneração de Prisma e reexecução de migrações após rebase
* **Quando é necessário:** O rebase altera o estado do schema ou combina mudanças vindas de outras features.
* **O que fazer:** Regenerar os arquivos do Prisma e rodar migrações novamente, para deixar o ambiente coerente com o novo histórico.
* **O que evita:** Validar uma feature com client desatualizado ou com banco em estado incompatível.
* **Confirmação:** A reexecução dos testes depois dessa etapa mostra que a integração não quebrou contratos já aceitos.

### 5. Configuração resiliente para ambientes paralelos
* **`APP_PORT` no lugar de `3000`:** Substituir a porta fixa em Playwright reduz atrito, porque cada instância do sistema pode subir em uma porta diferente sem quebrar automações.
* **Arquivos versionados:** O mesmo raciocínio vale para respeitar arquivos como `launch.json`, quando a convenção do projeto já define como o ambiente deve ser compartilhado.
* **Princípio:** Em integração paralela, parametrização vale mais do que suposições embutidas.

### 6. Pull request como fechamento auditável da feature
* **Ponto de consolidação:** A pull request vem depois de resolver conflitos, refazer a geração de artefatos e rerodar testes.
* **O que registra:** Plano executado, desvios, estratégia de integração e evidências de validação.
* **Decisão auditável:** Ela complementa o relatório estruturado e faz do merge mais do que um simples envio de código.
* **Encerramento:** Deletar o branch após o merge fecha o ciclo e reduz ruído operacional.

### 7. Limites da autoavaliação do mesmo agente
* **Mesmos pressupostos:** Um agente que implementa e testa a própria feature tende a validar o sistema com as premissas usadas durante a construção, o que reduz a confiabilidade da revisão.
* **Próximo nível de maturidade:** Além de gerar código a partir de especificação, controlar janela de contexto, usar harness externo e fazer um agente revisar o trabalho do outro.
* **Verificação independente:** A automação continua útil, mas precisa desses mecanismos para ganhar robustez.

## Aula 14: Considerações finais

SDD aparece como **continuidade da engenharia baseada em especificações**, com mais rigor e com specs que se conectam entre si. A aula destaca a **lacuna entre especificação e código**: o agente precisa de **ambiente**, não só de instrução, e esse ambiente é o **harness**. O próximo passo é a **Harness Engineering**, que define como o código será gerado, validado e restringido em um ecossistema controlado.

---

### 1. SDD como continuidade da engenharia baseada em especificações
* **Não substitui, eleva:** Spec-driven development mantém a ideia tradicional de desenvolver a partir de requisitos e aumenta o nível de rigor exigido das especificações.
* **O que o processo pede:** Em vez de documentos isolados, specs mais robustas, coerentes entre si e capazes de orientar a integração entre partes do software.
* **Ganho real:** Não está no nome da abordagem, mas na capacidade de produzir artefatos que se conectam e reduzem atrito durante implementação, validação e merge.

### 2. Especificações conectadas, não features isoladas
* **Specs que "grudam":** Uma especificação útil não descreve apenas uma feature localmente; ela precisa se ligar às demais para que o sistema evolua como conjunto.
* **Consistência entre specs:** É a exigência que se soma ao fluxo de waves, PRD e geração paralela, para evitar ilhas de implementação.
* **Efeito:** Quando cada pedaço conversa com os outros desde a definição, a integração deixa de ser um remendo tardio e passa a ser uma propriedade do processo.

### 3. Autonomia vale mais que prompts prontos
* **Não são soluções finais:** Prompts e skills não devem ser tratados como definitivos ou universais.
* **Base customizável:** O valor prático está em adaptar o workflow ao contexto do projeto, da equipe e da stack.
* **Referências:** SpecKit, GSS/Get It Done e outras iniciativas servem como ponto de consulta.
* **Maturidade:** Aparece quando você consegue ajustar a execução em vez de depender de receitas fixas.

### 4. A distância entre especificação e código
* **Não são equivalentes:** Existe uma lacuna operacional entre dizer o que deve ser feito e conseguir que um agente execute isso bem.
* **O que a spec não resolve sozinha:** Ela informa o objetivo, mas não o método, as limitações do ambiente, o custo de execução nem a estratégia de validação.
* **Controle explícito:** Quanto maior a ambição da automação, mais importante se torna controlar como o agente trabalha.

### 5. O agente precisa de ambiente, não só de instrução
* **Além dos documentos:** Um agente não opera apenas com PRD, `spec.md` ou `plan.md`; ele depende de ferramentas, restrições e contexto operacional para executar com eficiência.
* **Camada maior:** Controle de portas, bancos por feature, worktrees e validações fazem parte dela.
* **Por que desenhar o ambiente:** Evitar desperdício, reduzir erro e sustentar tarefas longas sem depender apenas de contexto bruto.

### 6. Harness como camada de execução
* **Definição:** Harness é o conjunto de condições em volta do agente: ferramentas disponíveis, limites, automações, integrações e regras de operação.
* **O que já vem pronto:** Plataformas como Claude Code, Codex, Open Code e Gemini entregam parte dessa estrutura.
* **Quando ampliar:** Projetos mais exigentes precisam estender esse controle com mecanismos próprios.
* **Efeito:** O harness transforma uma especificação estática em um processo executável com previsibilidade maior.

### 7. Controle além da geração de código
* **Escopo ampliado:** Com o processo maduro, a especificação deixa de mirar apenas o código final e passa a incluir qualidade, comportamento esperado, escolha de modelo, custo e estratégia de execução.
* **O que definir:** Não só "o que implementar", mas também "em que condições implementar" e "com quais garantias validar".
* **Deslocamento central:** É o que permite sair de automação pontual e chegar a engenharia de agentes.

### 8. Eficiência operacional: tokens, iteração e automação
* **Requisitos, não cosmética:** Economia de tokens, divisão em iterações e automação de verificações são necessárias para escalar tarefas longas com confiabilidade.
* **Parte do design:** As restrições de janela de contexto e exploração redundante passam a ser tratadas no desenho do processo.
* **Resultado:** Um workflow bem estruturado reduz sofrimento do agente, melhora qualidade e evita depender de contextos gigantescos para produzir resultado consistente.

### 9. Harness Engineering como próximo nível
* **O que concentra:** O trabalho de definir como o código será gerado, validado e restringido dentro de um ecossistema controlado.
* **Papel das guidelines:** Deixam de ser apenas instruções soltas e passam a compor uma arquitetura operacional para agentes.
* **Complexidade e sustentabilidade:** A complexidade cresce porque o desenho depende do projeto, mas é essa adaptação contextual que torna a automação sustentável.
