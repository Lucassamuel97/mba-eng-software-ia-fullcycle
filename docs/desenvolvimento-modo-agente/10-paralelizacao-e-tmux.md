# Módulo 10 - Paralelização e tmux

## Sumário

- [Aula 1: Skill para paralelização independente](#aula-1-skill-para-paralelização-independente)

- [Aula 2: Wrapper em cima do implement-and-evaluate](#aula-2-wrapper-em-cima-do-implement-and-evaluate)

- [Aula 3: Waves e consolidação de resultados](#aula-3-waves-e-consolidação-de-resultados)

- [Aula 4: Entendendo tmux](#aula-4-entendendo-tmux)

- [Aula 5: Tmux combinado com a skill](#aula-5-tmux-combinado-com-a-skill)

- [Aula 6: Trabalhando com multi-sessão na prática](#aula-6-trabalhando-com-multi-sessão-na-prática)

- [Aula 7: Resultado da execução](#aula-7-resultado-da-execução)

- [Aula 8: Considerações finais](#aula-8-considerações-finais)


## Aula 1: Skill para paralelização independente

Com várias features já documentadas, o gargalo deixa de ser implementar uma feature e passa a ser **executar várias sem operação manual sequencial**. A aula apresenta a skill **Implement and Evaluate TMUX**, um **wrapper** que recebe uma **wave** ou lista de features e dispara uma execução independente para cada uma. Cada feature ganha **agente, branch, logs e ambiente próprios**, e a segurança disso depende da **maturidade do workflow**.

---

### 1. Escala de execução: de feature isolada para wave
* **Onde o Implement and Evaluate funciona bem:** Em uma feature isolada, com um ciclo claro de implementar, avaliar, corrigir, reavaliar e abrir uma PR ao final.
* **Quando fica limitado:** Quando o projeto já tem várias features prontas, cada uma com documentação, plano, especificações e contratos definidos.
* **Novo gargalo:** Deixa de ser a capacidade de implementar uma feature e passa a ser executar várias implementações sem depender de operação manual sequencial.

### 2. Wave como unidade de paralelização
* **Do individual ao conjunto:** Com as features agrupadas em waves no PRD, a unidade de trabalho deixa de ser apenas a feature individual.
* **O que significa operar por wave:** Tratar várias features independentes como candidatas a execução simultânea, em vez de enfileirá-las uma por uma.
* **O que muda:** A orquestração; a escala do processo se altera sem trocar o mecanismo central de implementação.

### 3. Implement and Evaluate TMUX como wrapper
* **O que a skill faz:** Encapsula o fluxo já conhecido de Implement and Evaluate e o replica para múltiplas features ao mesmo tempo.
* **Reuso:** Em vez de reinventar a implementação, reutiliza a skill mais adequada dentro desse contexto e adiciona uma camada de coordenação.
* **Resultado:** Um wrapper que recebe uma wave ou uma lista de features, identifica o que precisa ser executado e dispara execuções independentes.

### 4. Resolução e validação das features
* **Resolver:** Ao receber algo como `implement-and-evaluate-tmux` ou `implement-and-evaluate-wave3`, a skill identifica quais features pertencem à wave informada.
* **Validar:** Verifica se essas features podem ser implementadas naquele momento, com base na organização já existente do projeto.
* **Iniciar:** Só então abre uma execução separada para cada item, preservando a independência entre as tarefas.

### 5. Agentes independentes por feature
* **Execução própria:** Cada feature tem um agente, com ambiente isolado, branch dedicada, logs próprios e ciclo individual de implementação.
* **Ganho:** O estado de uma execução não contamina outra, e o progresso de cada feature pode ser acompanhado separadamente.
* **Exemplo:** F03, F05 e F07 podem avançar em paralelo sem competir pelo mesmo contexto operacional.

### 6. Paralelismo real com sessões simultâneas
* **Não é apenas lógico:** O paralelismo acontece por meio de sessões simultâneas de execução, não só na organização.
* **Janela e árvore próprias:** Cada feature roda em sua própria janela e em sua própria árvore de trabalho, o que permite vários fluxos de Implement and Evaluate ao mesmo tempo.
* **Efeito da separação:** É o que torna a paralelização prática e operacionalmente confiável.

### 7. Maturidade do workflow em Harness Engineering
* **Skill conveniente não basta:** Paralelizar depende de um processo maduro o suficiente para suportar execuções concorrentes com segurança.
* **De onde vem o ganho:** Da combinação entre modelo operacional, isolamento de contexto e evolução contínua do software e do workflow.
* **Efeito da maturidade:** Cresce a confiança de que os agentes vão implementar corretamente e de que eventuais problemas poderão ser tratados sem interromper o avanço do restante.

## Aula 2: Wrapper em cima do implement-and-evaluate

O wrapper acrescenta **coordenação**, não inteligência de implementação: cada feature recebe **worktree, branch e janela de tmux** próprias, e o **dispatcher** apenas encaminha cada item para sua sessão isolada. A sessão principal **observa e consolida** os resultados em um relatório único, sem interferir no ciclo interno de cada feature. O resultado é **coordenação central com execução descentralizada**.

---

### 1. Isolamento como base do paralelismo
* **Mais que simultaneidade:** O paralelismo do wrapper depende de isolamento operacional, não apenas de execução simultânea.
* **O que cada feature recebe:** Seu próprio worktree, sua própria branch e sua própria janela de tmux.
* **Ganho:** Reduz o risco de interferência local entre agentes, porque cada fluxo trabalha em um checkout separado.
* **O que permanece:** O conflito ainda pode existir no merge ou na PR, mas a implementação deixa de disputar o mesmo ambiente local.

### 2. O problema que o wrapper resolve
* **Sem essa camada:** Gerenciar features paralelas exige coordenação manual de ambiente, branch, logs, banco de dados e status de execução.
* **Custo crescente:** Cada feature precisa ser acompanhada isoladamente, mesmo quando o mecanismo de implementação e avaliação já existe.
* **O que o wrapper faz:** Transforma um conjunto de tarefas manuais repetitivas em uma orquestração previsível por feature.
* **Ganho principal:** Não é "mais inteligência" na implementação, e sim mais segurança e organização no workflow.

### 3. Dispatcher de waves
* **Unidade de distribuição:** O wrapper usa as waves, agrupamentos de features independentes.
* **Despacho:** Recebe a wave derivada da PRD e envia cada item para times independentes de agentes.
* **O que não faz:** Não executa a lógica de implementação por conta própria; apenas encaminha cada feature para sua sessão isolada.
* **Consequência:** Coordenação central com execução descentralizada.

### 4. Consolidação sem interferência
* **Relatório único:** Depois de disparar as execuções, o wrapper acompanha o status de cada sessão e consolida os resultados.
* **Por que existe:** Dá visibilidade global sem centralizar a execução real.
* **Limite da sessão principal:** Ela não entra no ciclo interno de cada feature para decidir correções, reescrever artefatos intermediários ou abrir PR por conta própria.
* **Divisão de papéis:** A sessão principal coordena e observa; a implementação continua delegada.

### 5. Relação com o Implement and Evaluate
* **Onde fica a inteligência:** A lógica de implementação permanece no Implement and Evaluate.
* **Encapsular, não substituir:** O wrapper envolve o fluxo interno de `implement`, `evaluate` e `fixer` em uma camada de coordenação paralela.
* **O que o wrapper organiza:** Quando, onde e em qual sessão cada execução acontece; o comportamento especializado continua dentro de cada execução por feature.
* **Ganho:** Preserva a autonomia dos agentes e evita acoplamento excessivo na camada central.

### 6. Sessões com agentes e subagentes
* **Estrutura completa por sessão:** Cada sessão criada pelo dispatcher pode conter sessão principal, agente de implementação, agente de avaliação e fixer.
* **Dois níveis de paralelismo:** Entre features diferentes e dentro do fluxo interno de cada feature.
* **Subagentes mantidos:** O dispatcher não os elimina; apenas os distribui em sessões independentes.
* **Resultado:** É possível executar waves inteiras sem perder o comportamento já conhecido do pipeline individual.

## Aula 3: Waves e consolidação de resultados

Executar por wave não significa disparar tudo de uma vez: o parâmetro `max-parallel` limita a simultaneidade e mantém o restante em **fila controlada**. As **falhas ficam localizadas** por feature, e o arquivo `wave-status.md` consolida o estado do lote. A mudança da unidade de trabalho para a **wave** reduz o microgerenciamento, mas desloca o **gargalo para a revisão e o merge de PRs**.

---

### 1. Limite de paralelismo como decisão operacional
* **`max-parallel`:** Define quantas execuções podem avançar simultaneamente, enquanto o restante fica em fila; a wave não dispara todas as features ao mesmo tempo.
* **Por que limitar:** CPU, memória, processos, portas, containers, banco e testes são recursos finitos, e a capacidade de revisão humana também é um gargalo real.
* **Valores menores:** Priorizam estabilidade e controle.
* **Valores maiores:** Aumentam throughput até o ponto em que a infraestrutura e o time suportam.

### 2. Fila controlada mesmo em execução serial
* **Com `max-parallel=1`:** A execução deixa de ser paralela, mas não volta ao modo manual.
* **Fila automatizada:** Cada item começa assim que o anterior termina.
* **O que se preserva:** A orquestração da wave mesmo sem concorrência, sem a necessidade de disparar cada execução individualmente.
* **Diferença prática:** A serialização aqui ainda é automação coordenada, não trabalho manual repetitivo.

### 3. Falhas localizadas por feature
* **Sem efeito em cascata:** Uma falha em uma execução não derruba as demais da mesma wave.
* **Sem espera desnecessária:** Uma feature que abre PR com sucesso não precisa esperar outra que entrou em timeout ou falhou.
* **Worktree preservada:** Quando há problema, ela pode ser mantida para inspeção e retomada manual ou para novo disparo do agente.
* **Resultado:** Uma feature problemática não paralisa todo o lote, o que torna o paralelismo operacionalmente seguro.

### 4. `wave-status.md` como artefato consolidado
* **O que é:** Arquivo gerado pela execução da wave com a visão consolidada do lote.
* **Estados reunidos:** Sucesso, falha, bloqueio, timeout, retry esgotado, PR aberto e itens deixados para inspeção.
* **Valor:** Substitui a busca manual por múltiplas janelas, logs e worktrees por um único ponto de leitura.
* **Efeito:** A wave deixa de ser apenas um conjunto de execuções paralelas e passa a ter um resumo operacional verificável.

### 5. Mudança de unidade de trabalho: de feature para wave
* **Antes e agora:** No fluxo anterior, a unidade era a feature isolada; aqui, passa a ser a wave.
* **Impacto no planejamento:** Obriga a agrupar features que realmente podem avançar em paralelo, com dependências mais bem organizadas.
* **Base mantida:** O dispatcher e a execução isolada continuam existindo, mas subordinados a uma coordenação em nível de lote.
* **Preparação antes da execução:** Pensar em wave muda a forma de preparar o trabalho, não apenas a forma de executá-lo.

### 6. Planejamento de waves e redução de microgerenciamento
* **Waves bem definidas:** O agente pode operar por mais tempo sem supervisão constante.
* **Papel do PRD:** Ajuda a organizar dependências e a compor grupos de features que podem caminhar juntas.
* **Deslocamento do esforço humano:** Sai do microgerenciamento de cada passo e vai para revisar resultados e resolver exceções.
* **Origem do ganho:** Não vem apenas da execução paralela, mas da capacidade de preparar lotes coerentes que exigem menos intervenção durante o processamento.

### 7. O novo gargalo: revisão e merge de PRs
* **Ritmo desigual:** A automação pode aumentar a produção de features e PRs mais rápido do que a revisão humana consegue absorver.
* **Para onde vai o gargalo:** Da implementação para revisão, merge e verificação de conflitos.
* **Problema real:** Não é a existência de muitas PRs em si, mas a assimetria entre velocidade de geração e velocidade de validação.
* **Consequência:** Em ambientes com IA, escalar execução sem escalar a revisão apenas desloca a fila para a etapa seguinte.

### 8. Harness customizado como condição de qualidade
* **Sem ferramenta "mágica":** A orquestração por wave não depende de uma única ferramenta.
* **O que melhora o resultado:** Amarrar contratos, especificações, planos, organização de portas e scripts de inicialização ao processo local.
* **Papel das ferramentas:** Claude Code, Codex ou Gemini podem oferecer peças do fluxo, mas a consistência operacional depende do harness customizado que as integra ao contexto do time.
* **Papel da skill:** Funciona como cola arquitetural do processo, não como solução universal por comando único.

## Aula 4: Entendendo tmux

O **TMUX** é um **multiplexador de terminal** que organiza execuções em **sessões, janelas e painéis**, o que permite mapear uma wave diretamente para o terminal. Além da organização, ele oferece **persistência**: os processos continuam vivos mesmo se a sessão interativa do usuário cair. Isso sustenta o Implement and Evaluate TMUX e reforça a ideia de **delegação** sem dependência de uma conexão contínua.

---

### 1. TMUX como multiplexador de terminal
* **O que é:** Uma ferramenta que organiza múltiplos contextos de execução dentro de uma mesma estrutura, usando sessões, janelas e painéis.
* **Problema que resolve:** Em workflows paralelos, é comum perder o controle de qual terminal está executando cada processo.
* **Ganho:** Em vez de execuções espalhadas em várias abas soltas, o ambiente passa a ter uma hierarquia explícita e previsível.

### 2. Sessões, janelas e painéis na organização da wave
* **Sessão:** É o contêiner principal da execução e representa a wave.
* **Janela:** Cada uma pode representar uma unidade de trabalho, como uma feature específica ou um dashboard de acompanhamento.
* **Painel:** Usado quando é necessário subdividir tarefas internas.
* **Ganho:** Não é apenas visual; a estrutura reduz confusão operacional e facilita a inspeção.

### 3. Aplicação no Implement and Evaluate TMUX
* **Ponto novo:** Não é o paralelismo em si, mas a infraestrutura que o sustenta com segurança operacional.
* **Como funciona:** A skill executa várias features ao mesmo tempo, cada uma com seu próprio Claude, worktree, logs e processos.
* **Papel do TMUX:** Fornece o espaço onde essas execuções ficam separadas e observáveis.
* **Sem essa camada:** A coordenação rapidamente degrada em múltiplas abas difíceis de rastrear.

### 4. Persistência de processos após desconexão
* **Principal diferença prática:** Os processos continuam vivos mesmo quando a sessão interativa do usuário é interrompida ou desacoplada.
* **Por que é essencial:** Várias features podem estar implementando, avaliando, corrigindo, testando e tentando abrir PRs em paralelo, e uma interrupção acidental na sessão principal não deve encerrar todo esse trabalho.
* **Novo papel do terminal:** Deixa de ser apenas interface de visualização e passa a ser também um mecanismo de continuidade operacional.

### 5. Isolamento entre sessão principal e execuções delegadas
* **O que a sessão principal do Claude faz:** Inicia a sessão do TMUX, dispara as janelas dos times e depois apenas acompanha o progresso.
* **Sem dependência rígida:** Se a sessão principal cair, as execuções delegadas continuam dentro do TMUX e podem ser inspecionadas depois.
* **Delegação:** Agentes não devem depender de uma conexão contínua do operador para concluir o trabalho.

### 6. Exemplo estrutural de uma wave no terminal
* **Sessão:** `IAET Wave 3` representa a wave.
* **Janelas:** `Dashboard` centraliza o acompanhamento, e outras janelas representam features como `03`, `05` e `07`.
* **Painéis:** Cada janela ainda pode ser dividida para observar subprocessos ou etapas complementares.
* **Ganho:** O estado da execução fica legível e recuperável, mesmo com muitas tarefas concorrentes.

## Aula 5: Tmux combinado com a skill

Esta aula mostra como a skill organiza a sessão do tmux: a **janela zero** é o **dashboard** da wave, e cada feature tem **uma janela própria**, dividida em **três painéis**. Essa estrutura oferece **observabilidade leve** para agentes que rodam em paralelo, sem infraestrutura adicional. O tmux também **preserva o TTY** exigido por ferramentas interativas como o Claude Code.

---

### 1. Janela zero como dashboard da wave
* **Função:** A skill reserva a janela zero da sessão para um dashboard operacional.
* **O que mostra:** Quais times estão rodando, quais concluíram, quais falharam, quais entraram em timeout e quais ainda aguardam na fila.
* **Valor:** Não está em sofisticação visual, mas em reduzir o custo de acompanhamento quando várias features avançam em paralelo.

### 2. Uma janela por feature
* **Convenção de nome:** A skill nomeia cada janela com o identificador da feature, como `F03-video-upload`.
* **Índice navegável:** Cada janela representa uma feature específica e seu contexto isolado, o que transforma o tmux em um índice da execução paralela.
* **Ganho prático:** Localizar rapidamente onde uma implementação está acontecendo, sem depender de inspeção manual dispersa.

### 3. Divisão interna da janela em três painéis
* **Painel principal (normalmente à esquerda):** Executa o Claude Code com `/implement-and-evaluate F03`, onde a implementação efetivamente ocorre.
* **Painel superior direito:** Mostra os logs de serviços, como back-end e front-end.
* **Painel inferior direito:** Mostra as portas TCP abertas naquela worktree.

### 4. Observabilidade operacional da execução
* **Camada leve:** Os painéis dão observabilidade ao workflow paralelo.
* **O que se passa a enxergar:** Não só o agente emitindo comandos, mas o ambiente ao redor: servidor subindo, erro se repetindo em log, porta esperada aberta ou processo que permaneceu vivo.
* **Ganho:** Acelera o diagnóstico de travamentos e falhas sem exigir uma pilha completa de tracing, métricas e dashboards web.

### 5. Paralelismo de agentes e comportamento semelhante a sistemas distribuídos
* **Semelhança:** Múltiplos agentes em worktrees diferentes geram problemas operacionais parecidos com os de sistemas distribuídos.
* **Por que a visão linear não basta:** Cada execução evolui em ritmo distinto, falha por motivos diferentes e produz artefatos próprios, o que torna insuficiente um terminal único.
* **Por que o tmux atende:** Oferece inspeção local, persistência e segmentação visual sem introduzir infraestrutura adicional.

### 6. Preservação do TTY e do comportamento interativo
* **Dependência de terminal real:** Ferramentas como o Claude Code podem se comportar incorretamente quando a saída é redirecionada de forma inadequada.
* **O que pode quebrar:** Encadear a execução em pipes ou usar `tee` sem cuidado pode degradar ou quebrar o TTY esperado pela ferramenta.
* **Como a skill evita:** Executa o processo dentro de um painel do tmux e captura a saída com recursos do próprio tmux, preservando a interatividade.

### 7. Dois papéis do tmux nessa integração
* **Organização visual:** Estrutura as execuções, indo além de apenas abrir vários terminais.
* **Suporte operacional:** Mantém o ambiente interativo e persistente de cada time.
* **Efeito da combinação:** Torna viável acompanhar implementações paralelas sem perder o controle do estado de cada feature.

## Aula 6: Trabalhando com multi-sessão na prática

Na prática, a **wave 3** é disparada como uma unidade, com F04, F07 e F12 iniciadas juntas em **worktrees** e janelas próprias. Antes do disparo, há a preparação da **branch** e um **preflight**; durante a execução, o **dashboard** e a sessão tmux concentram a observação. A aula destaca o **"paralelo do paralelo"**, com agentes dentro de cada feature, e reforça que a confiabilidade vem do **harness** e do seu **ajuste contínuo**.

---

### 1. Execução de uma wave como unidade operacional
* **Wave como disparo único:** Na execução prática, a wave é a unidade que inicia várias features de uma vez.
* **Skill `implement with teammates`:** Opera em nível de wave e delega cada feature para um fluxo isolado, em vez de exigir coordenação manual feature por feature.
* **Ganho:** Reduz o trabalho operacional do agente principal e concentra a atenção no lote que realmente pode ser executado naquele momento.
* **Exemplo:** O fluxo fica mais previsível para waves como a 3, com F04, F07 e F12 iniciadas juntas.

### 2. Princípios operacionais da skill
* **Um time por feature:** Cada trilha de execução recebe seu próprio contexto operacional, sem compartilhar o mesmo terminal ou o mesmo estado de trabalho.
* **Reuso do que já existe:** Evita duplicar a lógica encapsulada no `implement and evaluate`, que continua sendo o motor de implementação e avaliação.
* **Coordenação independente:** Elimina a necessidade de um orquestrador acompanhando manualmente todos os ciclos internos de cada execução.

### 3. Parâmetros de seleção da wave
* **O que a seleção define:** Exatamente quais features entram no lote, com refinamento por filtros como `only` e `except`.
* **Controle de escopo:** Muda-se apenas a entrada operacional, sem alterar o mecanismo de execução.
* **Na prática:** Em vez de disparar tudo indiscriminadamente, escolhe-se a wave correta no PRD e executa-se o fluxo sobre ela.
* **Por que importa:** O paralelismo útil depende mais de recorte correto do que de volume de tarefas.

### 4. Preparação da branch antes do disparo
* **Branch específica:** Criar uma branch como `wave-3` evita usar a `main` como base de operação interativa durante o disparo.
* **Ganho:** Organiza o contexto da execução e reduz o risco de misturar o acompanhamento da wave com trabalho direto na branch principal.
* **Onde está o valor:** Não na branch em si, mas no isolamento mental e operacional do lote em andamento.
* **Wave explícita no Git:** O acompanhamento fica mais claro.

### 5. Preflight e descoberta de contexto
* **Verificações prévias:** Antes das execuções paralelas, o fluxo localiza o PRD, valida dependências já concluídas e checa a integração com GitHub.
* **Por que existe:** Impede que a wave seja disparada sobre um ambiente inconsistente, sem repositório válido ou sem base correta de dependências.
* **`Run ID`:** Identifica a execução atual e serve como nome da sessão isolada.
* **Ligação:** Esse identificador conecta o disparo lógico ao ambiente observável no tmux.

### 6. Criação de worktrees e despacho em batch
* **Isolamento em lote:** Cada feature da wave recebe sua própria worktree e é despachada em batch para uma window dedicada.
* **O que se preserva:** A separação de arquivos, branch e processo.
* **Com `max-parallel=3`:** As três features da wave podem iniciar ao mesmo tempo, cada uma em seu espaço isolado.
* **Resultado:** O paralelismo se torna observável e administrável, não apenas várias execuções soltas.

### 7. Dashboard e sessão tmux como centro de observação
* **Ponto central:** O `dashboard.sh` e a sessão tmux concentram a observação da wave em execução.
* **Como entrar:** Com `tmux attach -t <sessão>`, navega-se por um ambiente já estruturado, com dashboard e trilhas por feature, sem abrir várias janelas manuais na máquina.
* **Dashboard e windows:** O dashboard mostra quais features estão ativas e em que estado se encontram; as windows permitem inspecionar cada fluxo individualmente.
* **Ganho:** Concentra o monitoramento e reduz a fragmentação operacional.

### 8. Navegação entre features e inspeção do trabalho do agente
* **Trilhas separadas:** É possível alternar rapidamente entre F04, F07 e F12 para inspecionar progresso e comportamento.
* **Ganho prático:** Verificar análise, implementação e avaliação sem perder o contexto das outras execuções.
* **Sessão própria do Claude:** Quando a feature usa uma, a separação fica ainda mais forte, porque o agente principal e seus subagentes também podem ser observados.
* **Auditável em tempo real:** O paralelismo deixa de ser uma caixa-preta.

### 9. Paralelo do paralelo: agentes e subagentes
* **Múltiplos níveis:** Além de várias features em paralelo, cada feature pode conter uma sessão própria do Claude com agente principal, agente de implementação e agente de avaliação.
* **"Paralelo do paralelo":** A wave distribui features, e cada feature distribui subtarefas internas entre agentes.
* **Resultado:** Uma hierarquia de execução que amplia throughput sem exigir supervisão manual contínua.

### 10. Harness como camada de confiabilidade
* **Ferramentas mais sofisticadas não bastam:** Codex, Claude e Gemini tendem a incorporar workflows cada vez mais avançados, mas isso não elimina a necessidade de harness.
* **O que não é garantido:** Especificação gerada automaticamente, execução e validação padrão não asseguram que o resultado corresponda ao critério real do projeto.
* **Como o harness atua:** Reforça o comportamento esperado por meio de regras, documentação e validações explícitas, inclusive em arquivos como `CLAUDE.md`.
* **Sem essa camada:** O workflow pode ser automatizado, mas continua desalinhado com o que precisa ser entregue.

### 11. Ajuste contínuo do processo
* **Revisão dos ciclos:** A confiabilidade do fluxo depende de revisar continuamente os resultados.
* **Onde ajustar:** Quando uma execução falha, valida mal ou interpreta incorretamente a especificação, a correção deve acontecer nas instruções, na documentação e no próprio harness, não apenas na tentativa seguinte.
* **Mudança de mentalidade:** Em vez de agir como "babá de IA" em cada feature, melhora-se o sistema que orienta todas elas.
* **Efeito cumulativo:** Separar em waves, consolidar a observação no tmux e revisar o harness cria um processo cada vez mais forte.

## Aula 7: Resultado da execução

Esta aula ensina a ler o **resultado consolidado da wave**: ciclos por feature, PR criada, worktrees removidas ou preservadas e anomalias como o **soft fail**. Mostra também o que sustenta a execução por trás dos painéis, com **scripts**, arquivos auxiliares e o **dispatcher** encerrando sessões. Por fim, discute **quando vale paralelizar** e por que a velocidade depende de **revisão consciente** e **harness forte**.

---

### 1. Leitura do resultado consolidado da wave
* **O que mostra:** Quais features foram executadas, quantos ciclos cada uma precisou e qual foi o desfecho operacional da execução.
* **Apenas um ciclo:** Indica que a feature passou por implementação e avaliação sem exigir novas tentativas.
* **Ganho:** Reduz a necessidade de inspecionar cada sessão individualmente e concentra a decisão no nível da wave.

### 2. PR criada e limpeza automática do ambiente local
* **Após o sucesso:** Quando a execução termina bem e uma PR é criada, a skill pode remover automaticamente worktrees e branches locais associados àquela wave.
* **`WorkTree Preserves` vazio:** Indica que nada precisou ser preservado para inspeção posterior.
* **Por que limpar:** Com o resultado já publicado no GitHub, manter artefatos locais deixa de ser necessário na maioria dos fluxos.

### 3. Preservação de worktrees em caso de falha
* **Tendência:** Se a execução falha, trava ou não conclui corretamente, as worktrees são preservadas para análise posterior, em vez de apagadas.
* **Ganho:** Mantém o estado do ambiente onde o problema ocorreu, o que facilita depuração, revisão de arquivos e retomada manual.
* **Valor operacional:** Não está apenas em saber que houve falha, mas em manter evidência suficiente para investigar a causa.

### 4. Overrides, timeout e status operacional
* **`overrides applied` e `team timeout`:** Registram ajustes e condições de execução que influenciam o comportamento dos times paralelos.
* **Papel desses campos:** Não são o foco principal do resultado, mas ajudam a contextualizar por que uma wave terminou de determinada forma.
* **Dado crítico:** Continua sendo o status consolidado da wave, que informa se o fluxo avançou com sucesso, exigiu intervenção ou deixou resíduos para análise.

### 5. Soft fail com `idle stuck claude TUI`
* **O que é um `soft fail`:** Uma anomalia operacional que não impediu o sucesso funcional da wave.
* **`idle stuck claude TUI`:** Os times concluíram o trabalho e a PR foi aberta, mas a interface interativa do Claude não encerrou sozinha ao final do `Implement and Evaluate`.
* **O que isso mostra:** Sucesso de entrega e encerramento limpo de sessão são preocupações relacionadas, porém distintas.

### 6. Encerramento forçado das sessões pelo dispatcher
* **Como funciona:** Quando processos interativos permanecem abertos após a conclusão, o dispatcher pode enviar `/exit` para encerrar cada painel finalizado.
* **O que evita:** Sessões zumbis consumindo terminal, confundindo status ou permanecendo indefinidamente em execução aparente.
* **Coordenação central:** Aparece aqui como controle de ciclo de vida dos processos, não apenas como disparo inicial da execução.

### 7. Arquivos auxiliares e diretórios temporários da wave
* **Para que servem os arquivos:** Sustentar o dashboard, rastrear status e parametrizar a execução de uma wave específica.
* **Diretório `.wave-<nome>`:** Fica dentro de `WorkTrees` e não representa uma feature de negócio, mas infraestrutura operacional do fluxo.
* **O que conectam:** Scripts, estado de execução, portas, serviços e observabilidade em uma estrutura única.

### 8. Papel dos scripts no `Implement Evaluate Tmux`
* **O que os scripts suportam:** Dashboard, inspeção de portas, visualização de serviços e gerenciamento dos times em paralelo.
* **Por trás dos painéis:** A interface visível depende de uma camada de automação que organiza status e processos.
* **Valor da skill:** Não está só em abrir janelas, mas em manter coordenação operacional consistente durante toda a wave.

### 9. Quando paralelizar múltiplas features
* **Não é regra universal:** A escolha depende da qualidade do planejamento e do grau de independência entre as tarefas.
* **Quando favorece:** Em projetos com boa decomposição, por exemplo sob SDD ou outra metodologia que separe bem responsabilidades, executar tudo ao mesmo tempo pode reduzir o tempo total e deslocar o esforço humano para a revisão posterior.
* **Quando evitar:** Com incerteza alta ou feature que exige acompanhamento fino, uma execução isolada pode ser mais adequada.

### 10. Ganho de velocidade com revisão consciente e harness
* **O erro não some:** A execução paralela não elimina erro de IA, apenas muda o ponto onde o trabalho humano se concentra.
* **Novo foco:** Em vez de microgerenciar cada implementação, o fluxo favorece revisar resultados, identificar onde a IA falhou e ajustar o processo iterativamente.
* **Base da estratégia:** Continua sendo um harness forte, porque consistência operacional só aparece quando validação, automação e observabilidade sustentam o paralelismo.

## Aula 8: Considerações finais

O fechamento reforça que **Harness Engineering não se resume à skill**: o valor duradouro está no **sistema que cerca a automação**, com regras, artefatos, scripts e validações. O harness precisa **evoluir junto com os modelos**, equilibrando **controle e autonomia** sem excesso de detalhe. A confiança no processo vem da **maturidade**, construída por ciclos repetidos e revisão contínua, tanto em projetos **greenfield** quanto em codebases existentes.

---

### 1. Harness Engineering além da skill
* **Skill é só uma parte:** Ela é um mecanismo operacional dentro de um ambiente maior.
* **O que compõe o ambiente:** Regras, artefatos, scripts, validações e convenções que mantêm a execução dentro de um comportamento esperado.
* **Por que focar no ambiente:** Ferramentas específicas podem ser substituídas com o tempo, enquanto a necessidade de estruturar o trabalho do agente continua existindo.
* **Valor duradouro:** Está no sistema que cerca a automação, não no nome da ferramenta atual.

### 2. O harness como conjunto de artefatos e restrições
* **Elementos em conjunto:** O harness ganha consistência quando `AGENTS.md`, scripts, avaliação e PRD trabalham juntos.
* **Não é documentação acessória:** Contrato, especificação, plano e PRD delimitam escopo, reduzem ambiguidade e orientam a tomada de decisão do agente.
* **Coerência entre artefatos:** Quanto maior, menor a chance de desvio durante a implementação.
* **Moldura operacional:** O harness transforma intenção de produto em execução controlável.

### 3. Determinismo e gates como mecanismos de contenção
* **Função:** Scripts determinísticos e gates bloqueiam saídas claramente inadequadas antes que se propaguem pelo fluxo.
* **Limites verificáveis:** Não substituem a capacidade do modelo, mas impedem erros grosseiros e forçam correções quando o resultado foge do padrão esperado.
* **Importância em pipelines com agentes:** A velocidade de execução aumenta o custo de deixar desvios passarem.
* **Papel do harness:** Atua como uma camada de contenção e realinhamento.

### 4. Evolução conjunta entre modelo e harness
* **Nada é estático:** O harness muda porque os modelos também mudam.
* **Risco da rigidez:** Quando um modelo melhora, instruções excessivamente rígidas podem deixar de ajudar e passar a limitar decisões que o agente já tomaria com qualidade.
* **Consequência prática:** Skills, planos e regras precisam ser recalibrados periodicamente para equilibrar controle e autonomia.
* **Harness maduro:** Não é o mais detalhista possível, e sim o que impõe estrutura suficiente sem sufocar a capacidade do modelo.

### 5. Maturidade do projeto com IA
* **O que é:** O estágio em que regras, convenções e expectativas já estão claras o bastante para reduzir desvios recorrentes.
* **Como aparece:** O `AGENTS.md` fica mais sólido, o processo se estabiliza e os resultados da IA se tornam mais previsíveis.
* **De onde vem a confiança:** Não do otimismo, mas da repetição de ciclos em que o sistema produz saídas aceitáveis com menos correções.
* **Objetivo:** Transformar experimentação em processo confiável.

### 6. Greenfield versus codebase existente
* **Greenfield:** O caos inicial é maior, porque o harness e os padrões do sistema ainda precisam ser construídos quase do zero.
* **Codebase existente:** Mesmo sem um harness maduro, o código costuma carregar convenções, estruturas e decisões anteriores que servem como base para padronização.
* **Mudança do problema:** Em vez de inventar tudo, o trabalho passa a ser ler o sistema, identificar padrões úteis e incorporá-los ao harness.
* **Conclusão:** Começar com software já existente pode parecer mais complexo, mas frequentemente oferece mais apoio estrutural para orientar agentes.

### 7. Evolução contínua do processo
* **Revisão, não configuração definitiva:** É disso que depende a estabilidade do desenvolvimento com agentes.
* **O que o harness deve refletir:** Novas capacidades dos modelos, novos padrões da codebase e novos critérios de qualidade.
* **Ganho do processo incremental:** Reduz erro, aumenta previsibilidade e melhora a relação entre autonomia do agente e governança técnica.
* **Objetivo final:** Um ambiente em que a IA opere com liberdade suficiente para produzir bem, mas dentro de limites que preservem consistência.
