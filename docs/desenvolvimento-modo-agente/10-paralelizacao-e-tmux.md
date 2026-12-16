# Módulo 10 - Paralelização e tmux

## Sumário

- [Aula 1: Skill para paralelização independente](#aula-1-skill-para-paralelização-independente)

- [Aula 2: Wrapper em cima do implement-and-evaluate](#aula-2-wrapper-em-cima-do-implement-and-evaluate)

- [Aula 3: Waves e consolidação de resultados](#aula-3-waves-e-consolidação-de-resultados)

- [Aula 4: Entendendo tmux](#aula-4-entendendo-tmux)

- [Aula 5: Tmux combinado com a skill](#aula-5-tmux-combinado-com-a-skill)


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
