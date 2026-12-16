# Módulo 10 - Paralelização e tmux

## Sumário

- [Aula 1: Skill para paralelização independente](#aula-1-skill-para-paralelização-independente)

- [Aula 2: Wrapper em cima do implement-and-evaluate](#aula-2-wrapper-em-cima-do-implement-and-evaluate)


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
