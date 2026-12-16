# Módulo 10 - Paralelização e tmux

## Sumário

- [Aula 1: Skill para paralelização independente](#aula-1-skill-para-paralelização-independente)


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
