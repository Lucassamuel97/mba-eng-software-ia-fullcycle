# Módulo 6 - Projeto prático

## Sumário

- [Aula 1: Criação da Skill e Entrevista](#aula-1-criação-da-skill-e-entrevista)


## Aula 1: Criação da Skill e Entrevista

Esta aula mostra como criar uma skill do zero por meio de uma **entrevista conduzida pelo agente**, que parte do contexto real do projeto em vez de regras escritas sem referência. Uma instrução curta, o **codebase como evidência** e uma base mínima de código levam a um **primeiro draft** editável, que depois passa por refinamento iterativo. O agente acelera a formalização dos padrões, mas não substitui a **capacidade de decidir arquitetura**.

---

### 1. Entrevista guiada para criar a skill
* **Agente como condutor:** Criar uma skill do zero é mais eficiente quando o agente conduz uma entrevista a partir do contexto real do projeto.
* **Como funciona:** Você fornece uma instrução inicial curta e deixa o agente investigar o codebase, levantar perguntas e estruturar um primeiro rascunho.
* **O que evita:** Começar escrevendo regras manualmente, sem referência.
* **Menos ambiguidade:** As convenções passam a surgir do projeto existente, e não apenas de intenções genéricas.

### 2. Uso de uma skill pronta ou do Plan Mode
* **Duas formas de iniciar:** Usar uma skill pronta, como um entrevistador especializado, ou recorrer ao Plan Mode do agente.
* **Objetivo:** Provocar perguntas úteis sobre stack, separação de camadas, convenções e restrições, sem delegar a definição arquitetural ao acaso.
* **Resultado:** Uma solicitação ampla vira uma coleta estruturada de decisões técnicas.

### 3. Prompt inicial curto e específico
* **Instrução simples, mas delimitada:** O ponto de partida precisa indicar tecnologia, arquitetura e tipo de ajuda esperada.
* **Exemplo de pedido:** "Preciso criar uma skill para um projeto em TypeScript com Next.js, com back-end separado usando Clean Architecture e DDD, e preciso definir regras, convenções, anti-patterns e camadas."
* **Sinal suficiente:** Um pedido assim já permite que o agente comece a investigar.
* **O que define a qualidade:** A entrevista depende menos de um prompt longo e mais da presença de restrições concretas.

### 4. Codebase como fonte de contexto
* **Inspeção do projeto:** O agente melhora muito quando consegue ver a árvore de arquivos e identificar padrões reais.
* **Codebase como evidência:** Nomes de pastas, organização de módulos, convenções de implementação e artefatos existentes orientam as perguntas seguintes.
* **Ligação com a skill:** Como a skill é conhecimento operacional do projeto, isso evita que ela nasça desconectada da base que deveria governar.

### 5. Projetos de exemplo e scaffolding como aceleradores
* **Menor custo de definição:** Partir de um projeto de referência ou de um scaffolding já usado pela equipe reduz o esforço inicial.
* **Padrões já materializados:** Em vez de inventar padrões durante a entrevista, você expõe ao agente uma implementação com decisões arquiteturais e convenções de código.
* **Quando ajuda mais:** Na geração da primeira versão da skill, sem depender de memória ou de descrição manual excessiva.

### 6. Viés quando o projeto já contém uma skill madura
* **Resposta enviesada:** Se o repositório já possui uma skill completa, o agente parte de um contexto previamente estruturado.
* **Mudança de papel:** O processo continua válido, mas o agente deixa de descobrir padrões e passa a confirmar e expandir o que já está explícito.
* **Avaliação mais fiel:** Para testar a capacidade de entrevista, o ideal é um projeto que represente o domínio e a arquitetura, mas ainda não tenha uma skill consolidada.

### 7. Geração do primeiro draft
* **Ponto de fechamento:** Depois da sequência de perguntas, o agente propõe gerar a skill.
* **Não é a versão final:** O draft é uma base editável que organiza regras, convenções e restrições coletadas na entrevista.
* **Valor:** Transforma uma conversa longa em um artefato inicial coerente, pronto para refinamento manual.

### 8. Hello world como ponto de partida
* **Evitar o vazio inicial:** Ter um hello world ou uma base mínima do projeto já ajuda.
* **Sinais para o agente:** Mesmo uma estrutura simples indica stack, organização e estilo, o que melhora as perguntas e o draft gerado.
* **Recomendação:** Começar com algum código é melhor do que esperar que a skill surja sem nenhum contexto observável.

### 9. Refinamento iterativo da skill
* **Mais de uma interação:** A skill não fica pronta de uma única vez.
* **Processo:** Experimentar, editar, testar formulações e ajustar o conteúdo até que ele represente com precisão a forma como o projeto deve ser desenvolvido.
* **Por que é esperado:** A skill precisa capturar decisões operacionais reais, não apenas intenções abstratas.

### 10. Pré-requisito arquitetural
* **Limite da entrevista:** Ela ajuda a explicitar padrões, mas não substitui completamente a capacidade de decidir arquitetura.
* **Com visão prévia:** Se você já sabe como organizar camadas, responsabilidades e convenções, o agente acelera a formalização disso em uma skill.
* **Sem repertório mínimo:** O agente ainda pode apoiar o aprendizado, mas o resultado dependerá mais da qualidade das decisões arquiteturais construídas ao longo do processo.
