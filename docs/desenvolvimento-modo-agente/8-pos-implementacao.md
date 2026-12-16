# Módulo 8 - Pós implementação

## Sumário

- [Aula 1: Especificando login para implementação](#aula-1-especificando-login-para-implementação)


## Aula 1: Especificando login para implementação

Esta aula especifica a feature de **autenticação** (feature 02) a partir do **PRD**, gerando três artefatos com responsabilidades distintas: `spec`, `plan` e `contract.md`. A especificação alimenta uma skill que encadeia **implementação e avaliação no mesmo ciclo**. O destaque é o **contrato**, que define serviços, dados iniciais, **gates de qualidade** e cobertura do PRD, tornando o escopo verificável de ponta a ponta.

---

### 1. Ciclo de especificação com implementação e avaliação no mesmo fluxo
* **Especificação tradicional:** A feature pode ser especificada com o Spec Writer e, em seguida, executada por uma skill que encadeia implementação e avaliação.
* **Segundo agente em sequência:** Um segundo agente é acionado logo após a implementação, o que reduz a necessidade de reiniciar manualmente a validação.
* **Resultado prático:** O processo fica mais contínuo: gerar, implementar e avaliar funcionam como partes conectadas da mesma execução.

### 2. Geração da feature a partir do PRD
* **Ponto de partida:** Continua sendo o PRD associado a uma feature específica, aqui a feature 02.
* **Artefatos distintos:** A saída é organizada em `spec`, `plan` e `contract.md`, cada um com uma responsabilidade clara.
* **Camadas complementares:** A separação permite tratar requisitos, plano de execução e condições de validação como camadas da mesma entrega.

### 3. Especificação técnica do sistema de autenticação
* **Foco da especificação:** Back-end e modelagem mais estruturada, próxima de uma abordagem DDD-like com Clean Architecture.
* **Decisões que mostram isso:** Tratar `UserId` como value object, normalizar e-mail e explicitar regras ligadas a password.
* **Nível de restrição opcional:** Esse rigor não é obrigatório em todos os contextos.
* **Influência da skill:** Ela pode induzir um estilo arquitetural mais rigoroso, que depois pode ser ajustado conforme a necessidade do projeto.

### 4. Plano de ação em estágios
* **Organização do `plan`:** Divide a implementação em pré-requisitos e estágios sucessivos, distribuindo as tarefas ao longo da execução.
* **Na autenticação:** A divisão separa construção de domínio, integração, páginas web e verificação, sem misturar responsabilidades.
* **Ganho das etapas explícitas:** Fica mais fácil acompanhar progresso, dependências e pontos de validação.

### 5. Contrato como base operacional do Harness
* **Papel do `contract.md`:** Define as condições concretas para que implementação e avaliação ocorram de forma reproduzível.
* **`Runtime Services`:** Lista os serviços esperados, como Fastify, Next.js e Postgres.
* **Dados iniciais:** Inclui os dados necessários para o cenário de teste.
* **Além do que construir:** O contrato também informa em que ambiente a solução deve rodar e com quais dependências o evaluator deve contar.

### 6. Dados de seed e preparação do teste
* **Dados específicos:** O contrato pode incluir, por exemplo, um usuário inicial chamado Alice, com nome e e-mail definidos.
* **Pré-condições operacionais:** Esses dados fazem os testes começarem em um estado conhecido.
* **Menos ambiguidade na avaliação:** O agente que valida a feature sabe exatamente quais registros e configurações devem existir antes da execução.

### 7. Gates de qualidade e cobertura do PRD
* **Gates explícitos:** O contrato lista os gates de qualidade que precisam ser executados, consolidando a validação como parte formal da entrega.
* **Nada implícito:** O fluxo declara quais verificações devem rodar e quais partes do PRD precisam estar cobertas.
* **Especificação próxima da qualidade:** A definição da feature já inclui os critérios objetivos de aceitação.

### 8. Escopo funcional coberto pelo contrato
* **API HTTP:** Registro, login, logout e consulta do usuário na sessão atual.
* **Interface:** Páginas de registro e login, além de logout e autenticação na UI.
* **Testes E2E:** Cobrem o fluxo completo: registrar, entrar, autenticar e sair.
* **Resultado:** A feature deixa de ser apenas uma descrição funcional e passa a carregar um escopo verificável de ponta a ponta.
