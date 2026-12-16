# Módulo 3 - Desenvolvimento paralelo com SDD

## Sumário

- [Aula 1: Integração entre features](#aula-1-integração-entre-features)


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
