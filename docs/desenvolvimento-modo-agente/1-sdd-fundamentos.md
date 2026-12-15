# Módulo 1 - SDD - Fundamentos

## Sumário

- [Aula 1: Introdução a SDD](#aula-1-introdução-a-sdd)


## Aula 1: Introdução a SDD

Aula de **abertura** da disciplina. Apresenta o **Spec-Driven Development (SDD)** como a abordagem em que especificações deixam de ser artefatos de apoio e passam a **orientar diretamente a geração do sistema** por um agente de IA. Separa o ato de **especificar** do ato de **controlar o agente** (boundaries e harness), justifica começar pelas especificações e antecipa dois pontos do módulo: o uso de **skills próprias** no lugar de um framework e as **dores recorrentes** de quem adota SDD.

---

### 1. SDD como geração de sistemas a partir de especificações
* **Especificação como insumo:** Especificações e documentações deixam de ser apenas apoio e passam a orientar diretamente a geração do sistema.
* **Foco central:** Transformar intenção, regras e estrutura em insumos utilizáveis por um agente de desenvolvimento com IA.
* **Deslocamento de esforço:** Parte do trabalho sai da implementação manual e vai para a **qualidade da definição** do que deve ser construído.
* **Efeito de uma boa spec:** Reduz ambiguidade e melhora a previsibilidade do resultado gerado.

### 2. A zona cinzenta entre especificar e controlar o processo
* **Duas coisas diferentes:** Escrever especificações é uma coisa; controlar o comportamento do agente que as executa é outra.
* **Boundaries e harness:** São o conjunto de restrições, proteções e mecanismos de contenção colocados em volta do agente e do ambiente para limitar **escopo, risco e liberdade operacional**.
* **SDD não é só governança:** Primeiro é preciso entender como especificar bem; depois, como cercar a execução com controles adequados.
* **Risco da confusão:** Sem essa separação, é fácil confundir **qualidade de especificação** com **qualidade de contenção**.

### 3. Foco inicial nas especificações, não nas restrições
* **Isolar o problema principal:** Como estruturar especificações capazes de produzir software de forma consistente.
* **Boundaries e harness ficam para depois:** São deixados de lado temporariamente para concentrar a atenção no formato, no conteúdo e no racional dos documentos gerados.
* **Por que isolar:** Reduz interferências conceituais e permite avaliar o valor da especificação em si.
* **Camada complementar:** Com esse núcleo claro, os mecanismos de controle passam a fazer mais sentido.

### 4. SDD é amplo e depende do contexto de trabalho
* **Não é protocolo único:** Não existe um processo fechado; SDD varia conforme o fluxo do desenvolvedor, da equipe e da empresa.
* **O que muda entre contextos:** O nível de detalhe da especificação, a forma de decompor requisitos e o papel da IA no ciclo de entrega.
* **Vantagem da flexibilidade:** Permite adaptar a abordagem ao ambiente real de desenvolvimento, em vez de forçar um modelo rígido.
* **Consequência:** Boas práticas devem ser entendidas como **princípios operacionais**, não como receita universal.

### 5. Skills próprias evitam dependência de framework
* **Encapsular o fluxo:** Uma forma prática de explorar SDD sem ficar preso a um framework específico é colocar o fluxo em skills próprias.
* **O que as skills fazem:** São mecanismos reutilizáveis que orientam a geração de documentos, padronizam interações com a IA e criam exemplos controlados do processo.
* **Ganho:** Facilita replicação, adaptação e experimentação no fluxo de trabalho de cada equipe.
* **Controle explícito:** Em vez de depender da convenção de uma ferramenta externa, o time define como quer especificar.

### 6. O valor está na estrutura e no racional da especificação
* **Gerar texto não é o ganho:** Produzir documentação com IA pode ser demorado e parecer repetitivo; o valor não está no ato mecânico.
* **Ponto decisivo:** Compreender a **estrutura** da especificação e o **racional** que sustenta cada parte do documento.
* **Spec útil:** Organiza intenção, escopo e critérios para que o agente opere com menos ambiguidade.
* **Volume × instrumento:** Sem esse entendimento, a documentação vira volume; com ele, vira instrumento de construção.

### 7. Dores recorrentes no uso de SDD
* **Origem das dificuldades:** Aparecem ao tentar converter conhecimento implícito em instruções explícitas e operáveis.
* **O que degrada o resultado:** Ambiguidade, excesso de liberdade na interpretação e falta de consistência entre documentos.
* **Por que entender as dores:** Ajuda a antecipar problemas antes da execução e a adaptar a abordagem ao ambiente de trabalho.
* **Resultado:** Um processo menos dependente de tentativa e erro.
