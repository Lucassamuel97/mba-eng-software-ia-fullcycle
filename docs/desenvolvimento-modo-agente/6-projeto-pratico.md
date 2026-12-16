# Módulo 6 - Projeto prático

## Sumário

- [Aula 1: Criação da Skill e Entrevista](#aula-1-criação-da-skill-e-entrevista)

- [Aula 2: SKILL.md e Referências](#aula-2-skillmd-e-referências)

- [Aula 3: Scaffolding e scripts na skill](#aula-3-scaffolding-e-scripts-na-skill)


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

## Aula 2: SKILL.md e Referências

Esta aula detalha o conteúdo de uma `skill.md` voltada ao **back-end**, que transforma **Clean Architecture com DDD tático** em instruções acionáveis para a geração de código. O documento principal concentra camadas, regras de importação, esqueleto de pastas e **regras invioláveis**, enquanto o aprofundamento fica em referências consultadas por **Progressive Disclosure**. A skill orienta, mas precisa de `gates` e `scaffolding` para formar um sistema de controle robusto.

---

### 1. Escopo da skill no back-end
* **Limitação deliberada:** Uma `skill.md` pode cobrir só uma parte do sistema quando o projeto é maior que um único componente.
* **Foco da aula:** O escopo fica restrito ao back-end, mesmo que a aplicação também tenha front-end e esteja organizada em monorepo.
* **Por que delimitar:** Reduz ambiguidade para o agente e evita que regras arquiteturais de um contexto contaminem outro.
* **Efeito:** Em vez de governar o sistema inteiro com um único documento, a skill orienta com precisão o espaço onde realmente precisa atuar.

### 2. Arquitetura tática como instrução operacional
* **Do conceito à ação:** O valor está em transformar Clean Architecture com DDD tático em instruções acionáveis para geração de código.
* **Camadas explícitas:** A skill descreve domínio, aplicação/use cases, infra e `composition root`, além do papel de cada uma no fluxo da requisição.
* **Mapa operacional:** O agente sabe onde criar arquivos, onde resolver dependências e onde conectar o mundo externo.
* **Concretude reduz improviso:** Quanto mais concreta a organização, menor a chance de a IA improvisar uma estrutura incompatível com o projeto.

### 3. Regras de importação entre camadas
* **Restrições explícitas:** As dependências entre camadas precisam ser escritas, não apenas assumidas.
* **Domínio:** Não pode importar `use case`, `infra` ou `config`.
* **Aplicação:** Importa somente do domínio.
* **Guardrails arquiteturais:** Essas regras impedem inversões indevidas de dependência e orientam o agente antes do erro, em vez de apenas documentar a arquitetura depois.
* **Efeito prático:** Preservam o isolamento de responsabilidades e mantêm o desenho coerente ao longo da evolução do código.

### 4. Esqueleto de pastas e fluxo de criação
* **Menor custo de decisão:** Um esqueleto claro de pastas e arquivos reduz o que o agente precisa decidir em cada tarefa.
* **Lógico e físico conectados:** Mostrar o fluxo da requisição junto com a estrutura física liga a arquitetura lógica à organização concreta do repositório.
* **Criação incremental:** O agente deixa de inferir onde cada artefato deveria nascer.
* **Papel da estrutura:** Ela vira parte da execução, não apenas da documentação.

### 5. Regras invioláveis como contrato do projeto
* **De preferência a contrato:** Um conjunto de regras invioláveis define como as coisas devem funcionar no projeto.
* **Bloco fechado de decisões:** O agente não depende de interpretação contextual a cada geração.
* **Quando é útil:** Em convenções que não podem ser flexibilizadas, como responsabilidades por camada, nomenclatura e limites de acoplamento.
* **Consequência:** Uma produção mais previsível e menos sujeita a deriva arquitetural.

### 6. Exemplos curtos e referências profundas
* **Exemplos pequenos:** Dentro da `skill.md`, servem para ancorar a aplicação das regras sem inflar o documento principal.
* **Amostras suficientes:** Uma entidade rica, o uso de `value objects`, a forma de um `use case`, a estrutura de um `handler` e os sufixos de arquivos orientam a geração inicial.
* **Aprofundamento fora do arquivo principal:** Os detalhes são deslocados para referências específicas.
* **Ganho da separação:** A skill continua legível e preserva o acesso a detalhes quando eles forem necessários.

### 7. Responsabilidade de validação por camada
* **Validação distribuída:** Cada camada valida conforme sua responsabilidade arquitetural.
* **Definição na skill:** Em vez de uma regra genérica, ela indica quem valida o quê e em qual ponto do fluxo.
* **O que evita:** Duplicação, omissão e mistura de regras de negócio com checagens de borda.
* **Efeito no agente:** Reduz decisões implícitas e melhora a consistência entre `queries`, `use cases` e componentes de entrada.

### 8. Índice de referências e Progressive Disclosure
* **Consulta sob demanda:** O índice de referências organiza o conhecimento complementar.
* **Arquivos especializados:** Modelagem de domínio, tratamento de erro, hierarquia e demais detalhes ficam fora da `skill.md`, e a IA os acessa conforme a necessidade.
* **Custo de contexto:** Com Progressive Disclosure, o agente carrega primeiro as regras gerais e só expande para documentos profundos quando a tarefa exigir.
* **Resultado:** Um núcleo curto, com cerca de 400 linhas, conectado a uma base de conhecimento mais ampla.

### 9. Skill curta, base extensa
* **Curta não é pouca orientação:** Significa que a orientação principal foi separada do conteúdo de referência.
* **Documento central:** Concentra regras gerais e um índice navegável para os demais arquivos, equilibrando clareza e profundidade.
* **Mais sustentável:** Facilita manutenção e consulta seletiva em comparação com um arquivo único e gigantesco.
* **Efeito no agente:** Resumo operacional com referências modulares tende a produzir decisões mais consistentes.

### 10. Limite da skill dentro do Harness Engineering
* **Não garante tudo sozinha:** A skill é a camada operacional de orientação e resolve uma parte importante do problema, mas não ele inteiro.
* **Falhas de inferência:** Alguns erros surgem da própria inferência da IA e exigem mecanismos complementares, como `gates` e `scaffolding`.
* **Divisão de papéis:** A skill orienta; os `gates` verificam; o `scaffolding` restringe e acelera a criação dentro de trilhos já preparados.
* **Trabalho em conjunto:** O sistema de controle fica mais robusto quando esses elementos são combinados.

## Aula 3: Scaffolding e scripts na skill

Esta aula mostra a skill deixando de ser apenas orientação para incorporar **automação executável**. Com uma pasta `scripts` e um **scaffold interativo**, ela dá à IA meios concretos de gerar o esqueleto do projeto, instalar dependências e preparar o ambiente. O resultado é uma **fundação padronizada** antes de qualquer regra de negócio, o que torna a skill um componente efetivo do **harness**.

---

### 1. Templates e scaffold como ponto de partida
* **Camada operacional:** A skill pode apontar para um template pronto ou acionar um scaffold básico que gera o esqueleto inicial do projeto.
* **O que evita:** Começar de um diretório vazio e repetir decisões na criação de novos serviços.
* **Nem sempre compensa:** O custo de padronização só se justifica quando a estrutura precisa ser reaplicada com frequência, inclusive em escala de equipe.

### 2. Scripts dentro da skill
* **Skill autocontida:** Ela pode incluir uma pasta `scripts` com utilitários executáveis, em vez de depender apenas de instruções textuais em `skill.md`.
* **Ponto de entrada:** Um arquivo como `scaffolding.sh` recebe a chamada e delega a lógica mais detalhada para um script em JavaScript.
* **Separação de partes:** Dividir shell script, argumentos, nomes e comandos evita um único arquivo grande e facilita manutenção, leitura e evolução do fluxo.

### 3. Fluxo interativo de geração do projeto
* **Perguntas objetivas:** O scaffold pode conduzir a criação do projeto perguntando sobre:
  - nome da aplicação;
  - uso da pasta atual ou de uma nova pasta;
  - inclusão de back-end e front-end;
  - ativação de Prisma;
  - instalação de dependências;
  - execução de gates;
  - inicialização do Git.
* **Entradas explícitas:** Decisões arquiteturais e operacionais recorrentes deixam de ficar implícitas para a IA inferir.
* **Resultado:** Um bootstrap reproduzível, com menos ambiguidade e menor risco de esquecer etapas importantes.

### 4. Execução direta ou mediada pela IA
* **Execução manual:** O script pode ser chamado por um caminho como `.claude/skills/clean-arc/scripts/scaffolding.sh`, mas esse não é o ponto central.
* **Execução pelo agente:** A mesma ação pode ser delegada, pedindo que o agente execute o scaffold para criar a base do projeto.
* **Diferença importante:** A skill não serve apenas para documentar como fazer, mas para dar à IA meios concretos de fazer.

### 5. Skill como parte do harness
* **Além da orientação:** A skill, que é a camada operacional do projeto, passa a incorporar automação executável.
* **Componente efetivo:** Com isso, torna-se parte do harness.
* **Conjunto completo:** Ao reunir instruções, referências e scripts, ela cria um ambiente em que a IA prepara o terreno antes de escrever código de negócio.

### 6. Base pronta antes do desenvolvimento
* **Fundação primeiro:** O projeto precisa de uma base consistente antes de regras de negócio, DDD e implementação funcional.
* **O que o scaffold entrega:** Instala dependências, organiza arquivos e deixa o ambiente pronto para os próximos scripts, como `scripts/init`.
* **Consequência prática:** O desenvolvimento começa sobre uma fundação padronizada, e não sobre decisões improvisadas a cada novo projeto.
