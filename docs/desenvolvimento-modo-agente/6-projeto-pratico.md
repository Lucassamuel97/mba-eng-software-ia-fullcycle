# Módulo 6 - Projeto prático

## Sumário

- [Aula 1: Criação da Skill e Entrevista](#aula-1-criação-da-skill-e-entrevista)

- [Aula 2: SKILL.md e Referências](#aula-2-skillmd-e-referências)

- [Aula 3: Scaffolding e scripts na skill](#aula-3-scaffolding-e-scripts-na-skill)

- [Aula 4: AGENTS.md](#aula-4-agentsmd)

- [Aula 5: Gates do Projeto](#aula-5-gates-do-projeto)

- [Aula 6: Gates do projeto e scripts de inicialização](#aula-6-gates-do-projeto-e-scripts-de-inicialização)

- [Aula 7: Guidelines de UI](#aula-7-guidelines-de-ui)

- [Aula 8: Tokens e Design System](#aula-8-tokens-e-design-system)

- [Aula 9: Design System e AGENTS.md](#aula-9-design-system-e-agentsmd)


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

## Aula 4: AGENTS.md

Esta aula trata o `AGENTS.md` (e o `CLAUDE.md`) como a **camada operacional do projeto**, o ponto de entrada que diz aos agentes como trabalhar naquele repositório. O arquivo nasce do scaffolding como **baseline** e é refinado com instruções explícitas de ambiente, **Quality Gates**, convenções mensuráveis, regras de teste, topologia do monorepo e isolamento de banco. A ideia comum a todas as seções é **reduzir a inferência do agente** com regras claras e verificáveis.

---

### 1. AGENTS.md e CLAUDE.md como camada operacional do projeto
* **Pontos de entrada:** `AGENTS.md` e `CLAUDE.md` são os pontos de entrada operacionais para diferentes agentes e plataformas.
* **Link simbólico:** A prática recomendada é fazer um arquivo apontar para o outro, preservando o mesmo conteúdo para ferramentas que esperam nomes diferentes.
* **O que evita:** Duplicação, instruções divergentes e o risco de um agente seguir regras desatualizadas enquanto outro usa uma versão diferente.

### 2. O arquivo gerado pelo scaffolding é uma base, não uma versão final
* **Baseline operacional:** O arquivo inicial criado no scaffolding já traz instruções úteis, mas não deve ser tratado como definitivo.
* **Refinamento contínuo:** Ele evolui conforme surgem necessidades reais, ambiguidades de comportamento do agente e novas restrições técnicas.
* **Utilidade:** Acelera a padronização sem exigir escrita manual de tudo desde o início.

### 3. Instruções de ambiente precisam ser explícitas
* **Seção `environment`:** Deve dizer com clareza como subir, parar e limpar o ambiente local, por exemplo com `init.sh`, `stop.sh` e rotinas de reset de estado.
* **Motivo:** O agente precisa executar o projeto de forma previsível, sem inferir comandos nem improvisar scripts alternativos.
* **Efeito:** Quanto mais determinística a seção, menor a chance de falhas por ambiente mal inicializado ou processos órfãos.

### 4. Reaproveitar a skill de back-end evita validações paralelas
* **Reuso obrigatório:** O `AGENTS.md` deve instruir o agente a usar os linters e `self-audit gates` já providos pela Clean Architecture Skill.
* **Foco da regra:** Não é explicar a skill novamente, e sim impedir mecanismos paralelos de validação que competem com o padrão do projeto.
* **Risco:** Quando cada agente inventa seus próprios scripts, a validação deixa de ser consistente e o Harness perde previsibilidade.

### 5. Quality Gates transformam regras em verificação executável
* **De texto a autovalidação:** Com `Quality Gates`, as exigências do projeto passam a orientar a autovalidação da IA.
* **Objetivo:** Fazer o agente checar se está obedecendo exatamente às regras desejadas antes de considerar a tarefa concluída.
* **Por que é central:** Reduz a dependência de revisão manual para detectar desvios repetitivos de arquitetura, estilo ou processo.

### 6. Convenções de código precisam ser objetivas e mensuráveis
* **Regras explícitas:** Manter arquivos com menos de 400 linhas, seguir SOLID e respeitar o Single Responsibility Principle funcionam melhor quando estão escritos no arquivo operacional.
* **Consequência prática:** O agente quebra responsabilidades cedo, em vez de concentrar comportamento demais em um único arquivo.
* **Nomenclatura buscável:** Também entram convenções voltadas à buscabilidade do codebase, como preferir nomes fáceis de localizar com `grep`.

### 7. Testes de front-end podem restringir deliberadamente a ferramenta
* **Ferramenta definida:** Para navegação e validação de interface, a instrução é usar Playwright CLI por meio da skill correspondente.
* **O que fica de fora:** O Playwright "normal" e a geração de estrutura E2E dedicada.
* **Motivo:** A restrição não é cosmética; ela força um caminho mais rápido e mais alinhado ao fluxo operacional escolhido para o projeto.
* **Redundância intencional:** Quando a ferramenta padrão já foi decidida, o arquivo precisa ser redundante o suficiente para bloquear recaídas para alternativas indesejadas.

### 8. Regras de teste de back-end devem orientar comportamento automático
* **Exigências básicas:** Cada nova função vem acompanhada de teste, bugs corrigidos geram testes de regressão e dependências externas são mockadas.
* **Qualidades dos testes:** Devem ser independentes, repetíveis, autovalidáveis e oportunos.
* **Efeito:** O agente produz uma suíte confiável, em vez de testes frágeis ou acoplados ao ambiente.
* **Valor da seção:** Converte boas práticas em exigências operacionais explícitas.

### 9. O AGENTS.md precisa descrever a topologia real do monorepo
* **Estrutura declarada:** Se o projeto é um monorepo com `apps/web` para Next.js 16 e `apps/backend` para o back-end, isso deve aparecer claramente no arquivo.
* **Arquivos de pacote:** Também deve constar a existência de `package.json` por aplicação e, possivelmente, de um arquivo raiz agregador.
* **Uso pelo agente:** Decidir onde instalar dependências, onde executar scripts e como interpretar o namespace do repositório.
* **Sem essa topologia:** O agente tende a inferir uma estrutura genérica e errar o contexto de execução.

### 10. Banco por branch isola trabalho paralelo
* **Um banco por branch:** Criar um banco de dados novo para cada branch evita que mudanças de uma linha de trabalho contaminem outra.
* **Uso com `worktree`:** Múltiplas cópias do repositório podem coexistir ao mesmo tempo sem disputar o mesmo estado persistido.
* **Postgres em container:** Mesmo que o projeto não use Docker integralmente, faz sentido declarar que o Postgres local roda em container, se essa for a realidade operacional.

### 11. Instruções específicas de framework reduzem inferência errada
* **Caso do Next.js 16:** Vale manter uma observação explícita de que a versão atual exige consulta à documentação correta, porque o agente pode confundir comportamentos com versões anteriores.
* **Correção de contexto:** A nota não ensina Next.js do zero, mas evita que o agente aplique conhecimento defasado.
* **Quando é útil:** Enquanto o ecossistema ainda estiver se estabilizando no modelo do framework, esse lembrete reduz erros recorrentes.

## Aula 5: Gates do Projeto

Esta aula apresenta os **gates determinísticos**, verificações automáticas que passam ou falham sem depender da interpretação do LLM nem de julgamento humano. Cada gate cobre um tipo de problema: **TSC** para tipos, **ESLint** para warnings, **Dependency Cruiser** e **Check Architecture** para arquitetura, **testes** para comportamento e **Knip** para código morto. Reunidos em um **ponto único de entrada**, eles viram feedback de baixo custo para o agente corrigir o próprio trabalho.

---

### 1. Gates determinísticos
* **Resultado objetivo:** São verificações automáticas que ou passam ou falham.
* **O que validam:** Regras que não dependem de interpretação do LLM nem de julgamento humano, como compilação, imports proibidos ou testes quebrados.
* **Em projetos com agentes:** Criam um mecanismo confiável para impedir que alterações avancem quando violam requisitos mínimos do codebase.

### 2. Papel dos gates no fluxo com agentes
* **Critérios explícitos:** O projeto precisa reagir às mudanças no código sem avaliações subjetivas como "parece bom".
* **Expectativas executáveis:** Em vez de confiar que o agente manterá sozinho os padrões arquiteturais e de qualidade, os gates transformam essas expectativas em checagens.
* **Ganho:** Reduzem o desvio gradual no código e evitam gastar tokens com problemas que scripts determinísticos poderiam detectar.

### 3. TSC como gate de contrato
* **Validação de tipos:** O TSC verifica o código do ponto de vista de tipos sem exigir um build completo.
* **O que detecta:** Incompatibilidades entre interfaces e implementações, contratos quebrados e inconsistências entre camadas que ainda não apareceram em runtime.
* **Primeira barreira:** Por ser o gate mais básico, é a primeira proteção contra regressões estruturais no TypeScript.

### 4. ESLint com tolerância zero a warnings
* **Além do estilo:** O ESLint deixa de ser apenas uma ferramenta de estilo quando warnings passam a quebrar o gate.
* **O que impede:** Pequenos desvios que se acumulam até virar degradação sistêmica, algo especialmente comum quando agentes iteram rapidamente sobre o código.
* **Regra prática:** Se há warning, há falha, e o feedback precisa ser tratado imediatamente.

### 5. Dependency Cruiser para proteger fronteiras arquiteturais
* **O que verifica:** Se as importações respeitam as fronteiras da Clean Architecture entre domínio, aplicação e infraestrutura.
* **Ponto central:** Violações arquiteturais podem compilar normalmente e ainda assim corromper o desenho do sistema.
* **Papel:** Atua como guardião das dependências entre módulos e detecta acoplamentos indevidos no momento em que surgem.

### 6. Check Architecture para regras específicas do projeto
* **Além das importações:** Nem toda regra arquitetural pode ser expressa apenas como "quem pode importar quem".
* **Script customizado:** Um `Check Architecture`, escrito em TypeScript, permite codificar restrições particulares do projeto.
* **Exemplos de restrição:** Limitar `process.env` ao `env.ts`, concentrar o composition root em `main.ts` ou proibir `try-catch` direto em handlers.
* **Por que existe:** Convenções críticas do projeto precisam virar regra executável, não apenas documentação.

### 7. Testes automatizados como gate de comportamento
* **Limite dos outros gates:** Compilação, lint e arquitetura validam estrutura, mas não garantem que o sistema continue se comportando corretamente.
* **Função dos testes:** Verificar regressão funcional e confirmar que implementações novas atendem ao comportamento esperado, dentro do nível de cobertura adotado.
* **O que capturam:** Os casos em que a estrutura está correta e o comportamento está errado.

### 8. Knip e detecção de código morto
* **O que procura:** Exports não usados, arquivos órfãos, dependências obsoletas e tipos sem referência.
* **Origem no fluxo com agentes:** O problema aparece quando uma abordagem é iniciada, abandonada e deixa resíduos no repositório.
* **Ganho:** Mantém o projeto enxuto e reduz a chance de o agente ou o time interagir com artefatos que já não participam do sistema real.

### 9. Orquestração em um ponto único de entrada
* **Script único:** Executar todos os gates por um arquivo como `runGate.mjs` transforma verificações isoladas em um pipeline explícito.
* **Rotina mais simples:** Elimina a necessidade de lembrar comandos dispersos e padroniza a ordem de execução.
* **Ganho maior:** O projeto passa a ter uma interface única para validação completa.

### 10. Gates como mecanismo de feedback para o agente
* **Erro como insumo:** Quando o agente implementa uma feature e o gate falha, o erro retornado serve diretamente para a correção.
* **Mais do que bloquear:** O gate informa exatamente qual regra foi violada e permite uma nova iteração guiada por evidência concreta.
* **Parte do harness:** Os gates restringem o espaço de ação do agente com feedback determinístico e de baixo custo.

## Aula 6: Gates do projeto e scripts de inicialização

Esta aula amplia a noção de gate: além de lint, testes e arquitetura, os gates assumem um **papel operacional** de preparar o ambiente e impedir estados inválidos. Um **script de `init` adaptativo** detecta a infraestrutura disponível, isola o **banco por WorkTree** e escolhe **portas livres**, o que viabiliza execuções paralelas. Esses scripts podem ser gerados com IA, desde que a **intenção seja bem especificada** e o resultado, revisado.

---

### 1. Gates como automação operacional do projeto
* **Papel ampliado:** Gates não servem apenas para lint, testes e validação arquitetural; também preparam o ambiente, impedem estados inválidos e reduzem atritos em cenários paralelos.
* **Objetivo no back-end:** Ao concentrar Prisma, scripts, Dependency Cruiser, ESLint e outros validadores, transformar regras do projeto em verificações executáveis.
* **Ganho:** Menos dependência de memória individual e um harness mais previsível.

### 2. Geração assistida de scripts e configurações
* **Sem domínio completo:** Criar gates e scripts de controle não exige conhecer a fundo cada biblioteca ou ferramenta envolvida.
* **Ponto central:** Saber qual comportamento o projeto precisa e usar a IA para produzir a implementação inicial, revisando e iterando até que fique aceitável.
* **Onde se aplica:** `init`, `stop`, limpeza de banco, prevenção de conflito de porta e validações auxiliares.
* **De onde vem a qualidade:** Menos de escrever tudo manualmente e mais de especificar bem a intenção e revisar o resultado.

### 3. Boilerplate como fonte das regras
* **Referência concreta:** A estrutura inicial do projeto, vinda do scaffolding e do `hello world`, serve de base para os gates.
* **Como funciona:** Você fornece imports, organização de pastas e convenções desejadas, e as ferramentas passam a barrar desvios em relação a esse padrão.
* **Exemplo:** O Dependency Cruiser não inventa a arquitetura; ele formaliza a que já foi materializada no boilerplate.
* **Origem da regra:** Ela nasce da estrutura real do projeto e é refinada por iteração.

### 4. Script de inicialização adaptativo
* **Detecta o ambiente:** Um script de `init` robusto não apenas sobe dependências; ele escolhe a estratégia compatível com o que encontra.
* **Escolha do Postgres:** Se houver Postgres disponível na máquina ou no ambiente remoto, o script pode reutilizá-lo; se não houver, tenta usar Docker Compose, conforme a infraestrutura disponível.
* **Por que importa:** O mesmo projeto pode rodar localmente com containers e, em outro contexto, executar em cloud sem Docker.
* **Valor:** Encapsular essas decisões operacionais para que a inicialização continue consistente.

### 5. Isolamento de banco por WorkTree ou branch
* **Problema:** Quando múltiplos branches ou WorkTrees executam o mesmo projeto em paralelo, compartilhar o banco de dados cria interferência entre execuções.
* **Solução:** Derivar um banco distinto para cada WorkTree, isolando estado e evitando que uma execução contamine outra.
* **Uso com agentes:** É especialmente útil com tarefas simultâneas, porque cada contexto passa a ter seu próprio espaço de persistência.
* **Resultado:** Menos concorrência acidental e menos depuração de efeitos colaterais.

### 6. Alocação dinâmica de portas
* **Problema recorrente:** Há conflito de porta quando várias instâncias do projeto sobem ao mesmo tempo.
* **Comportamento do script:** Em vez de falhar imediatamente, ele verifica qual porta já está em uso e seleciona a próxima disponível para aquela execução.
* **Efeito:** Um erro operacional comum vira uma decisão automática do ambiente.
* **Em fluxos paralelos:** Reduz intervenção manual e evita bloqueios desnecessários.

### 7. Scripts como parte do harness
* **Extensão dos gates:** Os scripts de inicialização ampliam o mecanismo formado pelos quality gates e pelo papel operacional da skill.
* **Gate preventivo:** Um `init` simples pode validar branch, dependências disponíveis, portas e isolamento de banco antes de liberar a execução.
* **Noção ampliada:** O gate deixa de ser apenas verificação estática e passa a coordenar condições seguras de execução.
* **Impacto:** Em harness engineering, esse tipo de automação é uma das peças que mais aumentam reuso e confiabilidade.

### 8. Linguagem de implementação é detalhe
* **Escolha livre:** Os scripts podem ser escritos em shell script, TypeScript ou outra linguagem adequada ao contexto do time.
* **O que importa mais:** A existência de automações confiáveis para inicialização e controle de ambiente.
* **Sem obrigação de shell:** Se a equipe mantém, revisa e evolui melhor em TypeScript, pode usar TypeScript.
* **Critério correto:** Capacidade de manutenção e integração com o fluxo do projeto.

## Aula 7: Guidelines de UI

Esta aula trata do que os gates determinísticos não conseguem validar: a **consistência visual** da interface. Sem referência, o agente preenche lacunas por **inferência** e cada tela pode seguir uma direção estética diferente. A solução é fornecer **artefatos de UI** e instruções visuais explícitas, uma forma de harness como **guidance contextual** em que o contexto é obrigatório e a ferramenta é secundária.

---

### 1. Guidelines de UI como mecanismo de consistência
* **Controle complementar:** Guidelines de UI cobrem aspectos que os gates determinísticos não conseguem validar.
* **Tecnicamente certo, visualmente errado:** Uma interface pode compilar, passar no lint e ainda assim estar errada em relação ao produto.
* **Natureza do problema:** Não é funcionalidade, e sim consistência de linguagem visual, espaçamento, cores, imagens e composição entre telas.
* **Consequência:** A camada de harness no front-end precisa incluir referências visuais explícitas, não apenas validações técnicas.

### 2. O limite dos gates no front-end
* **O que continuam protegendo:** Compilação, regras e arquitetura.
* **O que não detectam:** Se uma tela "parece" pertencer ao sistema.
* **Como o desvio aparece:** Componentes com estilos diferentes, espaçamento que muda sem critério e identidade visual fragmentada entre páginas.
* **Resultado:** Um produto funcional, porém incoerente; com agentes o risco aumenta, porque a geração tende a preencher lacunas por inferência.

### 3. Inferência visual excessiva em agentes
* **Lacunas preenchidas:** Sem referência visual suficiente, o agente tenta completar o que não foi especificado.
* **Direções diferentes:** Uma tela pode sair mais moderna, outra mais simples, outra mais carregada e outra fora da mesma linha visual.
* **Causa real:** O problema não está em um erro isolado, mas na ausência de um contexto compartilhado que limite a variação.
* **Solução:** Fornecer esse contexto reduz a liberdade arbitrária e aumenta a previsibilidade do resultado.

### 4. Artefatos de UI como entrada operacional
* **Caso do VideoMax:** A solução é manter uma área com artefatos de UI que o agente possa consultar ao desenvolver o front-end.
* **O que pode incluir:** Design system, tokens, imagens, logos e telas de referência.
* **Além da documentação estática:** Esses elementos orientam decisões concretas, como aparência de componentes e alinhamento com a identidade visual existente.
* **Efeito:** O agente deixa de começar do zero e constrói a partir de restrições visuais explícitas.

### 5. Harness além de gates técnicos
* **Mais que scripts:** Harness não se limita a scripts, linters e verificações automatizadas.
* **Guidance contextual:** É um conjunto de referências que orienta a IA sobre como decidir quando não existe um gate objetivo para bloquear desvios.
* **Mensagem adicional:** Além de dizer "o código está válido", esse harness diz "a interface deve seguir esta base visual".
* **Função:** Reduzir ambiguidade operacional em tarefas cuja qualidade depende de contexto, não só de sintaxe ou arquitetura.

### 6. Instruções visuais explícitas para o agente
* **Orientação direta:** Não começar a interface do zero, usar as referências disponíveis, considerar os tokens, observar screenshots e respeitar a identidade visual.
* **Efeito:** Percepção subjetiva vira insumo operacional.
* **Em equipes humanas:** Parte desse julgamento costuma ficar implícita na experiência de designers, tech leads e desenvolvedores front-end experientes.
* **Com agentes:** Esse conhecimento precisa ser externalizado para que o comportamento seja reproduzível.

### 7. Consistência ponta a ponta no processo
* **Mesmo cuidado nas duas pontas:** Tratar a camada visual como se tratam os gates do back-end dá consistência ao processo inteiro.
* **Back-end e front-end:** O back-end continua protegido por validações determinísticas, e o front-end ganha uma base de referência para reduzir desvios visuais.
* **Revisão humana permanece:** A combinação não a elimina, mas diminui a chance de o produto virar uma coleção de telas desconectadas.
* **Ganho principal:** Coerência ao longo do desenvolvimento, mesmo quando parte da implementação é delegada a agentes.

### 8. Ferramenta é secundária; contexto é obrigatório
* **Qualquer ferramenta serve:** Figma, screenshots soltos ou outra opção cumprem o papel, desde que a equipe transforme identidade visual em insumo acessível para a IA.
* **Ponto central:** A capacidade de transmitir conceitos visuais de forma utilizável, não a plataforma adotada.
* **Com referências suficientes:** Ao receber telas-base, o agente opera com menos inferência e mais aderência ao produto.
* **Formato variável:** A escolha pode mudar entre empresas sem alterar esse princípio.

## Aula 8: Tokens e Design System

Esta aula mostra como transformar identidade visual em **artefatos consumíveis pela IA**. Telas de referência servem de alvo visual, o **design system** funciona como documentação executável e os **tokens** tornam cores, fontes, espaçamentos e estados parâmetros reaplicáveis. Screenshots ajudam na comparação, mas os tokens são preferíveis como base principal, e o `AGENTS.md` deve **instruir o agente a usá-los** em toda tela criada ou alterada.

---

### 1. Referência visual como insumo operacional
* **Mais consistência:** A IA produz interfaces melhores quando recebe referências visuais explícitas, em vez de depender apenas de descrições textuais vagas.
* **Forma prática:** Importar uma versão anterior da aplicação em uma ferramenta de design e gerar variações das telas principais.
* **Telas citadas:** Landing page, login, registro, biblioteca, upload, listagem, detalhes do vídeo e notificações.
* **Alvo visual:** Essas telas orientam a implementação e reduzem ambiguidade na geração do front-end.

### 2. Design system como documentação executável
* **Guia de decisões visuais:** O design system segue a ideia de documentação operacional já usada em `skill.md` e `AGENTS.md`.
* **Além da consulta humana:** Ele vira uma fonte estruturada de regras sobre aparência e composição de interface.
* **Onde fica:** Colocar o arquivo na pasta de documentação do projeto permite que o agente use a referência durante a construção de novas telas.

### 3. Tokens de design
* **O que são:** A representação estruturada da identidade visual em elementos reutilizáveis, como cores, tons, fontes, estados, espaçamentos, botões e ícones.
* **Para que existem:** Transformar decisões de design em parâmetros consistentes, legíveis e reaplicáveis pelo agente.
* **Efeito:** Com valores explícitos, a IA não precisa inferir estilos a cada tela e tende a produzir resultados mais uniformes.

### 4. Componentização dos elementos visuais
* **Separação visual:** Isolar os componentes e seus detalhes ajuda a IA a entender como cada parte da interface deve se comportar.
* **O que inclui:** A aparência de botões e estados, variações de layout, posições e elementos auxiliares, como ícones.
* **Ganho:** Quanto mais organizada a decomposição, maior a precisão do agente ao recombinar essas peças em novas páginas.

### 5. Screenshots versus tokens
* **Screenshots funcionam:** Modelos multimodais conseguem comparar a imagem esperada com a interface gerada e iterar até chegar mais perto de um resultado pixel perfect.
* **Tokens são preferíveis como base principal:** São mais estruturados, mais fáceis de versionar e mais claros para orientar implementação repetível.
* **Papéis complementares:** A imagem ajuda na comparação visual; os tokens ajudam na execução consistente.

### 6. Instruções de uso no `AGENTS.md`
* **Orientação explícita para o front-end:** Sempre que criar ou alterar telas, o agente deve usar os tokens e consultar as páginas de referência.
* **Efeito:** Reduz a liberdade excessiva na camada visual e alinha o comportamento do agente ao padrão do produto.
* **Resultado:** Documentação, design system e implementação trabalham como uma única fonte de verdade.

### 7. Independência de ferramenta
* **Mesmo papel:** Claude Design, Figma ou qualquer outra ferramenta servem, se conseguirem gerar referências de tela e extrair tokens de forma utilizável.
* **Onde está o valor:** Na capacidade de transformar identidade visual em artefatos consumíveis pela IA, não na plataforma específica.
* **Quem produz:** Em ambientes reais, o insumo pode vir de um designer da equipe ou do próprio desenvolvedor, desde que o resultado final esteja estruturado e acessível.

## Aula 9: Design System e AGENTS.md

Esta aula conecta os artefatos de design ao comportamento do agente. Os **tokens exportados** e as **páginas já desenhadas** viram fontes indicadas no `AGENTS.md`, que também aponta para uma **skill de Tailwind CSS** e restringe o uso de `raw CSS`. Esse conjunto de barreiras não garante acerto total, mas reduz a inferência livre e é **ajustado de forma iterativa** conforme os desvios aparecem.

---

### 1. Artefatos exportados como referência operacional
* **Fonte objetiva:** Tokens exportados do Claude Design funcionam como uma fonte de verdade visual.
* **HTML autocontido:** Um arquivo com cores, documentos e demais definições reduz a necessidade de o agente inferir estilos a partir de descrições vagas.
* **Artefato concreto:** Em vez de pedir "use algo parecido", você aponta para um artefato que concentra os valores do design system.
* **Ganho:** Mais consistência entre componentes novos e a base visual já definida.

### 2. Páginas desenhadas como guia para novas telas
* **Complemento aos tokens:** O arquivo com as páginas já desenhadas mostra composição, hierarquia e padrões de layout.
* **Novidade:** Usar essas páginas como referência direta para gerar as próximas telas, não apenas como documentação passiva.
* **Exemplos reais:** O agente trabalha com exemplos do próprio produto, o que reduz desvios de estrutura e estilo.
* **Proximidade:** Quanto mais perto do resultado esperado estiverem as referências, menor a margem de interpretação.

### 3. Instruções de UI no `AGENTS.md`
* **Localização explícita:** O `AGENTS.md` passa a dizer onde estão os tokens e onde estão as páginas de referência.
* **Contexto acionável:** Arquivos soltos viram fontes que o agente sabe que deve consultar antes de criar qualquer página, componente ou elemento visual.
* **Onde está o valor:** Em amarrar caminhos, arquivos e regras de uso, não em descrever princípios abstratos de design.
* **Efeito:** A geração de UI deixa de depender apenas de bom senso implícito.

### 4. Reuso de skill de Tailwind CSS
* **Especialização:** Uma skill dedicada a Tailwind CSS ajusta o comportamento do agente ao stack visual adotado no projeto.
* **Abordagem direcionada:** A implementação segue classes utilitárias e convenções já esperadas, em vez de deixar a escolha em aberto.
* **Quando é útil:** Quando o projeto quer consistência de composição e evitar soluções ad hoc.
* **Refinamento possível:** Quem domina Tailwind ainda pode refinar as instruções, mas a base já fica operacional para execução assistida.

### 5. Preferência por classes utilitárias e primitivos
* **Orientação:** Usar sempre classes de Tailwind e tipos primitivos, restringindo a liberdade de implementação em favor de previsibilidade.
* **O que evita:** Que cada tela introduza padrões próprios de estilização, o que fragmentaria o front-end ao longo do tempo.
* **Na prática:** O agente tende a combinar utilitários existentes em vez de criar exceções locais.
* **Resultado esperado:** Uma UI mais uniforme e mais fácil de manter.

### 6. Evitar `raw CSS` e acúmulo em `global.css`
* **Proibição como padrão:** Barrar `raw CSS` impede que estilos fiquem espalhados ou concentrados em arquivos genéricos sem controle fino.
* **Risco do `global.css`:** Transformar um arquivo global em depósito de correções pontuais enfraquece o design system.
* **Vantagem das classes utilitárias:** A relação entre estrutura e aparência permanece mais local e auditável.
* **Exceções:** Podem existir, mas deixam de ser o fluxo principal.

### 7. Cercar a produção do design com restrições explícitas
* **Probabilidade, não garantia:** Guiar a geração de UI aumenta a chance de um resultado aceitável, sem garantir acerto total.
* **Conjunto de barreiras:** Instruções, tokens, páginas exportadas e skill de Tailwind limitam decisões ruins e favorecem decisões alinhadas ao projeto.
* **Harness engineering no front-end:** O uso prático é reduzir a inferência livre e substituir ambiguidade por contexto verificável.
* **Erro controlado:** O agente continua exigindo ajuste, mas agora erra dentro de um espaço mais controlado.

### 8. Ajuste iterativo das instruções
* **Primeira versão não é definitiva:** Regras de UI para agentes evoluem com o uso.
* **Quando revisar:** Se o resultado não segue bem os tokens, não respeita as páginas de referência ou degrada a organização do CSS, o caminho é revisar o `AGENTS.md` e apertar as restrições.
* **Processo incremental:** Observar o comportamento produzido, identificar onde a instrução foi permissiva demais e corrigir a origem do desvio.
* **Objetivo:** Não é prever tudo, mas construir um sistema de orientação que melhore com o uso.
