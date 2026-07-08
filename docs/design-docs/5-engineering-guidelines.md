# Módulo 5 - Engineering Guidelines

## Sumário

- [Aula 1: Software Development Guidelines](#aula-1-software-development-guidelines)

- [Aula 2: Guidelines na era da IA](#aula-2-guidelines-na-era-da-ia)

- [Aula 3: Seções sugeridas de um guideline](#aula-3-seções-sugeridas-de-um-guideline)

- [Aula 4: Project Stack](#aula-4-project-stack)

- [Aula 5: Documento como um todo e pre-commit](#aula-5-documento-como-um-todo-e-pre-commit)

- [Aula 6: Comando para geração de guidelines - Parte 1](#aula-6-comando-para-geração-de-guidelines---parte-1)

- [Aula 7: Comando para geração de guidelines - Parte 2](#aula-7-comando-para-geração-de-guidelines---parte-2)

- [Aula 8: Gerando guidelines na prática](#aula-8-gerando-guidelines-na-prática)

- [Aula 9: Classificação de Documentos e Considerações finais](#aula-9-classificação-de-documentos-e-considerações-finais)


## Aula 1: Software Development Guidelines

Aula de **abertura** do módulo. Introduz um tipo de design doc que **não pode faltar** no desenvolvimento de software — ainda mais com a IA no centro do processo — e antecipa a discussão sobre **Development Guidelines** e **Engineering Guidelines**. Ao final da parte, um **mind map** organizará outras categorias de design docs que não serão aprofundadas aqui, mas aparecem ao longo do curso.

---

### 1. Abertura do módulo
* **Capítulo essencial:** Aprofunda um tipo de design doc indispensável ao desenvolver software.
* **IA no centro:** O tema ganha peso porque a IA passou a orientar boa parte do processo.

### 2. Guidelines como design doc que não pode faltar
* **Foco do módulo:** Além do design doc em si, o capítulo aborda **Development Guidelines** e **Engineering Guidelines**.
* **Papel prático:** São diretrizes que orientam como o time constrói software de forma consistente.

### 3. Mind map ao final e outras categorias de design docs
* **Visão organizada:** No fim da parte, um mind map mostra **outras categorias** de design docs.
* **Não aprofundadas aqui:** Aparecerão eventualmente ao longo do curso.
* **Uso indireto:** Alguns não são criados diretamente por desenvolvedores, mas ainda são utilizados de forma indireta.

### 4. Próximo passo
* **Continuação:** O próximo vídeo aprofunda os **Software Development Guidelines**.

## Aula 2: Guidelines na era da IA

Esta aula define **Software Development Guidelines** como o conjunto de regras e boas práticas que orientam **como se escreve, organiza e evolui o código** — não apenas estilo, mas todo o processo de desenvolvimento. Na era da IA, elas viram um ativo central: fazem o **onboarding automático** do modelo, **reduzem divergência, erros e ruído** em revisões, e passam a **ditar o comportamento** dos agentes especializados em vez de deixar cada um impor o seu padrão.

---

### 1. O que são Software Development Guidelines
* **Regras e boas práticas:** Orientam como se escreve, organiza e evolui o código em um time ou empresa.
* **Podem ser vários documentos:** Não necessariamente um único — pode haver guidelines específicos por domínio do projeto.
* **Variam por contexto:** Diferem entre projetos e times, e também em nível de **governança corporativa** (padrão estrito para toda a organização ou por área).

### 2. Mais que estilo de código
* **Não é só nomenclatura:** Padrões de variáveis e estilo fazem parte, mas não são o essencial.
* **Cobrem todo o processo:** Abrangem código, linguagem, framework e diversos aspectos do **fluxo de desenvolvimento**.
* **O ponto central:** Definem **como se desenvolve software** naquele contexto, não apenas como se formata.

### 3. Onboarding automático pela IA
* **IA como novo funcionário:** Assim como um dev novo passa por onboarding (ambiente, como rodar, como testar), a IA precisa desse contexto.
* **"Pílula de conhecimento":** Guidelines legíveis pela IA transmitem o processo de codificação do time.
* **Nível micro:** Enquanto arquitetura e ADRs cobrem o alto nível, as guidelines tratam do **processo de programar em si**.

### 4. Reduzem divergências e mantêm consistência
* **Sem orientação clara:** Ao criar um módulo/feature, a IA pode fugir do padrão — variáveis, comentários, arquitetura inconsistentes.
* **Com diretrizes prontas:** Fica muito mais fácil desenvolver novos projetos sobre uma **estrutura clara** de como o desenvolvimento deve funcionar.

### 5. Reduzem erros e habilitam verificação automatizada
* **IA erra com frequência:** Diretrizes bem definidas minimizam problemas.
* **Verificações automáticas:** Facilitam criar **hooks de pré-commit** para validar conformidade.
* **Realismo:** Nada é garantido (é probabilístico), mas reduz erros e retrabalho.

### 6. Reduzem ruído em revisões
* **O que é ruído:** Ao ajustar uma feature, a IA percebe relação com outros arquivos e faz pequenos ajustes fora do escopo.
* **O problema:** Um PR que deveria revisar 5 arquivos passa a ter 50, com commits inconsistentes e features acopladas a partes que não precisavam mudar.
* **Custo de revisão:** Imagine revisar 100 arquivos modificados porque a IA "refatorou tudo".
* **Com guidelines:** Uma forma clara de usar a IA **evita esse tipo de ruído**.

### 7. Agentes especializados trabalhando em paralelo
* **Cenário atual:** Agentes de front-end, back-end, Java, PHP, .NET, CI/CD — cada um com seu prompt.
* **Quem dita o padrão:** Não é o agente, é você — através das guidelines.
* **Função:** Fazer as guidelines **sobreporem** comportamentos dos agentes executados em paralelo, evitando bagunça de padrões.

### 8. Code review automático
* **Verificação por agente:** Com guidelines claras, o agente de review confere se o commit está de acordo com as diretrizes.
* **Efeito:** Torna o processo de revisão automatizada muito mais simples e direto.

### 9. Previsibilidade em ambientes multimodais
* **Modelos multimodais:** Leem imagem, texto e vídeo; os agentes usam tudo isso.
* **Direcionar por guideline:** Especificar que uma parte do processo foca em um **diagrama C4** ou em um **design de front-end**.
* **Acesso a mídia:** Um agente de front-end pode ler guidelines de como construir a interface, com documentação, exemplos, imagens e diagramas.
* **Resultado:** Maximiza previsibilidade ao dar ao agente o contexto visual e textual certo.

### 10. Próximo passo
* **As principais seções:** O próximo vídeo traz as seções que podem inspirar a adoção de guidelines nos projetos.

## Aula 3: Seções sugeridas de um guideline

Esta aula percorre as **seções típicas de um guideline**, de convenções de código a **Golden Rules**. O recado central: **nem todo projeto precisa de tudo** — algumas seções são obrigatórias, outras opcionais, e é possível incluir mais. O objetivo é dar um **ponto de partida** (com um template e prompt a seguir) para o time montar suas próprias guidelines conforme a necessidade do projeto.

---

### 1. O que costuma aparecer em guidelines
* **Convenções de código:** Tabs × 4 espaços (Python), nomenclatura de variáveis, como comentar.
* **Estrutura do projeto:** Às vezes fica em documentos arquiteturais; pode ser destacada com mais detalhe e **links externos**.
* **Amplitude:** Segurança, testes, commits, Git, pull requests, performance e observabilidade podem estar nas guidelines.
* **Sob medida:** Dependendo do projeto, não é preciso ter tudo — em outros, vale ter muito mais.

### 2. Core Principles
* **Princípios inquebráveis:** Regras claras que não devem ser violadas durante o desenvolvimento.
* **Variam por projeto:** O conjunto de princípios muda conforme o contexto.

### 3. Setup e Inicialização
* **O que a IA mais precisa saber:** Como **subir e descer** o ambiente.
* **Operacional:** Rodar scripts, executar migrações e demais passos para começar a trabalhar.

### 4. Estrutura do Projeto
* **Como está organizado:** Layout de pastas e módulos.
* **Containers:** Uso de Dockerfile e Docker Compose.

### 5. Convenções de Código
* **Nomenclatura e tipagem:** Padrões de nomes e tipos.
* **Funções e métodos:** Como estruturar, tratamento de erros.
* **Concorrência e paralelismo:** Regras para execução concorrente.
* **Abstrações e interfaces:** Como modelar contratos internos.

### 6. Testes
* **Unidade:** Testes unitários, mocks e testabilidade.
* **Além da unidade:** Integração, estresse e carga.

### 7. Profiling e Diagnósticos
* **Comportamento esperado:** Como verificar se o software se comporta como deveria.
* **Medição:** Rodar benchmarks e conduzir otimizações.

### 8. Segurança
* **Pontos críticos:** Aspectos de segurança a considerar no desenvolvimento.

### 9. Padrões de Código (do's and don'ts)
* **O que fazer e o que evitar:** Regras explícitas de bom e mau código.
* **Com IA, exemplos ajudam:** Mostrar exemplos de **bom × ruim** dá clareza ao modelo.

### 10. Gerenciamento de Dependências
* **Pacotes e gerenciadores:** Como lidar com dependências e ferramentas de gerência.

### 11. Comentários e Documentação
* **Como comentar/documentar:** Padrão para a IA seguir.
* **Linkagem:** Onde encontrar outras partes da documentação para referenciar.

### 12. Banco de Dados
* **Diretrizes de dados:** Modelagem, consultas e boas práticas de persistência.

### 13. Logs e Observabilidade
* **Estruturação:** Como padronizar logs, métricas e tracing.

### 14. Golden Rules e checklist pré-commit
* **Amarram tudo:** Regras de ouro que consolidam o que foi definido.
* **Checklist pré-commit:** A IA pode segui-las ao desenvolver para **manter a integridade** do sistema e as convenções.

### 15. Referências
* **Links úteis:** Referências externas e internas que apoiam todo o processo.

### 16. Leitura da lista
* **Não é obrigatório usar tudo:** Algumas seções são opcionais, outras obrigatórias — e outras podem ser adicionadas.
* **Próximo passo:** Ver, na prática, como essas seções podem ser **geradas**.

## Aula 4: Project Stack

Esta aula abre a parte prática com um **exemplo real de guideline** e destaca a **Stack** como o primeiro bloco: ao "bater o olho", a IA (ou um dev) precisa **identificar imediatamente** o que o projeto usa. A ideia não é detalhar como cada framework funciona, mas dar **clareza** — quais bibliotecas, ORM, framework web, testes e banco — com **links** para as docs. Campos "auto-populated" saem do prompt: o que você especifica é usado; o que omite, a IA assume por boas práticas comuns.

> 📄 **Exemplo de referência:** [Guideline de projeto (Go)](/docs/design-docs/templates-guidelines/ex_guideline_go.md).

---

### 1. Exemplos como ponto de partida
* **Não partir do zero:** A aula traz exemplos de guidelines já gerados e dicas para aplicar no dia a dia.
* **O mais importante:** Entender **o que é relevante ter** no seu projeto — e o que não é.
* **Exemplo aplicável:** O modelo apresentado poderia ser usado em um projeto real.

### 2. Resumir a stack logo de cara
* **Leitura imediata:** Ao olhar o guideline, a IA precisa saber **na hora** o que está sendo usado.
* **Clareza > detalhe:** Não é preciso explicar o ecossistema inteiro (ex: Spring é gigantesco) — basta especificar o que foi definido.
* **Baseado no prompt:** A stack reflete o que foi passado explicitamente ao gerar o documento.

### 3. O que a stack responde
* **Decisões-chave:** Qual ORM, qual framework web, como são feitos os testes e como trabalhar com o banco.
* **Bibliotecas + links:** Inclui a lib e o link para o projeto, facilitando que a IA busque documentação quando precisar.

### 4. Itens do dia a dia (exemplo Go)
* **Fluxo de desenvolvimento:** Formatação, linting, logs, build, entre outros.
* **Padroniza o cotidiano:** Deixa explícito como o time opera na prática ao codar.

### 5. Campos "auto-populated"
* **Vêm do prompt:** O que você passa explicitamente é usado no documento.
* **Padrão quando omitido:** Sem especificação, a IA assume **boas práticas comuns**.

### 6. Stack como primeiro ponto de leitura
* **Identificação rápida:** "É assim que trabalham, são essas bibliotecas, esses padrões."
* **Base para o resto:** A partir da stack, seguem-se as demais seções — algumas aprofundadas, outras superficiais.
* **Encaixe no dia a dia:** O importante é entender como cada peça se conecta ao trabalho real.

## Aula 5: Documento como um todo e pre-commit

Esta aula percorre o **guideline Go do começo ao fim** — dos core principles (filosofia e simplicidade) a tratamento de erros, concorrência, testes, profiling, segurança e observabilidade — culminando na **pré-commit checklist** que amarra tudo. Reforça que o documento é **adaptável** (maior ou menor conforme o projeto) e que há guidelines por **linguagem/framework** (Java, Python + LangGraph). O ganho central: além dos exemplos, um **comando/prompt** para gerar esses documentos e iterar.

> 📄 **Exemplo de referência:** [Guideline de projeto (Go)](/docs/design-docs/templates-guidelines/ex_guideline_go.md) — percorra o documento completo mencionado nesta aula.

---

### 1. Core Principles e a filosofia do Go
* **Pontos inegociáveis:** Filosofia e estilo — Go preza pela **simplicidade**.
* **Diretrizes:** Formatação padrão, seguir convenções, escrever simples e claro, evitar abstrações desnecessárias, rodar `go vet` e análise estática antes de commitar.
* **Código autoexplicativo:** Bater o olho e entender, sem comentários excessivos.
* **Transferível:** Muitos princípios valem para outras linguagens.

### 2. Ferramentas principais
* **Fluxo base:** Formatação, imports, análise estática e lint.
* **Padroniza o essencial:** Deixa explícito o ferramental que sustenta o desenvolvimento.

### 3. Inicialização e estrutura do projeto
* **Gerenciamento de dependências:** Como adicionar, fixar versão e limpar pacotes.
* **Estrutura por porte:** Layout para projetos pequenos e grandes — varia por linguagem.
* **Ponto de partida, não do zero:** Sugestões adaptáveis a um projeto real da empresa.

### 4. Containers, Docker e Makefile
* **Ambiente conteinerizado:** Dockerfile de desenvolvimento, Docker Compose, volumes compartilhados, cache de pacotes, Postgres e `.dockerignore`.
* **`docker compose exec`:** Rodar comandos **dentro do container** — sem precisar de Go instalado localmente nem se preocupar com versões.
* **Automação:** Makefiles ajudam a padronizar comandos (up, test, lint, build).

### 5. Nomenclatura e sistema de tipos
* **Convenções:** PascalCase para exportados, camelCase para não exportados; variáveis, constantes e organização de arquivos.
* **Tipagem:** Type safety, alocação e inicialização.
* **Funções e métodos:** Assinaturas, retorno de erros e boas práticas.

### 6. Tratamento de erros
* **Peculiar em Go:** O modelo de erros é característico da linguagem.
* **O que mostrar:** Como verificar erros, boas práticas e exemplos de **bom × ruim**.

### 7. Concorrência e paralelismo
* **Primitivas:** Sincronização, goroutines, `context` e cancelamento.
* **Particular por linguagem:** Cada stack tem suas próprias regras.

### 8. Testes
* **Estilo Go:** Table-driven tests, asserções e comandos para rodar testes.
* **Isolamento:** Mocks, dependency injection e test doubles (stubs, mocks, fakes, spies).
* **Além da unidade:** Testes de integração.

### 9. Cobertura ampla: profiling, segurança e observabilidade
* **Profiling:** Benchmarks e otimização de strings e memória.
* **Segurança:** Validação de inputs e padrões de código.
* **Observabilidade:** Log, métricas e tracing — cobrindo as seções apresentadas antes.
* **Volume:** É uma quantidade enorme de informação num só documento.

### 10. Pré-commit checklist
* **Amarra tudo:** Antes de commitar, garantir que os itens do guideline foram aplicados.
* **O que verificar:** Código compila, todos os testes passam (com **race detection**), qualidade boa, erros tratados, recursos adequados, documentação em dia e Docker/Compose/container operacionais.
* **Integridade:** A IA segue essa checklist para manter as convenções e a saúde do sistema.

### 11. Referências e adaptação
* **Guias e ferramentas:** Documentações e referências para todos esses aspectos.
* **Documento adaptável:** Maior ou menor conforme a necessidade — avaliar o que faz sentido no contexto.

### 12. Guidelines por linguagem e framework
* **Java:** Bibliotecas, manuais, princípios, Google Java Style Guide, convenções, estrutura e Docker.
* **Python + LangGraph:** Foco em um framework específico de **agentes** — a forma de trabalhar muda por causa do framework.
* **Muitas formas:** Cada linguagem/framework tem seus próprios detalhes.

### 13. Acesso aos exemplos e ao comando gerador
* **Exemplos disponíveis:** Para analisar e ver o que faz sentido no seu projeto.
* **O mais importante:** Um **comando/prompt** específico para gerar esses documentos.
* **Iterar depois:** Remover partes, comparar com o código e refinar.
* **Próximo passo:** Ver esse comando funcionando na prática.

## Aula 6: Comando para geração de guidelines - Parte 1

Esta aula apresenta o comando **`generate-development-guideline`**: informa-se a **linguagem** e **parâmetros livres** (ORM, web framework, database, test, log, validation…) para gerar o guideline. A grande pegadinha é o **tamanho** (1000–1500 linhas) — por isso o comando escreve **incrementalmente por apêndices**, para não estourar contexto/memória. A **Fase 1** interpreta os parâmetros (com auto-população dos padrões da linguagem) e monta um **JSON interno**; a **Fase 2** faz a **pesquisa** em docs oficiais e no ecossistema.

> 🔌 **Prompt/comando do plugin** (outro repositório): [development-guidelines / guidelines-generate.md](https://github.com/Lucassamuel97/claude-plugins/blob/main/plugins/development-guidelines/commands/guidelines-generate.md)

---

### 1. Filosofia: flexibilidade na especificação
* **Escolher o que faz sentido:** O comando dá liberdade para especificar o que importa ao gerar o guideline do projeto.
* **Comando:** `generate-development-guideline` recebe a **linguagem** e **infinitos parâmetros**.

### 2. Parâmetros suportados e linguagem natural
* **Não precisa usar todos:** Há parâmetros suportados, mas você usa só os relevantes.
* **Exemplos:** `-orm=prisma`, `-web-framework=express|nestjs`, `-database=mysql`, `-test=jest`, `-log=log4j`, `-validation=zod` (TS) ou `-validation=pydantic` (Python).
* **Além dos oficiais:** Dá para escrever outros parâmetros em linguagem natural — a IA entende e gera.
* **Efeito duplo:** Registra a informação no documento **e** pesquisa pontos correlatos durante a geração.

### 3. Exemplo prático
* **Chamada típica:** `generate-guideline go -orm=sqlc -database=postgres -test=testify`.
* **Compõe a stack:** Cada parâmetro alimenta as seções do documento.

### 4. A pegadinha: documento gigante
* **Volume alto:** Tende a ficar muito grande — o mínimo definido é **1000 a 1500 linhas**.
* **Relativizar:** Muito disso é **exemplo de código** e, às vezes, uma linha é só uma chave — mas ainda é bastante conteúdo.

### 5. Geração incremental por apêndices
* **Risco:** Gerar tudo de uma vez pode **estourar a janela de contexto** ou a memória.
* **Solução:** Regras para o comando **anexar ao arquivo de forma incremental**, em vez de escrever tudo de uma só vez.
* **É uma das maiores pegadinhas:** Do tipo de comando que produz documentos longos.

### 6. Autovalidação, qualidade e renumeração
* **Autovalidação:** O comando valida a própria saída com critérios de qualidade.
* **Quantidade de exemplos:** Define quantos exemplos são importantes ter.
* **Seções opcionais:** Como algumas seções são opcionais, ele **renumera** conforme as que forem usadas.

### 7. Fase 1: parâmetros, auto-população e JSON interno
* **Entende os parâmetros:** Extrai as informações passadas, sem auto-popular as categorias explicitadas.
* **Stack final:** Interpreta o objeto final como a stack — algumas bibliotecas são **auto-populadas** (padrões da linguagem: Python, TypeScript, JavaScript, Rust…).
* **JSON interno:** Registra se o item foi **especificado por você**, **auto-populado** ou **não se aplica** àquele guideline.
* **Estrutura:** Monta Project Stack, nome da linguagem, User Specified Libraries etc.

### 8. Fase 2: pesquisa aprofundada
* **Fontes:** Documentações oficiais e padrões de grandes empresas (ex: Google Java Style).
* **Ecossistema e características:** Ferramentas da linguagem e traços como foco em concorrência ou tipagem estática/dinâmica.
* **Bibliotecas:** Pesquisa as escolhidas e as auto-populadas, trazendo **URL, descrição e última versão** — **sem exemplos aprofundados**.
* **Por quê sem exemplos:** Muito exemplo transforma a guideline geral em **tutorial específico** (ex: autenticação com Spring); quer-se só os dados principais.
* **Mínimo definido:** Há um critério mínimo para considerar a pesquisa realizada.

### 9. Corte e continuação
* **Segue na Parte 2:** O vídeo é interrompido aqui para trazer mais aspectos do comando na sequência.

## Aula 7: Comando para geração de guidelines - Parte 2

Esta aula completa o comando: depois da pesquisa, uma **análise/planejamento** decide **quais seções entram** (algumas opcionais, conforme a linguagem), renumera e documenta as decisões. A **Fase 3** faz a **geração em múltiplas fases** — pelo menos 4 subfases, cada uma abaixo de **32 mil tokens** e cada seção com 30–50 linhas — para não estourar memória. Uma **checklist final** revalida tudo e, se o documento passar de 1.500 linhas, **simplifica a verbosidade** para caber no limite.

> 🔌 **Prompt/comando do plugin** (outro repositório): [development-guidelines / guidelines-generate.md](https://github.com/Lucassamuel97/claude-plugins/blob/main/plugins/development-guidelines/commands/guidelines-generate.md)

---

### 1. Análise e planejamento das seções
* **Escolher o que entra:** Depois da pesquisa, decide-se o que faz ou não sentido na aplicação.
* **Depende da linguagem:** Algumas trabalham muito com concorrência (precisa estar lá); outras com containers (inclui Docker se fizer sentido).
* **Seções opcionais:** O comando avalia cada uma — tipagem, benchmarks etc. — e verifica se cabe naquela linguagem.

### 2. Renumeração e registro de decisões
* **Conta as seções finais:** Calcula quantas ficaram e cria um **mapeamento de numeração**.
* **Documenta o porquê:** Explica as decisões tomadas e finaliza Project Stack, parâmetros e detalhes.
* **Pronto para gerar:** Já tem seções, pesquisa, detalhes, versões e linguagem.

### 3. Fase 3: geração de conteúdo em múltiplas fases
* **Por que parcial:** Gerar tudo de uma vez arrisca **estourar a memória** ou criar arquivos grandes demais.
* **Pelo menos 4 subfases:** Cada parte mantida **abaixo de 32 mil tokens** (limite que funcionou bem nos testes).
* **Tamanho por seção:** Cada seção com **30 a 50 linhas**.
* **Realismo:** Deu muito trabalho fazer funcionar — não é perfeito, mas evita partir do zero.

### 4. Regras gerais de qualidade
* **O que verifica:** Numeração, qualidade, consistência, autenticidade específica da linguagem (convenções, boas práticas) e completude.
* **Fase a fase, seção a seção:** Vai avançando até chegar ao documento de checklist.

### 5. Checklist final (não é a de pré-commit)
* **Validação final:** Revalida tudo o que foi gerado — diferente da checklist de pré-commit.
* **Controle de tamanho:** Confere se o documento está entre **1.000 e 1.500 linhas**.
* **Poda de verbosidade:** Como os apêndices costumam levar a 2.000–3.000 linhas, ele identifica excesso e **simplifica** para caber no limite.

### 6. Natureza do comando e uso
* **Extenso e detalhado:** Muitos exemplos e um template final — mas é do tipo que se **gera uma vez** e não fica alterando.
* **Portável:** Pode ser rodado em qualquer tipo de agente e funciona da mesma forma.
* **Próximo passo:** Um exemplo rodando na prática para dar a ideia de uso.

## Aula 8: Gerando guidelines na prática

Esta aula mostra o comando **rodando de verdade** (no Claude Code, mas "comando é comando" — funciona em qualquer agente). O exemplo usa **PHP + Laravel + Postgres + PHPUnit**, e demonstra as fases na prática: **parsing da stack** (JSON interno), **auto-população** do que é padrão (Monolog, Composer), **exclusão** do que não é nativo (concorrência, benchmarks no PHP), **geração seção por seção** e a **poda final** para caber em ~1.500 linhas. A lição-chave: **instruções claras de autovalidação** são o que sustenta um agente rodando por muito tempo.

---

### 1. Comando portável entre agentes
* **Exemplo no Claude Code:** Mas comando é comando, prompt é prompt — outros agentes dariam o mesmo resultado.
* **Chamada:** `guidelines-generate` + linguagem + parâmetros.

### 2. Parâmetros livres e criatividade
* **Exemplo PHP:** `guidelines-generate php --framework=Laravel --database=Postgres --test=PHPUnit`.
* **Pode ir além:** Incluir `--front-end=React|Next.js` — a IA extrai os parâmetros e encaixa tudo.
* **Passar o que faz sentido:** Ex: para autenticação em Java, indicar qual pacote do Spring — mais clareza no guideline.

### 3. Fase 0: parsing e configuração da stack
* **JSON interno:** Registra linguagem PHP, framework Laravel, banco Postgres, teste PHPUnit.
* **Notas de escopo:** Ex: "front-end frameworks estão fora do escopo do PHP".
* **Ponto de partida:** A stack sai montada logo no início.

### 4. Auto-população do padrão de mercado
* **Preenche o não especificado:** Identifica itens do mundo PHP não passados — log com **Monolog** (padrão Laravel) e **Composer**.
* **Aspecto valioso:** Mesmo sem você passar algo importante, o comando pesquisa e traz o **padrão de mercado**.
* **Segue para research:** Depois busca em tudo o que está sendo trabalhado.

### 5. Geração em fases e seleção de seções
* **Não gera tudo de uma vez:** Ex: Fase 3.1 = seções 1 a 8 — evita estouro de memória e travamentos.
* **Fundações primeiro:** Decide quais seções entram e **quais não entram**.
* **Exclusão por linguagem:** PHP não tem concorrência nativa → sem concorrência, testes de carga ou benchmarks (o que não é nativo ou popular é excluído por padrão).
* **Foco da aula:** Entender como o prompt faz a IA decidir o que pesquisar, o que incluir/excluir e como gerar a stack final.

### 6. Poda final para caber no limite
* **Ultrapassa 1.500 linhas:** Ao gerar, o documento cresce além do limite.
* **Corte visível:** Remove trechos (verbosidade, código excessivo) enquanto mantém contexto completo sobre logs, erros etc.
* **Revisão final:** Reavalia se o que foi colocado faz sentido, sempre **gravando e atualizando** o arquivo.
* **Persistência:** Continua cortando e testando até se aproximar da meta de ~1.500 linhas.

### 7. Autovalidação como chave de agentes duradouros
* **Ponto mais crucial:** Deixar claro **como a IA deve validar** o próprio trabalho.
* **Única forma de durar:** Instruções extremamente claras + estrutura de autoavaliação sustentam um agente rodando por muito tempo.
* **Sem isso:** Simplesmente não funciona.

### 8. Resultado e acesso ao material
* **Documento pronto:** As guidelines de PHP são geradas ao final.
* **Acesso completo:** Material, conteúdo e — principalmente — o **comando**.
* **Adaptável:** Para ajustar no projeto atual ou em novos projetos.

## Aula 9: Classificação de Documentos e Considerações finais

Aula de **encerramento da disciplina**: um **mind map** que organiza as categorias de design docs sob a ótica de **desenvolvimento**. O foco são os documentos que mais usamos ao codar, mas o mapa também mostra categorias **indiretas** (produto, operacional, infraestrutura) que aparecem ao longo do curso. Cada documento é classificado por **relevância** — relevantes, emergentes, secundários e legados (herança Waterfall/RUP). É uma visão baseada em experiência, para dar **clareza**, não uma verdade absoluta.

> 🛠️ Mind map reproduzido em Mermaid a partir do slide da aula.

```mermaid
mindmap
  root((Design Docs — Classificação))
    Produto
    Design e Arquitetura
    Conhecimento e Referência
    Operacional
    Infraestrutura
```

---

### 1. Por que categorizar
* **Ótica do desenvolvedor:** O foco é o que mais se usa no desenvolvimento.
* **Categorias indiretas:** Alguns documentos não são de dev, mas existem e podem aparecer.
* **Objetivo:** Dar **clareza** sobre os tipos de documento com que se pode esbarrar — vários voltam ao longo do curso.

### 2. Documentações de Produto (na maioria, não são design docs)
* **Relevantes:** PRD (Product Requirements Document).
* **Secundários:** User Stories e Epics — dependem muito da área de produto.
* **Legados:** FRD (Functional Requirements Document) — uso pouco ativo hoje.

### 3. Design e Arquitetura
* **Relevantes:** High-Level Design, Feature Design Doc, ADR e Modelo C4.
* **Emergentes:** AI Design Docs e Prompt Specs — surgem para desenhar aplicações com IA (explorados nos workflows com IA).
* **Secundários:** RFCs (essenciais em open source) e Low-Level Design (raro e fácil de ficar obsoleto).
* **Legados:** TRD (Technical Reference Document) e LLD no formato RUP.

### 4. Conhecimento e Referência
* **Relevantes:** Engineering Guidelines (recém-vistos) e Security Design Doc.
* **Emergentes:** Documentos sobre como trabalhar com **Evaluation** (testes de IA/LLM).
* **Legados:** Test Plan e Test Case formal — datados, herdados do QA tradicional.

### 5. Operacionais e de Infraestrutura
* **Operacionais relevantes:** Runbooks e Playbooks — como operar em produção e o que fazer quando algo dá errado.
* **Operacionais emergentes:** Documentos de Observabilidade (SLIs/SLOs) — hoje obrigatórios, ainda pouco padronizados (vistos na parte de SRE).
* **Infraestrutura secundários:** Design Docs de infraestrutura e CI/CD — secundários para quem só codifica (diferente para DevOps/SRE).

### 6. Natureza da categorização
* **Baseada em experiência:** Anos de prática e conversas com pessoas de grandes empresas.
* **Não é consenso absoluto:** Nem todos concordarão com cada item — mas traz uma visão clara do que é mais relevante.
* **Vale a jornada toda:** A visão categorizada faz sentido em qualquer momento do projeto.

---

### Tabela — Relevantes

| Documento | Categoria | Características |
| --- | --- | --- |
| **PRD (Product Requirements Document)** | Produto | Liga visão de negócio à execução técnica. Define propósito, valor e métricas. Leve, iterativo e coescrito por PMs e tech leads. |
| **HLD (High-Level Design)** | Design e Arquitetura | Mostra a arquitetura geral, componentes e integrações. É o alicerce técnico de toda a documentação moderna. |
| **FDD (Feature Design Doc)** | Design e Arquitetura | Define o "como implementar" de uma feature. Sucessor direto do FRD, focado em clareza e execução técnica. |
| **ADR (Architecture Decision Record)** | Design e Arquitetura | Leve e rastreável. Registra decisões arquiteturais ao longo do tempo. Padrão ouro de governança técnica moderna. |
| **RFC (Request for Comments)** | Design e Arquitetura | Promove discussões técnicas assíncronas. Amplamente usado em times maduros e open source. |
| **Runbooks / Playbooks** | Operacional | Essenciais em DevOps e SRE. Documentam operação, reinício de serviços e resposta a incidentes. |
| **Engineering Guidelines** | Conhecimento e Referência | Centralizam boas práticas de engenharia (code style, CI/CD, segurança, etc.). |
| **Security Design Doc** | Conhecimento e Referência | Define padrões de segurança, autenticação e threat modeling. |
| **Modelos C4 (Context, Container, Component, Code)** | Design e Arquitetura | Padrão visual moderno para comunicação técnica. Simples, claros e versionáveis. |

### Tabela — Emergentes / Modernos

| Documento | Categoria | Observação |
| --- | --- | --- |
| **AI Design Docs / Prompt Specs** | Design e Arquitetura | Nova fronteira de documentação técnica para agentes, LLMs e fluxos de IA. |
| **Observability Docs (SLIs, SLOs, métricas)** | Operacional | Indispensáveis no DevOps moderno. Ligam métricas, logs e tracing aos SLOs. |
| **Evaluation Docs (AI/LLM testing)** | Conhecimento e Referência | Novos padrões para medir precisão, custo e performance em pipelines de IA. |

### Tabela — Secundários

| Documento | Categoria | Observação |
| --- | --- | --- |
| **LLD (Low-Level Design)** | Design e Arquitetura | Útil em sistemas críticos (concorrência, performance, algoritmos). Em times ágeis, código e ADRs cumprem esse papel. |
| **Infrastructure Design Doc** | Infraestrutura | Ainda necessário para ambientes complexos, mas boa parte vive hoje em IaC (Terraform, Helm, etc.). |
| **User Stories e Epics** | Produto | Relevantes para gestão e produto, mas não substituem PRD/FDD. |
| **CI/CD Documentation** | Infraestrutura | Mantém rastreabilidade dos pipelines e deploys. Muitas vezes integrada ao código. |

### Tabela — Relevância menor / herança Waterfall (RUP)

| Documento | Categoria | Motivo de obsolescência |
| --- | --- | --- |
| **FRD (Functional Requirements Document)** | Produto | Muito pesado e redundante. Antes obrigatório; hoje substituído por PRD + FDD. |
| **TRD (Technical Reference Document)** | Design e Arquitetura | Antes detalhava integrações e contratos. Hoje specs vivem em OpenAPI, protobuf, etc. |
| **LLD formal com UML extenso (modelo RUP)** | Design e Arquitetura | Diagramas UML longos perderam espaço para C4 e ADRs. |
| **Test Plan / Test Case formal** | Conhecimento e Referência | Herdado do QA tradicional. Hoje substituído por testes automatizados e pipelines versionados. |
