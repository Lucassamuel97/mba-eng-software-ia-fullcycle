# Módulo 5 - Engineering Guidelines

## Sumário

- [Aula 1: Software Development Guidelines](#aula-1-software-development-guidelines)

- [Aula 2: Guidelines na era da IA](#aula-2-guidelines-na-era-da-ia)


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
