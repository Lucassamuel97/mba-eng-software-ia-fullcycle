# Módulo 2 - SDD em um projeto prático

## Sumário

- [Aula 1: Iniciando desenvolvimento](#aula-1-iniciando-desenvolvimento)

- [Aula 2: Instalando Skill para Next.js](#aula-2-instalando-skill-para-nextjs)

- [Aula 3: Desenvolvendo primeira feature e PR](#aula-3-desenvolvendo-primeira-feature-e-pr)

- [Aula 4: Feature de autenticação e guidance](#aula-4-feature-de-autenticação-e-guidance)

- [Aula 5: Playwright-cli e potenciais problemas](#aula-5-playwright-cli-e-potenciais-problemas)

- [Aula 6: Acessando feature e entendendo problemas](#aula-6-acessando-feature-e-entendendo-problemas)

- [Aula 7: Claude Desktop e Testes E2E com preview](#aula-7-claude-desktop-e-testes-e2e-com-preview)

- [Aula 8: Codex App - Avaliando critérios](#aula-8-codex-app---avaliando-critérios)

- [Aula 9: Agentes com Cursor](#aula-9-agentes-com-cursor)

- [Aula 10: PR e próximos passos](#aula-10-pr-e-próximos-passos)

- [Aula 11: Finalizando feature bloqueante](#aula-11-finalizando-feature-bloqueante)


## Aula 1: Iniciando desenvolvimento

Esta aula prepara a **base do projeto** antes da primeira feature. O ponto de partida é um **scaffold manual** do Next.js, que poupa tokens em algo já padronizado, seguido da organização dos arquivos de **guidance** (`CLAUDE.md` e `AGENTS.md`). Com o **commit inicial**, o repositório remoto e uma **branch de feature**, o fluxo fica pronto para a implementação sequencial.

---

### 1. Bootstrap inicial do projeto
* **Duas opções em Greenfield:** Com SDD, o ponto de partida pode ser a geração completa pelo agente ou a criação manual de um scaffold básico.
* **Scaffold manual:** Usar `npx create-next-app@latest --yes` reduz o gasto de token em algo padronizado e já resolvido pelo ecossistema.
* **Esforço do agente preservado:** O agente fica para o que depende de especificação e decisão arquitetural.
* **Efeito em Next.js:** A escolha acelera o início sem comprometer a abordagem orientada por especificação.

### 2. Separação entre especificação e guidance do agente
* **Ausência deliberada:** Não ter `CLAUDE.md` no início é proposital quando o foco ainda está em entender especificação, geração e fluxo de trabalho.
* **Guidance fino vem depois:** Ele pertence a uma etapa posterior, quando já faz sentido observar erros recorrentes, ajustar comportamento e refinar instruções.
* **O que a separação evita:** Confundir base conceitual com tuning operacional.
* **Ordem:** Primeiro se consolida o processo de desenvolvimento; depois se cerca o agente com controles mais específicos.

### 3. `AGENTS.md` gerado pelo Next.js
* **Origem:** Em versões recentes do Next.js, o scaffold pode incluir um `AGENTS.md` com instruções voltadas ao contexto da versão instalada.
* **Finalidade:** Alertar sobre breaking changes, diferenças de APIs e mudanças na estrutura de arquivos, especialmente quando a versão atual está distante da usada em referências anteriores.
* **Documentação operacional:** No bootstrap automático, o arquivo evita que o agente escreva código com premissas antigas.
* **Efeito prático:** Menos erros causados por conhecimento desatualizado do framework.

### 4. Relação entre `CLAUDE.md` e `AGENTS.md`
* **Carregamento obrigatório:** Quando `CLAUDE.md` contém uma referência como `@AGENTS.md`, o arquivo referenciado é sempre carregado no contexto do agente.
* **Reaproveitamento:** Instruções mantidas por ferramentas ou frameworks podem ser injetadas como guidance durante a execução no Claude Code.
* **Solução pragmática:** O projeto mantém um arquivo nativo do ecossistema e, ao mesmo tempo, garante compatibilidade com a ferramenta do agente.
* **Não é a única forma:** Existem outras maneiras de organizar isso, mas esta resolve bem a integração entre convenções diferentes.

### 5. Unificação com link simbólico
* **Alternativa comum:** Centralizar o conteúdo em `CLAUDE.md` e fazer `AGENTS.md` apontar para ele com `ln -s CLAUDE.md AGENTS.md`.
* **Sem duplicação:** O link simbólico garante que qualquer alteração em um ponto reflita no outro nome de arquivo esperado pelas ferramentas.
* **Quando é útil:** Quando diferentes componentes do fluxo procuram convenções distintas para guidance.
* **Troca opcional:** Se o projeto já funciona com arquivos separados, a mudança não é obrigatória; ela apenas simplifica a manutenção.

### 6. Commit inicial da base do projeto
* **Próximo passo:** Depois de ajustar o scaffold e os arquivos de guidance, o estado é registrado com um `git commit`.
* **O que ele fixa:** Estrutura inicial, branch principal e arquivos auxiliares que influenciam o comportamento do agente.
* **Rastreabilidade:** Ter esse marco cedo facilita rastrear mudanças posteriores e separar o que pertence ao bootstrap do que pertence às features.
* **Ponto de restauração:** Em fluxos com automação e agentes, ele é ainda mais valioso.

### 7. Repositório remoto e colaboração por pull request
* **Publicar cedo:** Colocar o projeto em um repositório remoto logo no início prepara o fluxo para colaboração, revisão e integração contínua.
* **Além do local:** O trabalho passa a suportar push, pull request e merge de forma organizada.
* **Disciplina incremental:** Mesmo com desenvolvimento inicialmente sequencial, essa estrutura cria disciplina para a evolução em incrementos.
* **Histórico e auditoria:** O repositório remoto também é a base para histórico compartilhado e auditoria das mudanças.

### 8. Branch de feature para implementação sequencial
* **Isolar a entrega:** Enquanto o desenvolvimento é linear, uma branch como `feature-01-landing-page` é suficiente para isolar a próxima entrega.
* **Padrão simples:** Sair da `main`, implementar a feature e depois abrir uma pull request para reintegração.
* **Unidade de trabalho:** Com o repositório remoto já configurado, a branch organiza commits, revisão e merge.
* **`worktree` fica para depois:** Entra quando houver necessidade real de paralelismo entre frentes.

### 9. Comandos Bash no contexto do agente
* **Ação que entra no contexto:** No Claude Code, executar um comando com a sintaxe apropriada faz com que a ação também entre no contexto do agente.
* **Mais que texto:** O agente não recebe apenas instruções textuais; também observa mudanças operacionais, como troca de branch ou criação de arquivos.
* **Menos desencontro:** Reduz a distância entre o estado real do repositório e o estado assumido pelo agente.
* **Qualidade da execução:** Em ferramentas orientadas por contexto, a visibilidade do ambiente faz parte da qualidade da execução.

## Aula 2: Instalando Skill para Next.js

Pedir uma feature apenas em **linguagem natural**, com referência ao PRD, funciona, mas deixa quase toda a interpretação com o agente. Esta aula complementa o pedido com a skill **`Next Best Practice`**, mostrando como identificá-la, instalá-la via `npx` e escolher o **escopo** da instalação. O resultado é um **guidance mínimo**: um meio-termo entre liberdade total e execução roteirizada.

---

### 1. Implementação por linguagem natural com referência ao PRD
* **Pedido simples:** O agente pode receber apenas uma instrução em linguagem natural, como usar `@PRD` e a identificação de uma feature específica, por exemplo `EN01`.
* **Inferência do agente:** Ele decide sozinho como organizar a implementação, quais arquivos alterar e quais decisões técnicas tomar.
* **Custo da facilidade:** Há menos atrito para começar, mas quase toda a responsabilidade de interpretação passa para o agente.
* **Complemento recomendado:** Quando o objetivo é mais consistência técnica, vale acrescentar guidance explícito ao pedido.

### 2. Skill de boas práticas para Next.js
* **Orientação adicional:** A skill `Next Best Practice` funciona como uma fonte extra de orientação durante a implementação.
* **Além do PRD:** Em vez de o agente decidir tudo só com base no PRD, informa-se que a execução deve seguir boas práticas específicas de desenvolvimento com Next.js.
* **Menor espaço de decisão:** A skill restringe as escolhas do agente e aumenta a chance de o resultado seguir convenções adequadas do ecossistema.
* **Mesmo objetivo funcional:** No pedido da landing page, ela adiciona critérios técnicos sem mudar o que a tarefa deve entregar.

### 3. Localização e identificação da skill
* **Nome exato:** A referência usada pelo agente é o nome da skill registrado no catálogo, neste caso `Next Best Practice`.
* **Onde aparece:** Está no `skills.sh` como uma skill criada pela Vercel e associada a boas práticas de Next.js.
* **Ponto importante:** Não basta saber que a skill existe; é preciso identificar corretamente o nome que será usado para instruir o agente.
* **Sem referência precisa:** O guidance não consegue ser aplicado de forma confiável.

### 4. Instalação via NPX
* **Comando da página:** A instalação pode ser feita com `npx`, executando no terminal o comando fornecido pela página da skill.
* **Processo interativo:** O fluxo baixa o pacote, confirma a instalação e pergunta onde a skill deve ser registrada.
* **Padronização:** O `npx` evita configuração manual de arquivos e padroniza a instalação no ambiente local.
* **Ganho:** Para quem trabalha com ferramentas orientadas por agente, acelera a preparação do projeto sem exigir integração artesanal.

### 5. Escopo da instalação: projeto ou global
* **Escopo do projeto:** A skill fica disponível apenas naquele repositório.
* **Escopo global:** A skill passa a ser reutilizável em todos os projetos da máquina do usuário.
* **O que a escolha afeta:** A portabilidade e o reaproveitamento da configuração.
* **Quando usar global:** Se a mesma orientação de Next.js será usada repetidamente, a instalação global reduz trabalho operacional.

### 6. Link simbólico e organização dos arquivos
* **Referência em vez de cópia:** Ao instalar com link simbólico, a ferramenta aponta para a origem instalada e não duplica os arquivos da skill em vários locais.
* **Vantagens:** Simplifica a manutenção e economiza espaço.
* **Quando importa:** Quando a mesma skill será compartilhada entre vários projetos no mesmo ambiente.
* **Consequência prática:** Uma estrutura mais limpa e menos sujeita a divergências entre cópias.

### 7. Convenções de diretório para agentes
* **Origem do atrito:** Parte dele vem das convenções de diretório adotadas por cada ecossistema.
* **Caminhos diferentes:** `.agents/skills` sugere uma convenção mais universal, enquanto o Claude adota estruturas próprias, como `.claude`.
* **Impacto:** A diferença não impede o uso, mas afeta interoperabilidade e previsibilidade para quem trabalha com múltiplas ferramentas de agente.
* **Ambientes padronizados:** Convenções comuns reduzem a fricção de configuração.

### 8. Guidance mínimo antes de usar skills mais prescritivas
* **O que muda:** Com `Next Best Practice`, o agente continua recebendo a tarefa em linguagem natural, mas opera com um conjunto explícito de boas práticas.
* **Meio-termo:** Fica entre a liberdade total e a execução rigidamente roteirizada.
* **Evolução natural:** Usar uma skill de implementação mais prescritiva, com passos mais claros e maior controle sobre como o agente executa a tarefa.
* **Quando avançar:** Esse passo aumenta a previsibilidade quando a complexidade da implementação cresce.

## Aula 3: Desenvolvendo primeira feature e PR

A primeira feature, a **landing page**, é implementada a partir da **especificação** já pronta e com a skill citada explicitamente no prompt. A aula acompanha o ciclo completo: execução autônoma, **validação visual com Playwright CLI**, commit com descrição contextual e **pull request** com sumário, testes e checklist. O recado é que uma especificação detalhada não garante acerto de primeira, mas **melhora as decisões** tomadas durante a execução.

---

### 1. Classificação da execução guiada por skill
* **Camada de guidance:** Uma skill ativa no ambiente funciona como orientação operacional para o agente.
* **Uso explícito no prompt:** Com Claude Code e as skills já configurados, a novidade é citar a skill no prompt para disparar a implementação da feature.
* **Menos ambiguidade:** O agente é forçado a operar com convenções mais próximas do stack adotado, como as boas práticas de Next.js.
* **Ganho principal:** Não é "ensinar" o framework ao modelo, mas restringir a forma como ele toma decisões durante a geração.

### 2. Geração da feature a partir da especificação
* **Ponto de partida:** A implementação da landing page parte diretamente da especificação preparada anteriormente.
* **Papel central do SDD:** A execução automática só se torna confiável quando a feature já tem direção clara, critérios de aceitação e limites definidos.
* **Materializar decisões:** O agente não está "inventando produto"; está materializando uma decisão já tomada.
* **Onde está o investimento:** O esforço maior acontece antes da codificação, e não durante o commit.

### 3. Execução autônoma do ambiente e adaptação de porta
* **Estado real da máquina:** Ao subir o projeto, o agente precisa lidar com situações como portas já ocupadas.
* **Exemplo:** A aplicação não ficou presa à porta padrão e foi iniciada em `3005` após detectar conflito nas anteriores.
* **Autonomia operacional mínima:** No modo agente, não basta gerar código; é preciso executar, inspecionar e continuar o fluxo sem intervenção manual a cada detalhe do ambiente.

### 4. Validação visual com Playwright CLI
* **Sem depender de MCP:** O Playwright CLI permite automatizar a inspeção visual e a interação com a aplicação sem uma integração via MCP.
* **O que o agente faz:** Abre o browser, captura screenshots, registra snapshots e verifica a renderização das seções implementadas, em vez de apenas assumir que a interface ficou correta.
* **Quando é especialmente útil:** Quando os critérios de aceitação incluem estrutura visual, presença de CTAs e consistência de layout.
* **Mudança na validação:** Ela deixa de ser puramente textual e passa a observar o comportamento real da interface.

### 5. Screenshots como artefato de aceitação
* **Referência futura:** Os snapshots gerados durante a execução podem orientar evoluções futuras da mesma feature.
* **Uma feature "grudando" na outra:** A próxima implementação pode comparar sua saída com evidências visuais já aceitas anteriormente.
* **Em Harness Engineering:** Os screenshots podem virar parte dos critérios de aceitação e ajudar a preservar a continuidade entre entregas sucessivas.

### 6. Entrega parcial com links preparados para a próxima feature
* **Correta mesmo incompleta:** A landing page foi considerada correta sem navegação funcional em `create account` e `login`.
* **Contrato de integração:** Os links existem para a próxima feature, mas não precisam concluir o fluxo enquanto a autenticação não foi implementada.
* **Feature bem recortada:** Em SDD, ela entrega o que foi especificado agora e deixa pontos de extensão explícitos para o próximo passo.
* **Resultado:** Uma sequência de incrementos conectados, em vez de uma tentativa de resolver tudo de uma vez.

### 7. Commit automatizado com descrição contextual
* **Mais que um `git commit` mecânico:** O agente usa o diff para produzir uma mensagem e uma descrição alinhadas ao que foi alterado.
* **Rastreabilidade:** O histórico passa a refletir a intenção e o escopo da mudança, não só um texto genérico escrito às pressas.
* **Em times com muitas entregas pequenas:** Reduz o atrito na revisão e facilita entender por que determinada alteração entrou naquela branch.

### 8. Pull request com sumário, testes e checklist de revisão
* **Três frentes:** A pull request gerada automaticamente traz o resumo da mudança, as evidências de validação e os pontos de revisão humana.
* **No exemplo:** Aparecem `npm test`, build executado, smoke test manual no browser e a orientação para verificar se a identidade visual corresponde ao estilo minimalista definido no PRD.
* **Limite do modo agente:** A automação acelera a produção e a documentação da mudança, mas a revisão final continua dependendo de julgamento humano.
* **Onde o humano mais pesa:** Nos aspectos visuais e na aderência ao produto.

### 9. Especificação detalhada como mecanismo de assertividade
* **Efeito principal:** Não é garantir que tudo funcione de primeira, e sim aumentar a qualidade das decisões tomadas durante a execução.
* **Recorte claro:** Quanto mais claro o recorte da feature, mais cedo aparecem edge cases, dependências e pontos de integração entre etapas do projeto.
* **Antecipar incertezas:** Em vez de descobrir os problemas só no fim, o processo transforma parte deles em instruções verificáveis.
* **Continuidade:** Essa é a base para uma feature evoluir naturalmente para a próxima sem perder coerência arquitetural ou funcional.

## Aula 4: Feature de autenticação e guidance

A **autenticação** é tratada como **Core Feature**: a base de acesso da área interna, com escopo técnico maior que o da landing page. A aula mostra como ela se **costura** à feature anterior por meio de um **stub**, como a especificação cobre fluxos, persistência e infraestrutura, e como o plano divide o trabalho em **stages e steps**. Também introduz um **guidance mínimo** no `CLAUDE.md`, dentro da ideia de guidance progressivo.

---

### 1. Autenticação como Core Feature
* **Base operacional:** A autenticação é uma Core Feature quando estabelece a base da área interna do sistema.
* **Infraestrutura de acesso:** Não é um detalhe isolado; sustenta rotas protegidas, sessão de usuário e redirecionamento para `/app`.
* **Escopo técnico maior:** Precisa articular persistência, leitura de sessão, formulários, validação e fluxo de navegação.

### 2. Costura entre features
* **Feature não nasce isolada:** Ela precisa se conectar ao que a anterior deixou preparado, partindo do bootstrap já criado.
* **Exemplo:** O `getSession` em `_lib/session.ts` existe como stub justamente para permitir essa continuidade, mesmo antes da autenticação real.
* **Ganho:** A costura reduz retrabalho e cria pontos de extensão explícitos.
* **Por que importa em SDD:** É essencial quando o desenvolvimento evolui por incrementos encadeados.

### 3. Stub como contrato provisório
* **Definição:** Um stub é uma implementação mínima que preserva a interface esperada enquanto a lógica definitiva ainda não existe.
* **Neste caso:** `getSession` retorna `null`, não porque essa seja a regra final, mas porque a Feature 1 precisava deixar um contrato utilizável pela Feature 2.
* **Valor:** Permite integração progressiva sem bloquear o avanço das próximas entregas.

### 4. Especificação detalhada para fluxos de autenticação
* **Fluxos cobertos:** A especificação descreve `register`, `login` e `logout` em nível operacional.
* **O que inclui:** Páginas, formulários, `server actions`, validações, consulta de usuário, verificação de password e decisões de redirecionamento.
* **Mais back-end, spec maior:** É preciso cobrir estados, transições e regras de persistência com mais precisão.

### 5. Data flow como guia de implementação
* **Função:** O data flow transforma requisitos em uma sequência executável de passos.
* **Registro:** Parte do acesso à rota, passa pelo submit do form, executa validações e decide se cria ou rejeita o usuário.
* **Login:** Inclui a busca do usuário e a verificação de credenciais.
* **Logout:** Encerra a sessão.
* **Ganho:** O encadeamento evita lacunas entre interface, regra de negócio e persistência.

### 6. Decisões técnicas e assumptions
* **Decisões técnicas:** Registram escolhas feitas durante a definição da feature, como modelagem, contratos e abordagem de implementação.
* **Assumptions:** Representam inferências não confirmadas explicitamente, mas necessárias para o sistema avançar.
* **Por que separar:** Permite revisar o que foi decidido conscientemente e o que ainda depende de validação.

### 7. Correlação entre critérios de aceitação e testes
* **Critério útil não fica solto:** Ele precisa apontar, a partir do PRD, para recursos implementados e para testes que comprovem seu atendimento.
* **Rastreabilidade:** A correlação entre critério, recurso e teste facilita validar se a feature realmente entrega o comportamento esperado.
* **Em autenticação:** É especialmente relevante, porque pequenos desvios de fluxo comprometem acesso, segurança e experiência do usuário.

### 8. Especificação ampliada por persistência e infraestrutura
* **Além da interface:** Com banco de dados, SQL, modelagem em Prisma, variáveis de ambiente e Docker Compose, a especificação passa a cobrir também a infraestrutura de execução.
* **Documento mais denso:** Isso explica por que a autenticação gera mais conteúdo do que uma landing page.
* **Detalhe não é excesso:** Ele reflete o número maior de componentes que precisam funcionar em conjunto.

### 9. Plano em stages e steps
* **Organização:** O plano de execução divide a implementação em stages e steps para reduzir ambiguidade operacional.
* **Etapas menores:** Em vez de pedir "implemente autenticação", a feature já separa pré-requisitos, fundação de banco, Prisma, autenticação e `server actions`.
* **Ganho:** A decomposição melhora a previsibilidade do agente e facilita acompanhar progresso, dependências e ordem de construção.

### 10. Guidance mínimo no `CLAUDE.md`
* **Instruções permanentes:** Mantida a separação entre especificação e guidance, o `CLAUDE.md` pode carregar regras fixas para evitar repetir prompts operacionais.
* **Regra usada:** `Load Next Best Practices skill at the start of any session that will touch code TS, TSX, route, server actions, Prisma, etc.`
* **Guidance leve:** Não define toda a execução, mas orienta o agente a iniciar com boas práticas adequadas ao tipo de código.
* **Efeito:** Reduz fricção sem ainda entrar em um harness mais rígido.

### 11. Branch por feature e execução isolada
* **Trabalho isolado:** Criar uma branch com o nome da feature separa o trabalho do fluxo principal e preserva a rastreabilidade entre especificação e implementação.
* **Prática repetida:** Já vinha do fluxo anterior e é aplicada novamente para a F02 antes de acionar o agente.
* **Quando é mais útil:** Quando a feature altera banco, sessão e rotas, porque concentra mudanças correlatas em um único contexto de revisão.

### 12. Foco em SDD com guidance progressivo
* **Ponto central:** Não é maximizar o controle do agente desde o início, mas aplicar guidance progressivo.
* **Primeiro:** A especificação estrutura o problema.
* **Depois:** Pequenas instruções permanentes refinam o comportamento do agente.
* **Por fim:** Mecanismos mais intencionais, como Harness Engineering, entram quando houver necessidade de controle mais forte.
* **Ideia preservada:** A especificação conduz, e o guidance complementa.

## Aula 5: Playwright-cli e potenciais problemas

O **Playwright CLI** permite que o agente opere o navegador por **linha de comando e skills**, em vez de depender do MCP. A aula explica o **Headless Mode**, o preview em outros ambientes, o erro comum de instalar o **pacote errado** e o comando que adiciona a skill. Fecha com um alerta: uma saída **bem organizada** do agente ainda pode estar desconectada do contexto real do projeto.

---

### 1. Playwright CLI como alternativa ao uso via MCP
* **O que é:** Uma forma de operar o Playwright orientada ao uso por agentes de IA, via linha de comando e skills, em vez da interação predominante via MCP.
* **O que muda:** Em relação ao uso anterior para automação visual, a diferença está no canal de operação: o agente executa capacidades do navegador por comandos e instruções encapsuladas em uma skill.
* **Ganho:** Tende a melhorar a velocidade e a fluidez em certos fluxos agentivos.
* **Onde mais ajuda:** Quando o objetivo é testar ou inspecionar a aplicação sem depender da mediação típica do MCP.

### 2. Execução em Headless Mode e inspeção opcional
* **Headless Mode:** O navegador pode rodar como processo, sem abrir a interface gráfica na tela.
* **Vantagem:** Reduz atrito operacional e favorece automações rápidas, porque o agente navega e testa sem ocupar a sessão visual do desenvolvedor.
* **Inspeção quando necessário:** Ainda é possível pedir a abertura do navegador e observar diretamente o que está sendo executado.

### 3. Preview em ambientes como Claude Desktop e comportamento semelhante no Codex
* **Preview:** Em ambientes como Claude Desktop, a execução pode ser acompanhada por uma visualização do que está sendo desenvolvido.
* **Apoio de observabilidade:** Permite verificar o resultado da automação mesmo quando a interação principal ocorre por CLI.
* **No Codex:** O mesmo padrão tende a se repetir, desde que a skill correspondente esteja instalada e disponível no ambiente.

### 4. Erro comum de instalação: Playwright normal no lugar do Playwright CLI
* **Ponto mais sensível:** Distinguir o pacote correto na instalação.
* **Variante certa:** Em vez de instalar apenas o Playwright padrão, é necessário usar a variante de CLI com a referência adequada.
* **Por que o erro acontece:** Muitos modelos interpretam o pedido de forma imprecisa e instalam o pacote errado.
* **Consequência:** O Playwright normal não entrega automaticamente o fluxo baseado em skill de que o agente precisa para operar dessa forma.

### 5. Instalação da skill com `playwright-cli install --skills`
* **Comando:** Depois de instalar o Playwright CLI, `playwright-cli install --skills` adiciona ao computador a skill que expõe essas capacidades ao agente.
* **Ponte prática:** A skill liga o agente aos comandos de automação; sem ela, o binário pode existir, mas o fluxo agentivo fica incompleto.
* **Com a skill presente:** O agente consegue usar o Playwright CLI para testar a aplicação de forma integrada ao ambiente de desenvolvimento.

### 6. Capacidades expostas pela skill
* **Testes e registro:** Geração de testes, `storage state`, `tracing`, `video recording` e captura de snapshots.
* **Interação e inspeção:** Navegação, uso de teclado e mouse, manipulação de abas, acesso a `network` e `dev tools`.
* **Ponto operacional único:** Reúne em um só lugar várias capacidades úteis para validação funcional e inspeção do browser.
* **Menos improviso:** Em vez de improvisar comandos isolados, o agente atua sobre um conjunto de ações já organizadas e documentadas.

### 7. Sinais de problema em saídas geradas pelo agente
* **O que observar:** Sumários com etapas como fundação, estágios, rotas, testes de integração e instruções locais para subir banco, copiar `.env`, rodar migração, iniciar a aplicação e executar testes.
* **O que verificar:** Se esse conteúdo corresponde de fato ao contexto do projeto.
* **Preocupação real:** Não são os comandos em si, mas a possibilidade de a IA produzir uma sequência plausível sem estar ancorada no guidance correto.
* **Desvio comum:** A saída parece organizada, porém pode introduzir dependências, etapas ou infraestrutura que não eram necessárias.

## Aula 6: Acessando feature e entendendo problemas

Ao acessar a feature de autenticação, fica claro que **guidance insuficiente** gera código sem execução real. A aula mostra que o problema não está só no prompt, mas no **sistema ao redor** do agente, e apresenta o **harness** como a camada que automatiza ambiente, portas e processos. Validar passa a significar **percorrer o fluxo real** da aplicação, o que abre caminho para deslocar a revisão humana para a **pull request**.

---

### 1. Guidance insuficiente gera código sem execução real
* **Guidance zero:** Produz um agente que escreve código, mas não necessariamente valida o que implementou no ambiente real.
* **Sintoma mais claro:** Faltam passos operacionais básicos, como criar `.env.local`, subir dependências com Docker, aplicar migrações e iniciar a aplicação.
* **Modelo forte não compensa:** Ele não substitui limites, critérios e instruções de comportamento.
* **Consequência:** A implementação pode parecer correta no diff e ainda assim falhar no primeiro acesso local.

### 2. O problema não está só no prompt, mas no sistema ao redor
* **Alcance da skill:** `Next Best Practice` ajuda na qualidade do código, mas não cobre o ciclo operacional completo da feature.
* **Boundaries explícitos:** O agente precisa saber que "implementar" inclui preparar o ambiente, executar comandos e verificar se a aplicação realmente sobe.
* **Sem esse contrato:** Ele tende a parar no nível mais barato: gerar arquivos e encerrar a tarefa.
* **Resultado:** Desperdício de token com tentativas reativas e correções manuais.

### 3. Harness reduz atrito operacional recorrente
* **Definição:** Harness é a camada de automação que encapsula tarefas repetitivas de execução, inicialização e recuperação do ambiente.
* **Por que existe:** Evita que o agente improvise, a cada rodada, comandos como `docker compose up -d`, cópia de variáveis, migrações e gerenciamento de processos.
* **Com a infraestrutura pronta:** O agente opera com menos ambiguidade e menos chance de travar em detalhes periféricos.
* **Deslocamento de esforço:** Sai do improviso operacional e vai para a validação da feature.

### 4. Scripts de ambiente precisam tratar portas, processos e estado prévio
* **Ambiente raramente limpo:** Conflitos com processos antigos fazem parte do fluxo normal entre uma execução e outra.
* **Exemplo:** Um servidor Next já rodando em background mostra por que scripts de subida e descida precisam detectar portas ocupadas, matar processos anteriores e reiniciar com previsibilidade.
* **Sem esse tratamento:** O agente entra em tentativas sucessivas, gasta contexto e consome token em problemas que deveriam estar automatizados.
* **Definição de pronto:** A robustez operacional faz parte dela.

### 5. Validar a feature exige acessar o fluxo real da aplicação
* **De onde vem a confirmação:** Da execução do fluxo de usuário, não apenas da leitura do código gerado.
* **Passos da validação:** Abrir a aplicação, criar uma conta, preencher as restrições de senha esperadas e observar o comportamento após o envio.
* **O que o teste confirma:** Interface, backend, banco e navegação ao mesmo tempo.
* **Sem execução:** Se o agente só "digitou código", esse tipo de evidência simplesmente não existe.

### 6. O redirecionamento para `/app` prepara a integração com a próxima feature
* **Ponto novo:** Com as rotas e o redirecionamento já definidos, resta verificar se essa costura foi implementada de forma utilizável no sistema em execução.
* **Comportamento:** Após criar a conta, o usuário é enviado para `/app`, ponto de entrada previsto para a próxima feature, a do dashboard.
* **Superfície de integração:** A feature atual não foi construída isoladamente; ela já entrega o que outra feature vai consumir.
* **Em SDD:** Esse tipo de preparação reduz retrabalho entre etapas consecutivas.

### 7. Login e registro precisam ser avaliados como fluxo autenticado
* **Estado de sessão:** A presença da página de login só faz sentido quando observada junto dele.
* **Efeito no teste manual:** Se o usuário já está autenticado, o sistema pode redirecioná-lo diretamente, o que altera a forma de testar a navegação.
* **Evitar falsos diagnósticos:** Pode parecer que uma rota não existe quando, na verdade, a sessão ativa está mudando o comportamento.
* **Regra:** Testar feature autenticada exige controlar explicitamente o estado do usuário.

### 8. Agente maduro desloca a revisão para a pull request
* **Foco humano:** Quando o agente está bem domado por guidance e harness, a atenção sai da operação manual e vai para a revisão do resultado.
* **Fluxo esperado:** O agente executa, valida, commita e abre a pull request; a pessoa faz a inspeção final do código e dos artefatos gerados.
* **Revisão continua:** Ela não é eliminada; muda apenas o ponto de intervenção.
* **Ganho principal:** Transformar execução assistida em pipeline repetível.

### 9. Plataformas com execução integrada ampliam esse modelo
* **Migração possível:** Com ambiente e harness organizados, a execução pode sair do terminal local para plataformas que já oferecem shell, processos e automação integrados.
* **Mesma lógica:** Vale para ferramentas diferentes, como soluções da própria Claude ou apps com recursos semelhantes.
* **Onde está o valor:** Em delegar não só a escrita do código, mas também a operação controlada do ciclo de desenvolvimento.
* **Requisito que não muda:** Instruções claras e infraestrutura previsível.

## Aula 7: Claude Desktop e Testes E2E com preview

O trabalho com agentes sai da IDE única e passa para **consoles de orquestração**, em que cada sessão nasce vinculada a um repositório e a uma branch. A aula usa o **preview** para acompanhar **testes E2E** em tempo real, com os **critérios de aceitação** servindo de roteiro para a navegação do agente. A conclusão é que a visualização ajuda, mas a qualidade da validação depende da clareza do **guidance** e da **especificação**.

---

### 1. Orquestração de sessões e agentes fora da IDE
* **Mudança de modelo:** O fluxo tende a sair de uma única IDE e migrar para a coordenação de múltiplas sessões, agentes e branches.
* **Nova unidade de trabalho:** Deixa de ser apenas o arquivo aberto e passa a incluir contexto de execução, branch ativo e capacidade de gerar pull requests.
* **Consoles de orquestração:** Claude Desktop, Codex App e recursos equivalentes no Cursor cumprem esse papel, não apenas o de editores.
* **Por que importa:** Trabalhar com agentes exige observar estado, progresso e resultado operacional, e não só escrever código.

### 2. Ambiente, repositório e branch como contexto operacional
* **Sessão já vinculada:** A sessão do agente nasce ligada ao repositório e ao branch corretos, como `F02 Authentication System`.
* **Menos erro operacional:** Em fluxos com pull request, o agente já trabalha no contexto em que a mudança será proposta.
* **`Worktree` como evolução:** Fica para o paralelismo; aqui o foco está em uma única sessão com contexto bem definido.
* **Local e remoto:** Os dois ambientes seguem a mesma lógica: o agente precisa saber onde está executando e sobre qual código está atuando.

### 3. Diff e preview como superfícies complementares
* **`diff`:** Continua útil para inspecionar alterações, mas perde eficiência quando o volume de arquivos cresce.
* **`preview`:** Mostra o comportamento do sistema em execução enquanto o agente interage com a aplicação.
* **Efeito observável:** Em vez de validar apenas a mudança textual, valida-se o que de fato acontece na aplicação.
* **Por que a distinção importa:** Testes E2E e critérios de aceitação dependem de comportamento, navegação, renderização e estado da interface.

### 4. Setup de preview com `.claude/launch.json`
* **Arquivo de configuração:** O `preview` é configurado por um arquivo como `.claude/launch.json`, que define como o sistema deve ser iniciado para inspeção interativa.
* **Ponto de entrada padronizado:** Transforma a execução manual em uma forma repetível de testar a aplicação.
* **Vantagem prática:** Torna previsível o ato de "subir o sistema" para o agente e para a interface de acompanhamento.
* **Resultado:** Quando a ferramenta entende esse setup, consegue abrir a aplicação e expor a execução em tempo real.

### 5. Critérios de aceitação como roteiro executável
* **Além do alinhamento:** Nas features 01 e 02 já especificadas, os critérios deixam de ser apenas texto e passam a orientar a navegação do agente.
* **Como funciona:** Quando o comando pede para subir o sistema e navegar pelos critérios, o agente usa a especificação para decidir quais páginas abrir, quais campos preencher e quais resultados verificar.
* **Implementação e validação mais próximas:** O teste segue a intenção funcional documentada.
* **Ganho real:** Não está só em automatizar cliques, mas em automatizar a leitura do que precisa ser comprovado.

### 6. Execução E2E observável em tempo real
* **Use cases visíveis:** Ao carregar a página, abrir o registro, validar o login e testar senha fraca, o agente materializa os use cases em interações que podem ser vistas.
* **O que o preview mostra:** Navegação, preenchimento de formulário, renderização correta e respostas do sistema, passo a passo.
* **Utilidade principal:** Depuração e confiança operacional, porque se enxerga o teste enquanto ele acontece.
* **Valor novo:** O Playwright pode estar por baixo dos panos, mas a novidade é a observabilidade integrada à sessão do agente.

### 7. Dependências entre features e resultados esperados
* **`404` nem sempre é falha isolada:** Um redirecionamento assim pode refletir a dependência explícita de uma feature ainda não concluída.
* **Leitura correta:** Comparar o comportamento observado com o critério de aceitação real, e não apenas com a expectativa genérica de "não pode dar erro".
* **Limite de responsabilidade:** Em fluxos encadeados, parte da validação é reconhecer onde termina a responsabilidade da feature atual.
* **O que isso evita:** Corrigir como bug algo que é uma lacuna planejada para uma etapa posterior.

### 8. Logs, sessão e depuração de fluxo autenticado
* **Complemento do preview:** Os logs mostram o que a interface não revela com precisão, especialmente em autenticação e gerenciamento de sessão.
* **Limpar o estado:** Para testar e-mail duplicado, o agente precisa fazer logout, limpar a sessão e voltar ao estado inicial; sem isso, o teste seguinte herda contexto indevido.
* **Defeito de estado:** Um problema como cookie stale em `getSession` deixa de ser apenas visual.
* **Sessão é parte do teste:** Em testes E2E de autenticação, controlá-la não é apenas preparação do ambiente.

### 9. Guidance explícito para profundidade de teste
* **Sem instrução para testar:** O agente tende a executar apenas um smoke test básico: subir a aplicação, verificar superficialmente e encerrar.
* **Com guidance preciso:** O comportamento muda, porque ficam definidos os use cases, as histórias de usuário e os critérios que ele deve cobrir.
* **Onde vale:** Tanto em execução interativa quanto em pipelines de CI/CD.
* **Conclusão:** A qualidade da validação depende menos da ferramenta isolada e mais da clareza com que o objetivo de teste foi especificado.

### 10. Observabilidade é útil, mas não exige supervisão contínua
* **Sem assistir a tudo:** Ver o agente trabalhar em tempo real é valioso, mas o operador não precisa acompanhar cada passo.
* **Inspeção sob demanda:** Com o fluxo bem configurado, o preview é usado quando há dúvida, bug ou necessidade de auditoria do comportamento.
* **Foco operacional:** Definir bem o que deve ser testado e interpretar corretamente os resultados produzidos.
* **O principal:** A interface visual ajuda, mas o que mais conta é a qualidade do guidance e da especificação.

## Aula 8: Codex App - Avaliando critérios

O mesmo pedido de **verificar critérios de aceitação** é feito agora no **Codex App**, que se comporta de forma diferente do Claude Desktop. Sem guidance específico, o agente amplia o escopo, **gasta mais tokens** e valida por análise de código, sem abrir o navegador. A aula reforça que **harness e guidance** contêm a variação entre ferramentas e modelos, e que é preciso separar **limitação da plataforma** de **instrução incompleta**.

---

### 1. Codex App como ambiente alternativo de execução agentiva
* **Ambiente semelhante:** Assim como o Claude Desktop e outras plataformas assistidas, opera sobre um projeto, uma branch e um conjunto de instruções.
* **Diferença relevante:** Não está apenas na interface, mas no comportamento emergente do agente ao interpretar o pedido.
* **Capacidade equivalente, conduta diferente:** Duas ferramentas parecidas podem divergir na forma de explorar o código, validar critérios e consumir recursos.

### 2. Avaliação de critérios sem guidance específico
* **Pedido genérico:** Com apenas "verifique se os critérios de aceitação das features 01 e 02 estão sendo atendidos", o agente precisa inferir sozinho o método de validação.
* **Escopo aberto:** Mesmo com PRD, docs e critérios definidos, a ausência de guidance operacional abre espaço para interpretações diferentes.
* **Expansão da tarefa:** Em vez de apenas navegar e validar comportamento, o agente pode auditar código, cruzar testes com especificação e investigar além do solicitado.

### 3. Proatividade do agente versus custo de tokens
* **Nem sempre desejável:** A proatividade pode atrapalhar em fluxos agentivos.
* **Custo maior:** Inspecionar rotas, módulos de autenticação e consistência entre testes e PRD sem pedido amplia o custo computacional e consome tokens em tarefas de baixo valor para o objetivo imediato.
* **O problema real:** Não é o agente encontrar mais coisas, e sim fazer trabalho extra quando o operador precisava de uma verificação mais restrita e previsível.

### 4. Variação entre modelos e ferramentas
* **Vieses distintos:** Agentes diferentes, ou o mesmo agente sobre modelos diferentes, tendem a enviesar a execução de maneiras próprias.
* **Exemplo:** Um ambiente pode privilegiar a validação por navegação e outro aprofundar a análise estrutural do código, mesmo com prompts muito parecidos.
* **Contenção:** Harness e guidance não são acessórios; reduzem a variação comportamental entre ferramentas e versões de modelo.

### 5. Harness como controle evolutivo do comportamento
* **Evolui com o modelo:** Como camada de automação e controle, o harness precisa acompanhar o modelo usado pelo agente.
* **Por quê:** Mudanças de modelo alteram heurísticas implícitas de execução, profundidade de análise e escolha de ferramentas.
* **Sem ajuste contínuo:** O mesmo prompt deixa de produzir resultados comparáveis ao longo do tempo.

### 6. Limite da validação sem navegador
* **Como foi feita:** A resposta do agente deixa claro que a verificação ocorreu via Shell, com análise estática de código, testes automatizados e build estático, mas sem Playwright.
* **O que foi validado:** A implementação e a consistência estrutural.
* **O que faltou:** Uma confirmação comportamental no navegador.
* **Impacto na confiança:** Para critérios que dependem de fluxo real de interface, redirect e navegação, essa diferença de método afeta diretamente o grau de confiança do resultado.

### 7. Critérios parcialmente atendidos por ausência da rota `/app`
* **Critério em questão:** Na feature de autenticação, "lands on app" depende da existência funcional da rota `/app`.
* **Destino inexistente:** Se há redirect após login ou registro, mas o destino ainda não foi implementado, o critério não pode ser marcado como totalmente atendido.
* **Avaliação correta:** Parcial, porque o fluxo aponta para um estado esperado cuja superfície final ainda não existe.

### 8. Diferença entre capacidade da ferramenta e instrução dada
* **Ausência não é incapacidade:** O Playwright não ter sido usado na execução não significa que a ferramenta não consiga usá-lo.
* **Instrução explícita:** Com um guidance como "valide os critérios com Playwright", o agente pode mudar a estratégia e incluir navegação automatizada.
* **Lição prática:** Separar a limitação real da plataforma da limitação induzida por instrução ambígua ou incompleta.

### 9. Observabilidade do processo no Codex App
* **O que o painel expõe:** Diffs, arquivos staged, terminal, árvore de arquivos, skills carregadas e sumário da execução.
* **Auditoria do caminho:** Permite examinar não apenas o resultado final, mas também o percurso escolhido pelo agente.
* **Em fluxos de SDD:** Ajuda a revisar se o agente executou exatamente o tipo de validação solicitado ou se desviou para uma investigação mais ampla.

## Aula 9: Agentes com Cursor

O **Cursor** reúne IDE e superfície agentiva no mesmo workspace, e o resultado depende também do **modelo ativo**. A aula mostra que referências explícitas ao PRD e às features melhoram o pedido, mas **pedir testes E2E não garante** o uso da ferramenta esperada. Leitura ampla do repositório, instalações improvisadas e mudanças não solicitadas reforçam o **harness** como requisito de confiabilidade.

---

### 1. Cursor como ambiente agentivo dentro da IDE
* **Duas camadas:** Uma IDE tradicional e uma superfície agentiva capaz de ler contexto, executar tarefas e operar sobre o projeto.
* **Diferença relevante:** Em comparação com Claude Desktop e Codex App, a orquestração acontece dentro do workspace da própria ferramenta.
* **Fluxo único:** Aproxima edição, contexto de branch, seleção de modelo e execução automatizada.
* **Efeito prático:** Reduz a troca de contexto, mas aumenta a necessidade de controlar explicitamente como o agente deve agir.

### 2. Seleção automática e manual de modelos
* **Modo Auto:** A ferramenta tenta balancear custo, velocidade e qualidade, escolhendo o modelo que considera mais adequado para a tarefa.
* **Seleção manual:** O operador força um perfil específico, como um modelo premium ou mais capaz.
* **Por que importa:** Velocidade, profundidade de leitura do repositório e tipo de decisão tomada dependem diretamente do modelo.
* **Não é configuração única:** Em fluxos agentivos, o resultado de "usar Cursor" também é função do modelo ativo.

### 3. Prompt com referências explícitas ao contexto do projeto
* **Tarefa ancorada:** Referenciar `@PRD`, `@01` e `@02` liga o pedido à especificação e às features já existentes.
* **Vínculo com critérios:** Em vez de solicitar apenas "faça testes", o comando aponta os critérios de aceitação que devem ser validados.
* **"Testes end-to-end":** Incluir a expressão reduz ambiguidade e força uma interpretação mais operacional do pedido.
* **Objetividade:** Quanto mais objetivo o prompt, menor a chance de uma validação superficial ou apenas declarativa.

### 4. Validação real depende do mecanismo de teste usado
* **Pedir E2E não basta:** Considerada a distinção entre validação interna e Playwright, o pedido não garante, por si só, que o agente usará o mecanismo esperado.
* **Sem guidance para Playwright CLI:** O Cursor pode instalar o Playwright padrão com Chromium e montar seu próprio caminho de execução no ambiente local.
* **Resultado:** Um teste funcional em algum grau, mas não necessariamente alinhado ao harness desejado.
* **O problema:** Não é só "testar", e sim testar com a ferramenta, o fluxo e os artefatos de observabilidade corretos.

### 5. Leitura ampla do repositório e efeitos colaterais no ambiente
* **Antes de agir:** O agente percorre arquivos do projeto para inferir estrutura, dependências e pontos de integração.
* **Dois lados:** Melhora a capacidade de decisão, mas aumenta o custo de execução e pode levar a mudanças não solicitadas, como alterações em `globalsetup.ts`.
* **Sem limites claros:** O agente passa de executor para reconfigurador do projeto.
* **Sinal de alerta:** A autonomia precisa de fronteiras operacionais.

### 6. Velocidade de execução e modelos proprietários
* **TPS elevado:** Uma taxa alta de processamento sugere que a ferramenta pode estar usando modelos próprios ou uma rota de inferência diferente dos modelos mais lentos e deliberativos.
* **Fluidez não é aderência:** Respostas rápidas dão sensação de fluidez, mas não garantem melhor aderência ao processo definido.
* **Risco na validação:** Velocidade sem controle pode apenas acelerar decisões erradas ou instalações desnecessárias.
* **Critério relevante:** A confiabilidade do fluxo, não apenas o throughput.

### 7. Múltiplas sessões e orquestração de agentes
* **Mais capacidade, mais concorrência:** Várias sessões do Cursor em paralelo ampliam a capacidade operacional, mas disputam arquivos, dependências e estado do workspace.
* **Orquestração × desenvolvimento:** Mesmo quando as duas ferramentas coexistem na mesma interface, ainda existe um problema de coordenação entre agentes.
* **Sem convenções claras:** Duas sessões podem competir por setup, testes ou mudanças estruturais.
* **Exigência:** O paralelismo agentivo pede disciplina de contexto, isolamento e regras de execução.

### 8. Harness como camada de controle
* **O que padroniza:** Ambiente, comandos, dependências e critérios de validação, para que agentes diferentes produzam resultados comparáveis.
* **Peça que falta:** Evita instalações improvisadas, mudanças colaterais e escolhas implícitas de ferramenta.
* **Menos variabilidade:** Cada plataforma e cada modelo têm peculiaridades; o harness transforma expectativas em execução reproduzível.
* **De conveniência a requisito:** Quando o agente recebe liberdade demais, o harness passa a ser condição de confiabilidade.

## Aula 10: PR e próximos passos

Encerrar uma feature vai além do **merge da PR**: exige sincronizar a `main`, remover só a branch certa e preservar **evidências de teste**. A aula também mostra o descarte de **artefatos fora do escopo** gerados pelo agente. Por fim, apresenta a **feature 3** (`video upload`) como ponto de transição do fluxo sequencial para o **desenvolvimento paralelo** orientado por dependências.

---

### 1. Fechamento seguro da feature antes de avançar
* **Mais que merge:** O fluxo correto inclui confirmar o estado da branch principal com `git checkout main` e `git pull`.
* **Remoção específica:** Apaga-se apenas a branch local que já foi integrada.
* **O que o cuidado evita:** Apagar branches ainda úteis, especialmente quando existem outras linhas de trabalho abertas no repositório.
* **Risco com agentes:** Comandos vagos para deletar branches podem ser interpretados de forma ampla demais.

### 2. Estado da sessão e rastreabilidade de validação
* **Histórico inconsistente:** Mesmo com test plan e sessões de agente, o registro de validação pode se perder quando a sessão é limpa ou trocada.
* **Sintoma:** O sistema pode indicar que nenhum teste foi executado, ainda que uma execução anterior tenha ocorrido em outra sessão.
* **O que isso mostra:** O trabalho feito não é invalidado, mas a rastreabilidade depende do contexto ativo da sessão, e não apenas do estado do código.
* **Como resolver:** Preservar as evidências de teste de forma observável na PR ou em artefatos persistentes.

### 3. Remoção de artefatos gerados fora do objetivo
* **Nem tudo fica:** Nem todo código ou estrutura criada pelo agente deve ser mantido.
* **Exemplo:** A pasta `e2e`, gerada automaticamente com testes Playwright, foi removida porque não fazia parte do objetivo imediato da etapa.
* **Critério de permanência:** O agente pode propor caminhos tecnicamente plausíveis, mas o que vale é o alinhamento com o plano da feature.
* **Em SDD:** Especificação e escopo valem mais do que iniciativa não solicitada do agente.

### 4. Feature 3 como ponto de transição arquitetural
* **Mais que uma entrega sequencial:** A feature 3, `video upload`, é pré-requisito para uma etapa posterior em que múltiplas frentes poderão avançar em paralelo.
* **Implementação isolada:** Quando outras features dependem estruturalmente de uma, implementá-la sozinha reduz bloqueios e prepara o repositório para paralelismo real.
* **Ganho:** Não está só na funcionalidade, mas na liberação de uma nova topologia de trabalho.

### 5. Desenvolvimento paralelo orientado por dependências
* **Momento da virada:** Depois do fluxo sequencial das primeiras features, o avanço está em identificar quando o grafo de dependências permite executar itens simultaneamente, citado como `Wave 3`.
* **Fim da fila linear:** O projeto passa a explorar a independência entre features para distribuir a implementação em paralelo.
* **Papel do SDD:** A especificação explicita dependências, fronteiras e critérios suficientes para cada frente evoluir com menos ambiguidade.

### 6. Uso do agente para acelerar etapas intermediárias
* **Sem acompanhar cada passo:** Nem toda feature precisa disso quando o objetivo principal é destravar a próxima fase do projeto.
* **Escolha de throughput:** Pedir ao agente que implemente a feature 3 até deixá-la pronta reduz o tempo de observação manual e concentra a atenção humana na mudança de estratégia do projeto.
* **Quando faz sentido:** Quando a feature é necessária como fundação para ondas paralelas de desenvolvimento.
* **Mudança de foco:** Sai da execução detalhada de uma única entrega e vai para a preparação do sistema de trabalho.

## Aula 11: Finalizando feature bloqueante

Esta aula conclui a feature de **upload**, a **fundação bloqueante** do produto, e explica como organizar o backlog em **waves** a partir de um **gráfico de dependências**. O PRD aparece como **instrumento de raciocínio** sobre precedência e bloqueios, não como template a copiar. Com a feature validada na prática e integrada à `main`, a base fica pronta para o desenvolvimento paralelo.

---

### 1. Classificação por waves
* **Viabilidade de execução:** Features com dependências explícitas não devem ser implementadas apenas por ordem intuitiva; precisam ser agrupadas pelo que é viável executar.
* **O que são waves:** Rodadas nas quais cada feature pode ser desenvolvida sem bloquear outra indevidamente.
* **Regra de agrupamento:** Features sem dependência entre si podem ficar na mesma wave; quando uma exige a base da outra, entra em uma wave posterior.
* **Ganho:** Reduz retrabalho e dá previsibilidade ao uso de agentes em paralelo.

### 2. Gráfico de dependências entre features
* **Do implícito ao operacional:** O gráfico transforma relações implícitas em estrutura de trabalho.
* **Itens não isolados:** Em vez de tratar cada item do PRD separadamente, explicita quais capacidades precisam existir antes que outras façam sentido técnico.
* **Ganho:** Evita integrações improvisadas e ajuda a construir features que já "conversem" entre si desde a origem.
* **Limite:** Não elimina ajustes posteriores; apenas reduz o acoplamento acidental e a necessidade de gambiarra.

### 3. Feature de upload como fundação bloqueante
* **Base do produto:** A feature de upload sustenta várias capacidades posteriores.
* **O que depende dela:** Sem enviar um vídeo, não faz sentido implementar cadastro completo do conteúdo, categorização, tags ou processamento com OpenAI e Whisper para transcrição.
* **Dependência funcional:** Não é organizacional; as features seguintes precisam de um artefato já persistido e disponível no sistema.
* **Gargalo do roadmap:** Uma feature aparentemente isolada pode se tornar o principal deles.

### 4. Integração entre features sem remendos
* **Menos atrito:** As features tendem a se integrar melhor quando a especificação define corretamente contratos, responsabilidades e ordem de entrega.
* **Objetivo:** Não é garantir compatibilidade perfeita em todos os cenários, mas preparar o terreno para que cada entrega futura reutilize a anterior sem remendos estruturais.
* **Importância em SDD:** O agente executa melhor quando as fronteiras entre as features já estão claras.
* **De onde vem a qualidade:** Mais do desenho das dependências do que de correções manuais posteriores.

### 5. PRD como instrumento de raciocínio, não como template fixo
* **Onde está o valor:** Não em copiar um documento específico, mas em entender a lógica usada para decompor o sistema.
* **Ponto central:** Modelar precedência, bloqueios e preparação entre features, de forma que uma implementação habilite a próxima.
* **Raciocínio arquitetural:** O PRD não é apenas um checklist de requisitos.
* **Efeito:** Com essa lógica bem construída, fica mais fácil decidir o que pode rodar em paralelo e o que precisa esperar.

### 6. Validação prática da feature de upload
* **Além do diff:** A implementação exige validação que vá além do diff e da revisão de código.
* **Teste realizado:** Com as ferramentas já estabelecidas, incluiu interação real com a drop zone e um arquivo de vídeo de amostra, disponibilizado para o agente e para testes manuais.
* **Menos ambiguidade operacional:** O agente não precisa inventar insumos de teste nem simular um fluxo incompleto.
* **Especificação executável:** Em features que manipulam arquivos, fornecer artefatos concretos de entrada faz parte dela.

### 7. Fechamento da feature antes da próxima fase
* **Incorporar à linha principal:** Antes do desenvolvimento paralelo, a feature concluída precisa entrar na linha principal do projeto.
* **Passos:** O merge da pull request, a remoção da branch e a sincronização com `main` consolidam a base sobre a qual as próximas waves serão planejadas.
* **O que evita:** Começar a próxima etapa sobre um estado divergente do repositório.
* **Com agentes:** O cuidado é ainda mais importante, porque o contexto de execução depende fortemente do estado real da branch.
