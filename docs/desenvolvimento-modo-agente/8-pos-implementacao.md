# Módulo 8 - Pós implementação

## Sumário

- [Aula 1: Especificando login para implementação](#aula-1-especificando-login-para-implementação)

- [Aula 2: Realizando ciclo completo de implementação](#aula-2-realizando-ciclo-completo-de-implementação)

- [Aula 3: Entendendo Workflow](#aula-3-entendendo-workflow)

- [Aula 4: Avaliando aspectos importantes pós-implementação](#aula-4-avaliando-aspectos-importantes-pós-implementação)

- [Aula 5: Seeds e atualizando init.sh](#aula-5-seeds-e-atualizando-initsh)

- [Aula 6: Revisando AGENTS.md e criando PR](#aula-6-revisando-agentsmd-e-criando-pr)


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

## Aula 2: Realizando ciclo completo de implementação

Esta aula mostra a skill **Implement and evaluate** levando uma feature do contrato até um estado verificável, com **implementador**, **evaluator** e **fixrunner** em papéis separados. O ciclo é sustentado por mecanismos de controle: **lock**, **journal**, **subagentes** com contexto isolado e arquivos de estado. A aula também trata dos limites do processo, como o **soft fail** causado por ambiente e o **trade-off** entre autonomia e intervenção manual.

---

### 1. Orquestração end-to-end da feature
* **Implement and evaluate:** Skill que encadeia implementação e avaliação em um único ciclo.
* **Insumos:** Parte dos artefatos já definidos (contract, plan e spec) para levar a feature até um estado verificável.
* **Valor da abordagem:** Transforma execução isolada em fluxo controlado, com entrada, saída e critérios de parada.
* **Retries:** Fazem parte do desenho para evitar iteração infinita quando o problema não é corrigível ou está na própria especificação.

### 2. Separação entre implementador, avaliador e fixer
* **Implementador:** Constrói a feature.
* **Evaluator:** Valida o resultado.
* **Fixrunner:** Atua apenas quando a validação falha; recebe o report e trabalha orientado ao problema detectado, sem que o implementador precise voltar ao contexto completo.
* **Por que separar:** Corrigir falhas exige foco diferente de construir a solução inicial, e a separação evita sobrecarregar um único prompt com objetivos conflitantes.

### 3. Fluxo de correção orientado por relatório
* **Sem reimplementar tudo:** Quando o evaluator reprova a feature, o próximo passo é corrigir com base no report.
* **Como o fixrunner atua:** Lê o contrato, interpreta a falha apontada e altera apenas o necessário para satisfazer os critérios de aceitação.
* **Ganho:** Reduz retrabalho e torna o ciclo mais objetivo, especialmente em falhas localizadas, como logout ou sign out quebrado em teste E2E.
* **Nova avaliação:** O evaluator roda novamente para confirmar se a correção resolveu o problema sem introduzir regressões.

### 4. Lock de orquestração
* **Função:** Um arquivo como `orchestrate.lock` impede que outra execução pegue a mesma tarefa enquanto ela está em andamento.
* **Quando é essencial:** Quando várias features podem ser iniciadas em paralelo, porque evita colisão de trabalho sobre o mesmo item.
* **Exclusão mútua:** Com múltiplos agentes ou múltiplas worktrees, funciona como exclusão mútua no nível da tarefa.
* **Sem o lock:** Duas execuções poderiam implementar ou corrigir a mesma feature ao mesmo tempo.

### 5. Journal como memória operacional
* **O que o `journal` registra:** Branch, horário de início, overrides, implementação concluída, falhas do evaluator, correções aplicadas e novos testes.
* **Para que serve:** Permite retomar o processo sem perder contexto e dá rastreabilidade ao que cada agente fez.
* **Na feature 02:** Mostra que a implementação foi concluída, a avaliação falhou, o fixrunner alterou `page.tsx` e o evaluator foi executado novamente.
* **Resultado:** A orquestração vira um processo auditável, não uma sequência opaca de chamadas.

### 6. Subagentes e isolamento de contexto
* **Despacho separado:** O orquestrador não executa tudo na mesma janela de contexto; ele despacha subagentes para implementação, avaliação e correção, cada um com contexto próprio.
* **Efeito do isolamento:** Evita saturar a janela principal com histórico excessivo e preserva o foco por tarefa.
* **Decisão estrutural:** Em ciclos longos, sem subagentes, o contexto acumulado degrada a qualidade da execução.

### 7. Acompanhamento de progresso e estado
* **Sinalização de estado:** Arquivos como `prdprogress.json` e o status `done` indicam ao fluxo em que ponto a tarefa está.
* **Implementado não é o fim:** O implementador pode marcar a tarefa como implementada, mas a confirmação real depende da fase de avaliação.
* **"Implementado" × "validado":** A distinção evita confundir entrega parcial com conclusão confiável.
* **Uso pelo orquestrador:** Ele usa esses estados para decidir qual agente despachar em seguida.

### 8. Soft fail e problemas de ambiente
* **Nem toda falha é da feature:** Uma falha detectada pelo evaluator pode vir de fora do código implementado.
* **Drift de ambiente:** Caso típico é a alternância entre um Postgres local e outro em Docker, com endpoints diferentes como `127.0.0.1` e `localhost`.
* **Registro no report:** O report precisa indicar que houve interferência externa, porque a falha pode estar na infraestrutura de execução.
* **Por que classificar como soft fail:** Evita conclusões erradas sobre a qualidade da feature.

### 9. Trade-off entre autonomia e intervenção manual
* **Ganho:** Rodar implementador, evaluator e fixer em cadeia permite executar muitas sessões simultaneamente, com revisão automática embutida.
* **Custo:** Erros triviais podem consumir mais tempo e tokens do que uma intervenção manual rápida, como ajustar um detalhe e seguir adiante.
* **Do que depende:** Do volume de features paralelas e do quanto se quer privilegiar autonomia operacional.
* **Alta simultaneidade:** Nesses cenários, o ganho de escala costuma compensar a sobrecarga pontual.

### 10. Paralelismo com worktrees
* **Isolamento de estado:** Com várias features ao mesmo tempo, worktrees isolam branches e execuções sem misturar estados locais.
* **Duas proteções:** O lock protege a tarefa; a worktree protege o espaço de trabalho.
* **Ciclos autônomos em paralelo:** Fica mais fácil operar vários ciclos, inclusive com ferramentas de multiplexação como Tmux.
* **Resultado:** Um pipeline em que cada feature evolui com isolamento, rastreabilidade e validação contínua.

## Aula 3: Entendendo Workflow

Esta aula detalha o **workflow com orquestrador** que planeja, delega para subagentes, consolida resultados e decide o próximo passo. Apresenta os **status do evaluator** (`ok`, `fail`, `pending` e `aborted`), o loop de correção com o `fixrunner` e os artefatos que tornam a execução **auditável**. A ideia central é que o `contract.md` dá **referência objetiva** à avaliação, e que o **harness** precisa ser adaptado a cada projeto.

---

### 1. Orquestração do ciclo de implementação e avaliação
* **Papel do orquestrador:** Centraliza o ciclo inteiro de mudança: planeja a execução, delega para subagentes, consolida resultados e decide o próximo passo.
* **Base da execução:** `spec.md`, `plan.md` e `contract.md` continuam sendo a base, mas passam a operar dentro de um fluxo iterativo controlado.
* **Diferencial:** Não é apenas "implementar e testar", e sim fazer isso com estados explícitos, rastreabilidade e critérios de avaliação ancorados em contrato.

### 2. Skill `Implement Evaluate`
* **O que faz:** Executa a feature, atualiza os testes, respeita o `contract.md` e produz os artefatos necessários para a próxima etapa.
* **Encaminhamento:** O orquestrador recebe essa saída e a envia ao evaluator, em vez de tratar implementação e validação como ações isoladas.
* **Repetição controlada:** O ciclo pode se repetir quantas vezes forem necessárias, com retries configuráveis, até aprovação ou encerramento do processo.

### 3. Papel do `prdprogress.json`
* **Rastreador de progresso:** Registra em que etapa a feature está.
* **Status e transições:** Organiza o acompanhamento do ciclo por esses dois elementos.
* **Por que importa:** O agente precisa manter contexto operacional do que já aconteceu, do que mudou e do que ainda precisa ser feito.

### 4. Loop entre evaluator e `fixrunner`
* **Correção especializada:** Quando a avaliação encontra problemas, o fluxo não volta genericamente para "implementar de novo"; ele aciona o subagente `fixrunner`.
* **Como atua:** Tem foco maior em bugs e ajustes, prepara uma nova versão e a devolve ao orquestrador para nova avaliação.
* **Resultado:** Um loop explícito de correção e revalidação, em vez de uma sequência opaca de tentativas.

### 5. Status do evaluator
* **`ok`:** Indica aprovação.
* **`fail`:** Encerra a execução por não conformidade.
* **`pending`:** Sinaliza necessidade de reavaliação, muitas vezes por depender de validação manual.
* **`aborted`:** Interrompe o processo quando não há condições de continuar, como ambiente indisponível para teste.
* **Por que distinguir:** Nem toda não aprovação significa a mesma coisa; a taxonomia melhora a decisão do orquestrador e evita tratar bloqueio operacional como simples erro funcional.

### 6. `aborted` versus `fail`
* **`fail`:** A feature foi testada e não atendeu ao que estava especificado.
* **`aborted`:** A avaliação nem conseguiu prosseguir de forma válida, por exemplo porque faltou subir o ambiente ou ocorreu um hard fail.
* **Relevância operacional:** Separar os casos preserva a qualidade do diagnóstico e impede correções equivocadas.

### 7. Artefatos de execução e controle de concorrência
* **O que é persistido:** Um arquivo de orquestração com `run ID`, relatórios de avaliação e um `orchestrate.lock`.
* **`run ID`:** Distingue múltiplas execuções da mesma feature.
* **Arquivo `.lock`:** Reduz problemas de concorrência ao impedir execuções simultâneas conflitantes.
* **Efeito do conjunto:** A execução se torna um processo auditável e reproduzível.

### 8. Journal, `eval report` e evidências
* **Journal:** Registra, de forma persistida, tudo o que o orquestrador fez durante o ciclo.
* **`eval report`:** Documenta como a avaliação ocorreu, quais testes foram executados e por que determinado resultado foi emitido.
* **Evidências visuais:** Integrado a ferramentas como Playwright, o fluxo ainda pode anexar screenshots, fortalecendo a sustentação do relatório.

### 9. `contract.md` como critério de avaliação
* **O que muda a qualidade do workflow:** Ferramentas prontas podem implementar e até testar, mas sem contrato explícito a avaliação perde referência objetiva.
* **O que fica obscuro sem ele:** Com base em quais requisitos, critérios de aceitação e condições de execução a decisão foi tomada.
* **Ganho:** O `contract.md` reduz essa ambiguidade e torna a validação defensável.

### 10. Harness e adaptação por projeto
* **Encontro com a realidade:** Harness continua sendo o ponto em que o processo encontra a realidade do projeto.
* **Sem comando universal:** Cada sistema pode exigir formas diferentes de preparar ambiente, dados de entrada, assets estáticos e condições de teste.
* **Ajuste contínuo:** Workflows multiagente ajudam, mas ainda exigem ajuste do processo e revisão entre features.
* **Expectativa realista:** Não se deve esperar automação perfeita em one shot.

## Aula 4: Avaliando aspectos importantes pós-implementação

Concluir uma feature não encerra o trabalho: é preciso verificar se o **ambiente**, os **scripts** e o **fluxo de desenvolvimento** continuam funcionando quando tudo é derrubado e subido do zero. A aula identifica o **cadastro manual** como gargalo para testar áreas autenticadas e propõe uma **seed idempotente** de usuário administrativo. Essa seed é organizada em `scripts/seed`, registrada no `package.json` e integrada opcionalmente ao `init.sh`.

---

### 1. Validação pós-implementação além da interface
* **Feature concluída não encerra o trabalho:** É preciso validar se ambiente, scripts e fluxo de desenvolvimento continuam operando corretamente.
* **Importância em Harness Engineering:** A automação só é confiável quando o ciclo completo pode ser reproduzido sem intervenção improvisada.
* **Limite de testar só a interface:** Confirma o comportamento visível, mas não revela falhas em migrações, inicialização de serviços ou dependências do ambiente.
* **Por onde começar:** Pela capacidade de derrubar e subir o sistema do zero.

### 2. Reinicialização do ambiente como teste real
* **Teste de integridade operacional:** É esse o papel da reinicialização completa dentro do ciclo implementa-avalia-corrige.
* **O que valida:** Executar o script de inicialização após limpar o ambiente mostra se backend, frontend, banco de dados e logs são provisionados de forma consistente.
* **O que expõe:** Problemas que não aparecem quando o sistema já estava parcialmente configurado.
* **Quando corrigir:** Se houver falha em migrações ou dependências, o melhor momento é imediatamente após a entrega da feature.

### 3. Fluxo manual de autenticação como gargalo
* **A feature funciona:** Criar conta, fazer logout e entrar novamente confirma o fluxo básico esperado.
* **O problema novo:** Não está na regra de negócio, mas no custo de repetir esse processo sempre que alguém, humano ou agente, precisar acessar a área administrativa.
* **Efeito do cadastro manual:** O teste fica mais lento, menos determinístico e mais sujeito a variações de estado.
* **Acúmulo:** Em ciclos iterativos, esse atrito se soma e reduz a eficiência da automação.

### 4. Seed de usuário padrão para acelerar testes
* **Solução:** Uma seed administrativa pré-carrega um usuário conhecido, como `admin@admin.com`, com credenciais previsíveis.
* **Mais que conveniência pessoal:** Também reduz o esforço da IA para validar fluxos que exigem autenticação.
* **Ponto de entrada estável:** O sistema deixa de exigir a criação de conta a cada execução de testes e inspeções.
* **Resultado:** O ambiente fica mais reproduzível e o caminho entre subir o projeto e verificar comportamento encurta.

### 5. Execução de migrações e detecção de falhas no processo
* **Passo necessário:** Ao criar a seed, o fluxo precisa rodar migrações e validar se a mudança realmente se integra ao projeto.
* **Detecção cedo:** Revela incompatibilidades estruturais antes que se escondam atrás de um ambiente já preparado manualmente.
* **Falha em `run migrations`:** Mostra por que scripts auxiliares devem ser exercitados de verdade, e não apenas assumidos como corretos.
* **Regra:** Em pós-implementação, cada automação nova precisa ser tratada como código de produção do processo de desenvolvimento.

### 6. Organização da seed em `scripts/seed`
* **Mudança de lugar:** Mover a geração da seed de `prisma/seed` para `scripts/seed` é uma decisão de organização do fluxo, não apenas de diretório.
* **Script operacional:** A seed fica alinhada com outras rotinas de suporte, como carga de dados e preparação do ambiente.
* **Menos acoplamento:** A escolha pode evitar acoplamento excessivo com a estrutura interna do ORM e concentra as automações executáveis em um lugar mais coerente para manutenção.
* **Critério principal:** Facilitar o entendimento e o uso recorrente do processo.

### 7. Seeds idempotentes e repetibilidade
* **Definição:** Uma seed idempotente pode ser executada várias vezes sem criar estados inválidos ou duplicações indevidas.
* **No usuário administrativo:** Garante que `admin@admin.com` exista com os atributos esperados, como `isAdmin = true`, independentemente de quantas vezes o comando rode.
* **Por que é essencial:** Em ambientes reinicializados com frequência, elimina a limpeza manual antes de cada teste.
* **Sem idempotência:** A automação degrada o ambiente em vez de estabilizá-lo.

### 8. Integração com `package.json` e comandos operacionais
* **Operação padronizada:** Registrar a seed no `package.json` transforma uma rotina implícita em um comando, como `npm run seed`.
* **Ganhos:** Reduz ambiguidade, melhora a descoberta do comando e facilita a invocação por pessoas, agentes e pipelines.
* **Sem depender de memória:** O uso correto deixa de exigir lembrança ou documentação externa.
* **Peso da padronização:** Em times e fluxos automatizados, vale tanto quanto a implementação da própria feature.

### 9. Extensão do `init.sh` com opção `--seed`
* **Integração opcional:** Acoplar a criação do usuário padrão ao `init.sh` melhora a ergonomia sem obrigar todos os cenários a popular dados.
* **Dois modos de uso:** O parâmetro `--seed` preserva a inicialização mínima e a inicialização com dados administrativos prontos para teste.
* **Por que separar:** Nem toda execução precisa de dados semeados, mas, quando precisa, o caminho deve ser curto e previsível.
* **Papel do bootstrap:** O script passa a encapsular a subida do sistema e também a preparação prática para validação rápida.

## Aula 5: Seeds e atualizando init.sh

Aula prática em que a **seed** é integrada ao `init.sh` e passa a rodar **por padrão**, com a flag `--ignore-seed` para desativá-la. O trabalho é feito em **branch própria**, com **planejamento leve** no lugar de uma spec completa, e validado por **cenários opostos**. Ao final, o código passa por `/simplify` e a **documentação do agente** é atualizada para refletir a nova interface.

---

### 1. Branch e commits pequenos para ajustes de ambiente
* **Branch própria:** Ajustes em scripts de infraestrutura local merecem isolamento, mesmo quando são pequenos.
* **Exemplo:** Uma branch como `seed` evita misturar mudanças operacionais com a linha principal e facilita revisar, testar e reverter.
* **Commits pequenos:** Feitos no meio da interação, preservam pontos de restauração, especialmente quando a implementação passa por várias iterações com IA.

### 2. Quando usar planejamento leve em vez de spec completa
* **Nem tudo exige o fluxo completo:** Algumas mudanças não precisam de `spec`, `plan` e execução longa do agente.
* **Ajustes de ambiente:** Alterar `init.sh`, por exemplo, costuma funcionar melhor com um planejamento curto, desde que o escopo seja claro e o risco, baixo.
* **Critério:** É o tamanho da mudança; quanto mais central e sensível for o script, mais vale explicitar intenção, flags e comportamento esperado antes de implementar.

### 3. Executar seed no init por padrão
* **Fluxo mais previsível:** Integrar `scripts/seed` ao `init.sh` melhora a preparação do ambiente de desenvolvimento.
* **Projeto pronto ao subir:** Os dados necessários para uso e teste já estão presentes, o que reduz passos manuais e inconsistências entre máquinas.
* **Quando é útil:** Quando o cenário comum de desenvolvimento depende de dados iniciais quase sempre presentes.

### 4. Flag `--ignore-seed` para inverter o comportamento opcional
* **A escolha:** Em vez de exigir `--seed` para ativar, a seed virou padrão e `--ignore-seed` serve para desativá-la.
* **Favorece o caso mais frequente:** Subir o ambiente pronto para uso sem lembrar de parâmetros extras.
* **Flexibilidade preservada:** A flag negativa atende cenários em que se deseja iniciar o ambiente limpo ou evitar reexecução da seed.

### 5. Estrutura de implementação no script
* **Duas responsabilidades:** A mudança no `init.sh` gira em torno de interpretar argumentos e decidir se a rotina `runSeed` será chamada.
* **Fluxo explícito:** Um `if` controlado por flag reduz a ambiguidade sobre quando a seed roda.
* **Espelhar o padrão existente:** Seguir helpers e organização de argumentos de scripts relacionados evita soluções isoladas e melhora a consistência operacional do projeto.

### 6. Validação por cenários opostos
* **Editar sem erro não basta:** Um script de ambiente não deve ser considerado correto só por isso.
* **Teste mínimo:** Subir com seed e subir sem seed, com parada e limpeza do ambiente entre as execuções.
* **O que confirma:** Tanto o caminho padrão quanto o caminho alternativo da flag, que é exatamente onde regressões costumam aparecer.

### 7. Uso de `/simplify` para reduzir AI slop
* **Depois da implementação:** Vale rodar uma etapa de simplificação sobre o diff para remover redundâncias e alinhar o script com padrões já existentes.
* **Objetivo:** Não é mudar comportamento, mas reduzir duplicação, flags mal conectadas e trechos copiados manualmente quando já existe helper reutilizável.
* **Repetir os testes:** A limpeza também pode introduzir regressões, então os testes precisam rodar de novo após o `/simplify`.

### 8. Atualização de `CLAUDE.md` ou `AGENTS.md`
* **Quando atualizar:** Sempre que o contrato operacional do projeto muda, a documentação do agente precisa refletir a nova interface.
* **Onde registrar:** O parâmetro relacionado à seed entra em `CLAUDE.md` ou no arquivo real apontado por link simbólico, como `AGENTS.md`.
* **Ganho:** Futuras execuções automatizadas conhecem o comportamento correto do `init.sh`.
* **Risco de desatualizar:** Em fluxo agentic isso não é detalhe, porque altera a forma como o agente opera o ambiente.

### 9. Interação assistida versus autonomia prolongada
* **Dois usos diferentes:** Usar IA como parceira em ajustes curtos não é o mesmo que deixá-la operar de forma autônoma em tarefas longas.
* **Mudanças pequenas:** Interação direta, confirmação de plano e pedidos pontuais de teste costumam ser suficientes e eficientes.
* **Implementações maiores:** Depender de supervisão constante indica que o processo, o escopo ou o nível de especificação provavelmente não estão adequados.

## Aula 6: Revisando AGENTS.md e criando PR

Esta aula trata o `AGENTS.md` como documentação **operacional**, que deve crescer aos poucos, a partir de **gargalos observados** no uso real. Discute o **nível adequado de detalhe**, o registro da arquitetura e do monorepo como **pista de navegação** e a validação da instrução com o **ambiente reiniciado do zero**. Fecha com a entrega via **pull request** e a **limpeza de branches**.

---

### 1. Enriquecimento incremental do `AGENTS.md`
* **Foco do arquivo:** Funciona melhor quando concentra instruções operacionais que reduzem atrito recorrente.
* **Exemplo:** Se validar uma feature exige autenticação, vale registrar usuário padrão, senha e URL de login, o que elimina trabalho repetitivo para agentes e desenvolvedores.
* **Objetivo:** Não é documentar tudo, mas antecipar informações já conhecidas que aceleram a execução.
* **Origem de cada ajuste:** Deve nascer de um gargalo observado no uso real do projeto.

### 2. Nível adequado de detalhe nas instruções
* **Excesso piora:** Instruções muito prescritivas podem piorar o arquivo em vez de melhorá-lo.
* **Quando detalhar:** Informações como "extraia a porta" ou descrições verbosas do fluxo de login só fazem sentido quando o agente falha de forma recorrente nesse ponto; antes disso, bastam `url`, credenciais e o caminho `/login`.
* **Porta fixa em worktrees:** Definir a porta 3000 como regra tende a induzir erro, porque múltiplos ambientes frequentemente usam portas diferentes.
* **Regra prática:** Documentar o mínimo que remove ambiguidade, sem engessar o processo.

### 3. Contexto arquitetural como pista de navegação
* **O que explicitar:** A organização arquitetural do projeto no `AGENTS.md`.
* **No backend:** `apps/backend` implementa uma `Clean Architecture API`, com `src` dividido em `config`, `domain`, `use case` e `infra`, e ponto de entrada em `src/main.ts`.
* **Ganho:** O agente localiza responsabilidades sem precisar inferir tudo por exploração.
* **Limite:** Não substitui uma documentação de arquitetura dedicada; o arquivo orienta onde procurar, sem reproduzir a árvore completa do repositório.

### 4. Clareza estrutural no monorepo
* **Diretório e papel:** Referenciar diretórios como `apps/web` e associá-los ao papel que exercem no monorepo melhora a legibilidade operacional.
* **Onde está o benefício:** Não em repetir que existe um `package.json` ou que o frontend usa Next.js, mas em tornar explícito onde cada parte relevante vive.
* **Efeito:** O ajuste é pequeno, porém reduz hesitação em tarefas automatizadas e revisões rápidas.
* **Múltiplos apps:** Nesses projetos, localização clara economiza mais tempo do que descrição extensa.

### 5. Validação por reinicialização completa do ambiente
* **Quando a mudança se prova útil:** Quando um novo ciclo começa do zero e o agente consegue operar com base no `AGENTS.md`.
* **Verificação correta:** Derrubar o ambiente, limpar o estado anterior e iniciar novamente em uma nova sessão.
* **Sinal de sucesso:** O sistema sobe e já informa porta, usuário, senha e tela de login sem intervenção adicional.
* **Complemento:** Essa validação se soma ao processo de reinicialização e seed já estabelecido.

### 6. Teste funcional da informação documentada
* **Documentar credenciais não basta:** É preciso confirmar que elas permitem completar o fluxo esperado.
* **Teste prático:** Usar o usuário padrão, como `admin@admin.com`, realizar login e verificar que o agente descobriu a porta correta sem depender de um valor fixo.
* **De descritiva a operacional:** É o que acontece com a documentação quando isso funciona após a limpeza completa do ambiente.
* **Critério:** Utilidade executável, não completude textual.

### 7. Fechamento da alteração com pull request
* **Fluxo correto:** Depois de validar, registrar a mudança em commit, publicar o branch e abrir uma pull request para merge em `main`.
* **Também para documentação:** O processo se aplica a ajustes de documentação operacional, não apenas a features de produto.
* **Ganhos:** Preserva rastreabilidade, mantém revisão consistente e evita o hábito de empurrar alterações diretamente para o branch principal.
* **Sem CI/CD:** Mesmo sem pipeline, o PR continua sendo a unidade adequada de integração.

### 8. Limpeza de branches locais e remotos
* **Após o merge:** O branch remoto pode ser removido e o repositório local deve ser sincronizado com `main`.
* **Branches `gone`:** Ferramentas ou plugins que usam essa marcação ajudam a identificar referências remotas já excluídas e a apagar cópias locais obsoletas.
* **Ganho:** Evita acúmulo de branches mesclados, reduz confusão em worktrees e mantém o ambiente pronto para a próxima feature.
* **Parte do processo:** Higiene de repositório também faz parte do pós-implementação.
