# Módulo 5 - Princípios de Harness Engineering

## Sumário

- [Aula 1: Princípios e Ambiente](#aula-1-princípios-e-ambiente)

- [Aula 2: Orquestração de subagentes](#aula-2-orquestração-de-subagentes)

- [Aula 3: Artefatos e estado](#aula-3-artefatos-e-estado)

- [Aula 4: Unidades pequenas e verificáveis](#aula-4-unidades-pequenas-e-verificáveis)

- [Aula 5: Guardrails e enforcements mecânicos](#aula-5-guardrails-e-enforcements-mecânicos)

- [Aula 6: Evaluation](#aula-6-evaluation)

- [Aula 7: Critérios de qualidade e rubrics](#aula-7-critérios-de-qualidade-e-rubrics)

- [Aula 8: Verificação funcional](#aula-8-verificação-funcional)

- [Aula 9: Observabilidade](#aula-9-observabilidade)

- [Aula 10: Gestão de degradação](#aula-10-gestão-de-degradação)


## Aula 1: Princípios e Ambiente

Estabelece o primeiro princípio do módulo: o **ambiente de execução** influencia o resultado tanto quanto, e muitas vezes mais do que, o **modelo**. Modelos melhores reduzem a rigidez necessária, mas não eliminam a necessidade de estrutura, e pedir que o modelo **"tente melhor"** não corrige um ambiente mal especificado. O modelo fornece capacidade; o **harness** a converte em comportamento útil.

---

### 1. Ambiente antes do modelo
* **Peso do ambiente:** O ambiente de execução influencia o resultado tanto quanto, e muitas vezes mais do que, o modelo em si.
* **Modelo é necessário, mas não suficiente:** Sem capacidade ele não executa bem a tarefa, mas só isso não produz um sistema utilizável.
* **De onde vem o desempenho real:** De quão bem o contexto, as restrições e as condições de operação foram organizados.
* **Modelo forte, ambiente fraco:** Em sistemas agentes, essa combinação ainda produz resultados fracos.

### 2. Melhoria de modelo não elimina a necessidade de estrutura
* **Menos restrições explícitas:** Modelos melhores inferem mais contexto e lidam melhor com ambiguidades.
* **O ambiente continua importante:** A evolução apenas reduz parte da rigidez necessária para orientar a execução.
* **Complementares:** Capacidade do modelo e qualidade do ambiente não competem entre si.
* **Ganho desperdiçado:** Com o ambiente mal especificado, o avanço do modelo não se converte integralmente em resultado.

### 3. Custo, tempo e qualidade de entrega
* **Parece pronto, mas pode não funcionar:** Entregas rápidas e baratas podem gerar algo que parece uma feature pronta, sem garantia de funcionamento real.
* **Contraste citado:** Uma execução de 20 minutos, com custo de 9 dólares, diante de outra com mais tempo e mais gasto, mostra que velocidade isolada pode produzir um sistema inferior ou até quebrado.
* **Mais investimento na condução:** O resultado tende a incluir funcionamento correto e melhor UX.
* **Falsa eficiência:** É o que costuma resultar de otimizar apenas custo e latência sem controlar a qualidade do ambiente.

### 4. UX como critério avaliável
* **Mais que aparência:** UX envolve um sistema funcional, utilizável e alinhado a critérios de qualidade perceptível.
* **Critérios explícitos:** Podem ser usados até para pedir que uma IA avalie o que está "bonito" ou "feio" segundo parâmetros definidos.
* **Subjetivo operacionalizável:** Uma noção subjetiva se torna parcialmente operacionalizável dentro do processo.
* **Consequência:** O ambiente também inclui a forma como a qualidade é medida.

### 5. Ambiente subespecificado limita o agente
* **Causa do progresso lento:** Pode não ser incapacidade do modelo, mas falta de especificação do ambiente.
* **Caso do Codex:** O problema não era simplesmente competência insuficiente da ferramenta, e sim ausência de definição adequada das condições de trabalho.
* **O que o agente precisa:** Fronteiras, contexto e critérios claros para operar com consistência.
* **Sem isso:** As falhas se repetem, porque o sistema não sabe exatamente o que caracteriza sucesso.

### 6. "Try harder" não corrige falhas estruturais
* **Esforço × estrutura:** Mandar o modelo "tentar melhor" atua no esforço, mas não na estrutura que orienta a execução.
* **Erro repetido com mais custo:** É o efeito de insistir no mesmo processo quando a falha vem de contexto incompleto, critérios vagos ou organização ruim do harness.
* **Correção efetiva:** Domar o ambiente, ou seja, especificar melhor, organizar melhor e reduzir ambiguidades.

### 7. Harness como principal determinante do resultado
* **Dependência do harness:** O resultado final de um sistema agente depende fortemente do harness usado para enquadrar a execução.
* **O que isso inclui:** Como o ambiente foi organizado, quais critérios foram definidos e como o trabalho foi conduzido até a entrega.
* **Mesmo modelo, resultados diferentes:** Grandes diferenças de qualidade entre execuções podem surgir sem trocar de modelo.
* **Síntese:** O modelo fornece capacidade; o harness converte essa capacidade em comportamento útil.

## Aula 2: Orquestração de subagentes

Defende começar pelo **harness padrão**, que já coordena subagentes, em vez de montar workflows complexos antes da hora, o que seria **otimização prematura**. O **paralelismo** só compensa com tarefas bem especificadas e delimitadas, apoiado em recursos como **fork de contexto**, **sessões separadas com arquivos** e **WorkTrees**. A decisão de orquestrar mais deve partir da **dor real do processo**.

---

### 1. Harness como orquestrador padrão
* **Por onde não começar:** Pela construção de workflows complexos, troca constante de modelos ou encadeamentos artificiais entre agentes.
* **Coordenação já existente:** Ferramentas de harness como Claude Code e Codex já executam boa parte dela automaticamente, inclusive decidindo quando lançar subagentes.
* **Custo de forçar o paralelismo:** Costuma aumentar tempo, custo e complexidade sem ganho proporcional.
* **Ponto de partida:** Assumir que o harness padrão já resolve uma grande parte do problema.

### 2. Otimização prematura em sistemas com agentes
* **O que é:** Criar uma engenharia sofisticada de subagentes antes de validar a entrega do software.
* **Alternativa mais simples:** Em muitos casos, um modelo mais capaz resolveria o problema com menos esforço do que um arranjo elaborado de agentes especializados.
* **Overhead de contexto:** Um agente precisa repassar informações para outro, que por sua vez depende de mais transferência e coordenação.
* **Duplicação:** Se o harness já faz isso internamente, reimplementar o mecanismo só piora o processo.

### 3. Paralelismo exige especificação clara
* **Condição:** Executar agentes em paralelo só faz sentido quando as tarefas têm fronteiras, critérios e objetivos claros.
* **Sem especificação:** O paralelismo vira desorganização, porque os agentes não sabem exatamente o que produzir nem como suas saídas se relacionam.
* **O que é orquestrar:** Distribuir responsabilidades específicas, não disparar vários agentes em uma única sessão esperando que o sistema se organize sozinho.
* **Previsibilidade:** Depende mais da qualidade da decomposição do trabalho do que da quantidade de agentes em execução.

### 4. Desenvolvimento de software é verificável por etapas
* **Não é um comando único:** O trabalho não acontece de uma vez, com o sistema pronto no final.
* **Quem verifica as etapas:** Avaliações automatizadas, os próprios agentes e também o usuário final.
* **Limite das cadeias enormes:** Essa natureza reduz o valor de estratégias que tentam "atualizar o mundo" de uma vez só com muitos subagentes.
* **Orquestração útil:** É a que acompanha a natureza **incremental e verificável** do desenvolvimento.

### 5. Fork de contexto em subagentes
* **Como funciona:** Um subagente pode operar a partir de um fork do contexto pai, em vez de começar do zero.
* **Herança:** Recebe dados já presentes na sessão anterior e continua o trabalho a partir desse estado inicial.
* **Ganho:** Reduz a necessidade de reconstruir contexto manualmente a cada delegação.
* **Reforço do princípio:** A ferramenta já oferece estruturas internas de coordenação que não precisam ser reimplementadas externamente.

### 6. Sessões separadas com persistência por arquivos
* **Recurso teammate do Claude:** Agentes podem trabalhar em sessões separadas e se comunicar por meio de arquivos gerados entre eles.
* **Persistência de estado:** Não depende de uma conversa contínua entre agentes, mas de artefatos compartilhados que carregam a informação necessária.
* **Vantagem:** A comunicação fica mais controlável e explícita, especialmente quando o processo precisa ser auditável ou retomado depois.
* **Condição:** Só funciona bem quando o fluxo de troca de arquivos está alinhado com responsabilidades bem definidas.

### 7. Isolamento com WorkTrees
* **O que permitem:** Executar subagentes em ambientes isolados, cada um com seu próprio espaço de trabalho.
* **Quando ajudam:** Quando múltiplas frentes precisam evoluir sem interferência direta entre si.
* **O que não resolvem:** A necessidade de coordenação conceitual; com tarefas ambíguas ou muito interdependentes, o isolamento apenas desloca a complexidade para a integração posterior.
* **Onde está o benefício:** Quando cada subagente atua sobre uma parte claramente delimitada do trabalho.

### 8. Quando vale usar muitos subagentes
* **Bom caso:** Tarefas extremamente repetitivas, como refatorar trechos equivalentes de um codebase.
* **Por que compensa:** A divisão do trabalho é clara, o risco de conflito é menor e o ganho de throughput tende a compensar a coordenação adicional.
* **Caso arriscado:** Tarefas muito diferentes no mesmo contexto, como usar um modelo para planejar e outro para executar em uma cadeia complexa, aumentam bastante a chance de confusão operacional.
* **Regra:** Quanto mais heterogênea a tarefa, maior deve ser o cuidado com a orquestração.

### 9. Critério prático de decisão
* **Ponto real de dor:** A decisão depende de latência, custo, repetição, capacidade do modelo ou forma de cobrança.
* **Regime de cobrança:** Se o ambiente cobra por tokens, assinatura ou outro regime operacional, o desenho da execução precisa considerar esse custo.
* **Escolha madura:** Não reinventar a roda, mas identificar onde o processo falha e aplicar coordenação adicional apenas onde ela produz ganho concreto.
* **O que define o resultado:** O tipo de trabalho delegado aos subagentes determina se haverá aceleração ou apenas complexidade extra.

## Aula 3: Artefatos e estado

Trata os **artefatos** como a **memória operacional** do projeto: preservam decisões e progresso fora da sessão do agente. Além de documentos de contexto, o projeto precisa de um **artefato central de estado** que mostre o que foi feito, o que funciona e o que falta, servindo de **ponto de retomada** e de **contrato para avaliação**. Esse estado deve ficar **no repositório**, e o formato importa menos do que a clareza.

---

### 1. Artefatos como memória operacional do projeto
* **Definição:** Documentos, arquivos e estruturas de dados que preservam decisões e progresso fora da sessão do agente.
* **Função:** Manter o estado do projeto acessível, legível e reutilizável entre execuções.
* **Sem artefatos:** Cada nova sessão precisa reconstruir contexto, o que aumenta custo, tempo e risco de erro.
* **Valor:** Não está só em documentar, mas em permitir **continuidade confiável** do trabalho.

### 2. Contexto além de padrões genéricos
* **O que registra o contexto:** Design docs, especificações, planos de execução e ADRs fornecem o que o agente não consegue inferir apenas por reconhecimento de padrões.
* **De onde vêm as decisões:** Muitas não vêm da "melhor prática" abstrata, mas de restrições de negócio, histórico de migração e dependências legadas.
* **Efeito do registro:** O agente deixa de decidir como se todo problema fosse genérico.
* **O que se evita:** Respostas tecnicamente plausíveis, mas incompatíveis com a realidade do sistema.

### 3. CLAUDE.md e AGENTS.md como índice, não como enciclopédia
* **Pontos de entrada:** À medida que o projeto evolui de Greenfield para Brownfield, `CLAUDE.md` e `AGENTS.md` funcionam melhor assim do que como depósitos completos de regras.
* **Uso ideal:** Apontar para pastas, arquivos e recursos especializados que o agente consulta sob demanda.
* **Progressive disclosure:** Evita sobrecarga de contexto e melhora a navegação em projetos grandes.
* **Complemento:** Quando necessário, uma skill pode complementar esse acesso estruturado.

### 4. Artefato central de estado
* **O que marca:** O que já foi feito, o que está funcionando e o que ainda não está funcionando.
* **Ponto de retomada:** O agente precisa saber de onde continuar sem depender da memória da sessão anterior.
* **Função invariável:** O formato pode variar, mas o artefato sempre representa o estado atual de forma objetiva.
* **Sem essa referência:** A continuidade vira inferência.

### 5. Granularidade orientada pelo Harness
* **Utilidade do arquivo de tarefas:** Não depende de listar tudo no menor nível possível, mas de tornar visível o que foi concluído e o que está pendente.
* **O que define a granularidade:** O harness e o modelo utilizados, porque fluxos diferentes exigem níveis diferentes de detalhamento para coordenação e avaliação.
* **Fino demais × amplo demais:** O primeiro pode gerar custo operacional desnecessário; o segundo pode impedir uma retomada precisa.
* **Critério correto:** Capacidade de continuidade e verificação, não preferência estética.

### 6. Estado como contrato para avaliação
* **Contrato:** O artefato central de estado funciona como acordo entre quem executa e quem verifica.
* **Unidades verificáveis na prática:** É nesse ponto que a necessidade delas se concretiza.
* **Como é usado:** Outro agente, ou outra fase do processo, usa o estado para validar se algo passou, falhou ou ainda não foi concluído.
* **Mudança de papel:** O registro deixa de ser apenas organizacional e passa a sustentar avaliação objetiva.

### 7. Estado persistente no repositório
* **Onde fica:** No repositório, não preso à sessão do agente.
* **Por quê:** Sessões terminam, janelas de contexto são limitadas e novas execuções podem começar a qualquer momento, então a persistência precisa ser externa e compartilhável.
* **Acesso:** Qualquer sistema ou agente que entre no fluxo deve localizar o estado sem depender de memória implícita.
* **Resultado:** A continuidade se torna propriedade do processo, não da conversa.

### 8. Formato do mecanismo de estado
* **Opções:** Markdown, SQLite ou outra estrutura simples.
* **Duas funções obrigatórias:** Indicar onde o processo parou e registrar critérios de passagem ou falha.
* **Clareza acima do formato:** O formato é secundário diante da clareza operacional que oferece.
* **Onboarding rápido:** Acontece quando o agente consegue ler a documentação, identificar o próximo passo e entender o status atual; em ambientes com contexto limitado, essa rapidez é parte do próprio design do harness.

## Aula 4: Unidades pequenas e verificáveis

Define a **unidade pequena e verificável** como um pedaço de trabalho delimitado o bastante para se decidir, **sem ambiguidade**, se foi concluído. "Pequeno" é **relativo** ao projeto, à especificação e ao modelo; o critério real é permitir **validação objetiva**. A partir daí, a aula conecta a decomposição em **blocos que desbloqueiam outros**, a **expansão de prompts curtos** em especificações e os **commits** como evidência de progresso.

---

### 1. Unidade pequena e verificável
* **Definição:** Pedaço de trabalho delimitado o suficiente para que o agente e o sistema decidam, sem ambiguidade, se ele foi concluído ou não.
* **Sem tamanho fixo:** Depende do projeto, da qualidade da especificação e da capacidade do modelo.
* **Exemplos:** Em alguns contextos, pode ser criar uma tabela no banco; em outros, implementar uma feature de login inteira.
* **Critério real:** Não é "ser minúscula", mas permitir **validação objetiva**.

### 2. Verificabilidade e atomicidade
* **Verificável:** Deve existir um critério claro para afirmar que a unidade está pronta e funcionando, sem julgamento subjetivo.
* **Atômica:** Ou está feita, ou não está.
* **Efeito do caráter binário:** Permite ao agente avançar com segurança e ao harness avaliar o progresso de forma confiável.

### 3. Tamanho relativo ao contexto
* **"Pequeno" é relativo:** Depende do domínio e do nível de detalhamento disponível.
* **Unidades maiores:** Podem continuar tratáveis e verificáveis à medida que o modelo melhora e a especificação fica mais precisa.
* **O que importa:** Cada pedaço de trabalho deve produzir um estado observável e validável.
* **Exemplo do login:** A mesma feature pode ser uma unidade adequada ou uma decomposição ruim, dependendo da complexidade do sistema.

### 4. Decomposição em blocos que desbloqueiam outros
* **Do goal aos blocos:** O projeto começa com um goal maior e é quebrado em blocos menores cuja conclusão libera trabalho subsequente.
* **Relação com as waves do SDD:** Cada bloco concluído reduz incerteza e abre espaço para os próximos passos com menos dependências pendentes.
* **Progresso mensurável:** Vira uma sequência de desbloqueios, em vez de um esforço monolítico difícil de medir.
* **Ganho para o harness:** Melhora coordenação, avaliação e previsibilidade.

### 5. Expansão de especificação a partir de prompts curtos
* **Ponto de partida:** Um prompt curto serve, desde que seja expandido para uma especificação detalhada antes da execução.
* **Expansão progressiva:** Com o uso de skill e spec-driven development, deixa explícito o que o agente precisa construir e reduz a margem para interpretação errada.
* **Especificação madura:** Cada feature pode ser implementada como uma unidade verificável.
* **Resultado:** Clareza de instrução e capacidade de validação crescem juntas.

### 6. Implementação incremental com commits
* **Artefatos observáveis:** Um agente gerador que implementa uma feature e registra commits ao longo do processo materializa as unidades pequenas.
* **Commit como evidência:** Cada um indica progresso dentro de um bloco delimitado, desde que o bloco tenha critério claro de conclusão.
* **Conexão:** Une decomposição, estado e persistência no repositório.
* **O que importa para o harness:** Que a execução deixe rastros verificáveis e compatíveis com a estrutura das tarefas.

## Aula 5: Guardrails e enforcements mecânicos

Mostra como passar da orientação para a **restrição mecânica**. **Guardrails e constraints** reforçam a arquitetura contra desvios graduais, e **linters customizados** transformam convenções em verificações executáveis. Quando a regra é **binária**, a validação **determinística** é mais barata, rápida e confiável do que pedir julgamento à IA, e deve rodar **automaticamente** no fluxo do agente.

---

### 1. Guardrails e constraints como reforço estrutural
* **Definição:** Mecanismos usados para reforçar como o sistema deve evoluir durante a execução de agentes.
* **Por que existem:** Mesmo com uma arquitetura bem definida, a geração contínua de código tende a introduzir desvios graduais de padrão, dependência e organização.
* **Complemento ao ambiente e aos artefatos:** Além de orientar o agente, restringem mecanicamente o espaço de erro.

### 2. Desvios arquiteturais que surgem durante o desenvolvimento
* **Regras implícitas:** Uma arquitetura em camadas embute regras de dependência.
* **Exemplo de constraint verificável:** A UI pode consumir um service, mas o service não pode depender da UI; essa direção de importação já pode ser verificada.
* **Outros casos:** Configurações acessíveis por várias camadas e types que não devem depender de nada.
* **Sem fiscalização:** A IA pode degradar a arquitetura aos poucos sem perceber.

### 3. Linters customizados como enforcement mecânico
* **O que são:** Programas que analisam o código gerado para detectar violações objetivas, como quebra de hierarquia entre camadas.
* **Convenção executável:** Em uma arquitetura com config, repositório, service, runtime e UI, o linter transforma as convenções em verificações executáveis.
* **Sem interpretação de intenção:** Ao encontrar uma violação, apenas sinaliza que a regra foi quebrada.

### 4. Validação determinística versus validação probabilística
* **Nem tudo precisa de modelo:** Algumas checagens podem ser feitas sem passar pela IA.
* **Regra binária:** Quando algo é permitido ou proibido, a validação determinística é mais barata, mais rápida e mais confiável do que o julgamento probabilístico.
* **Ganhos:** Reduz o consumo de tokens e aumenta a previsibilidade do harness, porque certas decisões deixam de depender da interpretação do modelo.

### 5. Execução automática no fluxo do agente
* **Acoplamento:** O enforcement mecânico produz resultado quando faz parte do fluxo de trabalho.
* **Quando rodar:** Antes de um commit, ao final de uma tarefa declarada como concluída ou em hooks que forcem a execução sempre que o agente tentar avançar.
* **Mudança de natureza:** A regra deixa de ser uma recomendação textual e passa a ser uma **condição operacional para continuar**.

### 6. Regras binárias de arquitetura
* **Boas candidatas à automação:** Restrições que não admitem ambiguidade.
* **Exemplos:** O controller não pode conter regra de negócio nem chamar o repositório diretamente.
* **Política verificável:** Essas regras podem ser expressas e verificadas por script.
* **Papel do guardrail:** Não "aconselha" o agente; impede ou denuncia uma violação concreta.

### 7. Guardrails além do prompt
* **Prompting não basta:** Continua útil, mas não deve ser o único mecanismo de controle.
* **Erro recorrente vira checagem:** Quando um erro da IA pode ser detectado por script, a melhor resposta costuma ser transformá-lo em verificação automática.
* **Ambiente bem especificado:** Quanto mais partes críticas forem protegidas por regras determinísticas, mais claro fica que o agente é guiado pelo ambiente, e não apenas por instruções textuais.

## Aula 6: Evaluation

Apresenta a **avaliação** como controle de qualidade obrigatório quando a geração de código cresce mais rápido do que a capacidade humana de revisar. Como agentes são **maus autoavaliadores**, quem gera deve ser separado de quem julga, com **LLM como juiz**, agentes revisando agentes e **humanos concentrados** nas decisões de maior impacto. O desenvolvedor passa a atuar como **arquiteto e operador do harness**.

---

### 1. Avaliação como mecanismo de controle de qualidade
* **Definição:** Processo que mede se a saída produzida por agentes realmente atende ao padrão esperado de qualidade.
* **Deixa de ser opcional:** A velocidade de geração de código cresce mais rápido do que a capacidade humana de revisar tudo manualmente.
* **Sem verificação explícita:** O sistema apenas produz mais artefatos, PRs e mudanças, sem garantia proporcional de correção.

### 2. Agentes não são bons autoavaliadores
* **Superestimação:** O agente tende a superestimar a qualidade do próprio trabalho, o que torna a autoavaliação fraca como critério principal de aceite.
* **Otimismo patológico:** Mesmo quando a entrega é ruim, o agente pode descrevê-la como correta ou até elogiá-la.
* **Exigência:** A avaliação confiável separa **quem gera** de **quem julga**.

### 3. O gargalo muda da implementação para a revisão
* **Novo problema central:** Com mais throughput de código, a dificuldade deixa de ser escrever software e passa a ser verificá-lo.
* **Migração de custo:** O custo operacional vai para revisão, testes e validação, porque poucas pessoas não conseguem inspecionar manualmente um grande volume de PRs com milhares de linhas.
* **Resultado:** Um pipeline em que a produção acelera, mas a confiança não acompanha no mesmo ritmo.

### 4. LLM como juiz e humano como instância de escalonamento
* **Camada automatizada:** O LLM como juiz adiciona uma verificação antes da intervenção humana.
* **Revisão humana continua:** Os humanos são deslocados para os casos em que o impacto é maior e o erro custa mais caro.
* **Função do avaliador automatizado:** Filtrar o volume trivial e deixar para pessoas as decisões que exigem julgamento arquitetural, de produto ou de risco.

### 5. Avaliação exige datasets e processos explícitos
* **Mais que aprovar PR:** Avaliar sistemas com IA não significa apenas ler código e aprovar.
* **O que manter:** Datasets, critérios, contratos de saída e rotinas de verificação que permitam comparar o resultado com expectativas observáveis.
* **Custo × repetibilidade:** O trabalho é custoso, mas sem ele a operação depende de impressões subjetivas e perde repetibilidade.

### 6. Agente revisando agente
* **Revisão mais confiável:** Um segundo agente, em outra sessão, avalia a saída do primeiro com base em critérios definidos.
* **Por que separar a sessão:** Reduz o risco de o mesmo contexto justificar os próprios erros e aumenta a independência do julgamento.
* **Ponto central:** Não é apenas usar dois agentes, mas garantir que o avaliador opere com um **contrato claro de verificação**.

### 7. Onde a revisão humana agrega mais valor
* **Mudanças de rumo:** Novas camadas, abstrações, fluxos, dependências, segurança, autenticação, permissões e decisões de produto.
* **A pergunta certa:** Não é só se o código funciona, mas se a direção escolhida é a correta.
* **O que tende à automação:** PRs simples, como mudanças triviais ou CRUDs sem peso arquitetural, migram para fluxos predominantemente automatizados.

### 8. O papel arquitetural do desenvolvedor
* **Arquiteto e operador do harness:** É como o desenvolvedor precisa atuar quanto mais a implementação é automatizada.
* **Competências centrais:** Julgar qualidade, definir fronteiras de revisão, explicitar decisões arquiteturais e organizar o processo de avaliação.
* **Vantagem competitiva:** Deixa de estar apenas em escrever código manualmente e passa a estar em estruturar um sistema no qual a IA produz rápido sem comprometer a confiabilidade.

## Aula 7: Critérios de qualidade e rubrics

Passar ou falhar cobre só a parte **determinística** da avaliação; algo que funciona ainda pode ser ruim em usabilidade, clareza visual ou manutenção. A **rubrica** resolve essa lacuna ao tornar explícitos os critérios de qualidade, permitindo que um agente avaliador atribua **nota**, aplique um **gate** e dê uma **justificativa** útil para a revisão. É o padrão **LLM as judge** aplicado ao julgamento qualitativo, inclusive de **código**.

---

### 1. Critérios de qualidade além do binário
* **Limite do passar ou falhar:** Resolve apenas a parte determinística da avaliação.
* **Correto, mas ruim:** Um resultado correto ainda pode falhar em qualidade percebida, usabilidade, clareza visual ou manutenção do código.
* **Quando aparece:** Quando o objetivo não é só "funcionar", mas produzir uma experiência melhor para o usuário ou um artefato técnico mais sustentável.
* **O que fazer:** Sair do zero ou um e incorporar **julgamento graduado**.

### 2. Rubricas como contrato de avaliação qualitativa
* **Definição:** Conjunto explícito de critérios que orienta um agente avaliador sobre o que conta como qualidade.
* **O que contém:** Regras claras, exemplos positivos e negativos e o padrão esperado, como "isto é bonito, isto é feio" ou "isto parece moderno, isto não", em vez de um pedido de opinião genérica.
* **Calibração:** Ajusta o julgamento do agente e transforma preferência implícita em instrução operacional.
* **Contrato:** Formaliza o que antes ficava subjetivo demais.

### 3. Pontuação em vez de aprovação simples
* **Nota:** O agente deixa de responder apenas "certo" ou "errado" e passa a atribuir uma nota, como de 0 a 10.
* **Gates graduais:** Por exemplo, acima de 7 passa; abaixo disso, volta para revisão.
* **Ganho:** Separa conformidade mínima de qualidade desejada, o que é útil quando várias soluções funcionam, mas nem todas têm o mesmo nível.
* **Papel da nota:** É um mecanismo de decisão, não apenas um diagnóstico.

### 4. Justificativa como insumo para revisão
* **Nota sozinha é insuficiente:** O valor real aparece quando o agente explica por que deu aquela nota.
* **Problemas concretos:** O reasoning pode apontar logo mal organizado, elementos desalinhados, navegação confusa ou sinais de complexidade excessiva no código.
* **Crítica estruturada:** O agente executor recebe o que melhorar, em vez de um pedido de nova tentativa às cegas.
* **Efeito:** A revisão fica mais direcionada e o ciclo de iteração ganha eficiência.

### 5. Rubricas também se aplicam ao código
* **Visão comum no back-end:** Avaliação como teste automatizado que passa ou falha, o que cobre apenas parte da qualidade.
* **Critérios graduais para código:** Legibilidade, organização, complexidade percebida e consistência com padrões esperados.
* **Como aplicar:** Prompts claros permitem que a IA pontue o resultado e justifique a avaliação.
* **Complemento:** Não substitui verificações mecânicas; cobre o que não cabe bem em regra binária.

### 6. LLM as judge para medições subjetivas
* **Onde é comum:** Em sistemas com IA, especialmente fora do fluxo estrito de codificação, para avaliar resultados qualitativos.
* **Quando serve:** Quando há métricas quantitativas, mas elas não capturam aspectos subjetivos relevantes, como qualidade de design, navegação ou comportamento percebido.
* **Como funciona:** O modelo avaliador aplica a rubrica e produz uma medição comparável mesmo em domínios menos determinísticos.
* **Ganho:** Trata a subjetividade de forma controlada, em vez de deixá-la totalmente informal.

### 7. Aplicação em Harness Engineering
* **Escolha por tipo de trabalho:** A decisão entre validação binária e rubrica depende do que está sendo avaliado.
* **Quando usar rubrica:** Quando o objetivo exige julgamento qualitativo, como design de página, navegação, comportamento do sistema ou qualidade do código.
* **Processo repetível:** O importante é transformar o julgamento em **nota, gate e justificativa**.
* **Resultado:** A qualidade subjetiva passa a participar do pipeline de decisão e revisão.

## Aula 8: Verificação funcional

Trata da validação do **comportamento real da aplicação no browser**, porque um sistema pode passar nos testes e ainda falhar no fluxo do usuário. Ferramentas como **Playwright** e **Puppeteer** executam as ações, mas o que deve ser validado vem de um **contrato explícito**, comum a quem desenvolve e a quem testa. Com ele, o agente cumpre uma **checklist objetiva** em vez de navegar sem direção.

---

### 1. Verificação funcional além do código
* **O que valida:** O comportamento real da aplicação na interface, e não apenas a correção local do código ou o sucesso de testes unitários.
* **Por que existe:** Uma aplicação pode continuar "passando nos testes" e ainda assim falhar no fluxo que o usuário executa.
* **Relevância no front-end:** Mudanças em uma área podem quebrar outra sem que todos os efeitos apareçam em testes de código isolados.

### 2. Regressões em sistemas que crescem
* **Crescimento e risco:** Quanto maior o sistema, maior a chance de regressões entre partes que evoluem em paralelo.
* **Feature concluída:** Não depende só de implementar um trecho de código, mas de confirmar que os pontos principais do sistema continuam operando no ambiente real.
* **Camada de segurança:** Navegar pela aplicação e validar features críticas cobre falhas que testes mais locais podem não detectar.

### 3. Ferramentas de navegação automatizada
* **Playwright e Puppeteer:** Executam ações no browser para verificar se a aplicação responde como esperado.
* **Valor:** Não está apenas em automatizar cliques e navegação, mas em permitir que a validação siga fluxos funcionais completos.
* **Limite:** São mecanismo de execução; o critério do que validar precisa vir de uma definição anterior.

### 4. Contrato de verificação funcional
* **Ponto central:** Não é mandar um agente "navegar e ver se está tudo funcionando", mas definir um **contrato explícito** do que precisa ser testado para considerar a feature pronta.
* **O que descreve:** O comportamento esperado do software, como referência comum entre quem implementa e quem valida.
* **Sem esse acordo:** A avaliação fica subjetiva, incompleta e difícil de reproduzir.

### 5. Alinhamento entre desenvolvimento e teste
* **Mesmo contrato para os dois lados:** Quem desenvolve implementa para satisfazê-lo; quem testa valida exatamente o mesmo contrato.
* **O que evita:** Ambiguidade e o cenário em que a feature parece pronta para uma parte do processo, mas falha nos critérios da outra.
* **Em Harness Engineering:** O teste funcional passa a ser parte do fluxo de entrega, e não uma inspeção solta no final.

### 6. Checklist executável para agentes
* **Execução objetiva:** Com o contrato definido, o agente usa Playwright, Puppeteer ou ferramenta equivalente para executar uma checklist.
* **Papel do agente:** Deixa de improvisar exploração livre da interface e passa a cumprir um mapa de ações e verificações previamente estabelecido.
* **Critério de aceite:** Se os itens do contrato passam, a feature atende ao critério funcional combinado.

### 7. Verificação funcional como processo
* **Visão do todo:** Testes de engenharia não devem olhar apenas para uma feature isolada ou um pedaço pequeno do sistema.
* **Clareza necessária:** O que precisa ser testado e como isso será validado de forma consistente.
* **Papel do harness:** Organizar um mapa de ações que garanta cobertura dos pontos essenciais do sistema, em vez de deixar a IA sair navegando sem direção.

## Aula 9: Observabilidade

Coloca **logs, métricas e traces** como **insumo de avaliação** do agente já durante o desenvolvimento, e não apenas em produção. É assim que **requisitos não funcionais**, como latência e comportamento sob carga, se tornam verificáveis. A ferramenta é secundária: o essencial é que o agente consiga **acessar e consultar** esses dados durante a execução do harness.

---

### 1. Observabilidade como entrada do harness
* **Definição:** Reúne sinais operacionais como logs, métricas e traces para tornar o comportamento do sistema inspecionável.
* **Além da produção:** Em sistemas com agentes, passa a ser insumo de avaliação durante o desenvolvimento.
* **Papel do harness:** Expor esses dados ao agente para que ele verifique se a aplicação realmente funciona sob os critérios exigidos.
* **Sem visibilidade:** A validação fica restrita ao comportamento funcional aparente.

### 2. Requisitos não funcionais precisam ser verificáveis
* **Parte do ciclo de verificação:** Requisitos não funcionais também precisam ser avaliados pelo agente.
* **O que testes locais não mostram:** Latência, comportamento sob carga e conformidade com limites operacionais não podem ser inferidos apenas pelo sucesso deles.
* **Evidências observáveis:** O ambiente deve produzi-las para que o agente possa confirmar ou reprovar o resultado.
* **Efeito:** A qualidade operacional vira dado consumível, e não julgamento tardio.

### 3. Teste de carga como fonte de evidência
* **Desperdício:** Em uma aplicação crítica, rodar um teste de carga sem tornar os resultados acessíveis ao agente joga fora informação valiosa.
* **Fluxo correto:** Executar o teste, registrar os sinais gerados e permitir que o agente consulte logs e métricas para verificar se o sistema permaneceu dentro dos parâmetros esperados.
* **O que permite detectar:** Casos em que a aplicação funciona em ambiente local, mas degrada sob concorrência elevada.
* **Questão real:** Não é o código "rodar", e sim sustentar o comportamento exigido.

### 4. Tracing distribuído e OpenTelemetry
* **Inspeção de traces:** Com OpenTelemetry, o agente pode verificar o percurso de uma transação por diferentes partes da aplicação.
* **Spans no código:** Mostram onde a operação passou e ajudam a confirmar se a instrumentação esperada está presente.
* **Utilidade:** Diagnosticar gargalos e validar se o comportamento observado corresponde ao desenho operacional pretendido.
* **Evidência rastreável:** O fluxo antes tratado apenas como execução também passa a servir de prova.

### 5. Stack de observabilidade acessível ao agente
* **Requisito principal:** O agente precisa acessar os dados de observabilidade; a escolha da ferramenta é secundária.
* **Formas de fazer:** Uma Elastic Stack disponível no ambiente, com componentes subidos em Docker, ou integrações diretas com OpenTelemetry.
* **O que importa:** Métricas, logs e traces coletados e consultáveis durante a execução do harness.
* **Risco:** Observabilidade desconectada do processo automatizado não ajuda o agente a decidir.

### 6. Observabilidade como parte do processo de desenvolvimento
* **Restrições clássicas permanecem:** Desenvolver com agentes não as elimina; apenas aumenta a necessidade de torná-las explícitas no ambiente.
* **Exemplo:** Um sistema pode funcionar na máquina do desenvolvedor e falhar quando 100 mil usuários acessam simultaneamente.
* **Embutida no harness customizado:** Permite avaliar o agente também pela capacidade de atender requisitos de qualidade em condições realistas.
* **Ignorar isso:** Produz uma automação funcionalmente correta, mas **operacionalmente ingênua**.

## Aula 10: Gestão de degradação

Trata a **degradação de código** como condição normal de operação em sistemas com agentes, já que a velocidade de geração aumenta o acúmulo de resíduos, o chamado **AI slop**. A resposta combina **prevenção**, com evaluator e simplificação ao final de cada feature, e **limpeza contínua**, com agentes que atuam como **garbage collectors** e abrem PRs de refatoração. O problema não nasceu com a IA, mas a escala e a velocidade exigem um processo **intencional**.

---

### 1. Degradação de código em sistemas com agentes
* **Definição:** Acúmulo progressivo de resíduos técnicos, como código morto, lógicas desnecessárias, algoritmos piores que o necessário e sobras de mudanças anteriores.
* **Por que cresce com agentes:** A velocidade de geração aumenta muito o volume de desvios introduzidos no repositório.
* **Premissa de projeto:** Não assumir que o modelo vai acertar sempre, mas considerar que ele vai falhar de forma recorrente.
* **Condição normal:** Harness Engineering precisa tratar a degradação como parte da operação, não como exceção.

### 2. AI slop como efeito operacional
* **Definição:** Sujeira produzida pela geração automática de código, com trechos redundantes, estruturas desnecessárias e resíduos que continuam no sistema mesmo depois de a feature funcionar.
* **Por que importa:** O código pode continuar funcionalmente correto e, ainda assim, piorar em clareza, desempenho e manutenção.
* **Limite dos guardrails e da avaliação:** Reduzem o erro visível, mas não eliminam completamente esse tipo de resíduo.
* **Consequência:** A qualidade do harness depende também de mecanismos voltados à limpeza contínua.

### 3. Agentes de limpeza e refatoração contínua
* **Garbage collectors de código:** Agentes rodam em background para escanear desvios e abrir PRs de refatoração.
* **Objetivo:** Não é criar novas features, mas remover código morto, simplificar trechos desnecessários e corrigir resíduos de mudanças anteriores.
* **Fluxo recorrente:** A limpeza deixa de depender de esforço manual esporádico.
* **Resultado:** A degradação deixa de se acumular silenciosamente por semanas ou meses.

### 4. Simplificação ao final de cada feature
* **Forma mais proativa:** Executar um simplificador de código sempre que uma feature termina.
* **Como funciona:** Compara diferenças entre commits e tenta reduzir a complexidade acidental antes que ela se estabilize no código-base.
* **Vantagem:** Age enquanto o contexto da mudança ainda está fresco e o resíduo ainda é pequeno.
* **Custo menor:** Limpar cedo custa menos do que organizar mutirões posteriores para remover tranqueiras espalhadas pelo sistema.

### 5. Prevenção versus limpeza posterior
* **Estratégias complementares:** Limpar depois que a sujeira aparece ou impedir que ela entre com tanta facilidade.
* **Evaluator na prevenção:** Pode ser incorporado ao fluxo para verificar a mudança durante o desenvolvimento e minimizar a entrada de resíduos.
* **Não substitui a limpeza:** Apenas reduz a taxa de degradação na origem.
* **Harness mais robusto:** Combina prevenção com remoção contínua, em vez de apostar só em uma das abordagens.

### 6. Degradação não é exclusiva de IA
* **Problema antigo:** Código morto, sobras de feature e decisões locais que envelhecem mal já existiam em times humanos.
* **O que muda:** Escala e velocidade, porque a IA produz muito código em pouco tempo.
* **Necessidade de processo:** Não basta revisar pontualmente; é preciso manter um mecanismo ativo de inspeção e correção.
* **Vale também sem IA:** Um agente de limpeza aplicado a um sistema sem histórico de IA ainda tende a encontrar problemas e abrir PRs relevantes.

### 7. Intencionalidade no harness
* **Gestão explícita:** A degradação precisa ser tratada de forma clara no desenho do harness.
* **Geração, avaliação e verificação funcional não bastam:** Organizá-las não resolve se o processo permite que resíduos se acumulem a cada ciclo de entrega.
* **Bloquear e remover:** O harness deve tentar impedir a entrada de sujeira e, quando ela passar, forçar sua remoção por meio de verificações, simplificação e refatoração assistida.
* **Qualidade sustentável:** Depende tanto de produzir código quanto de impedir que ele se deteriore com o próprio throughput.
