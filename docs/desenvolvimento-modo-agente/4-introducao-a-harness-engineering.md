# Módulo 4 - Introdução a Harness Engineering

## Sumário

- [Aula 1: Introdução e o que esperar](#aula-1-introdução-e-o-que-esperar)

- [Aula 2: O que é Agent Harness](#aula-2-o-que-é-agent-harness)

- [Aula 3: General-purpose harness](#aula-3-general-purpose-harness)

- [Aula 4: User Harness](#aula-4-user-harness)

- [Aula 5: Harness vs Context vs Prompt Engineering](#aula-5-harness-vs-context-vs-prompt-engineering)

- [Aula 6: Parênteses para artigos importantes](#aula-6-parênteses-para-artigos-importantes)

- [Aula 7: Desafios para domar o Agente](#aula-7-desafios-para-domar-o-agente)

- [Aula 8: Context anxiety e Self-evaluation](#aula-8-context-anxiety-e-self-evaluation)


## Aula 1: Introdução e o que esperar

Aula de **abertura** do módulo. Apresenta **Harness Engineering** como a prática de criar **limites e condições de execução** para que o modelo opere em um ambiente mais controlado. Como a IA é **probabilística**, o objetivo não é obediência absoluta, e sim **reduzir desvios** e tornar o resultado **testável**, o que dá segurança para integrar o modelo ao fluxo de desenvolvimento.

---

### 1. Harness Engineering
* **Definição:** Prática de criar limites e condições de execução para que um modelo opere dentro de um ambiente mais controlado.
* **Objetivo:** Não é "melhorar a inteligência" do modelo de forma abstrata, mas reduzir o espaço para desvios e aumentar a aderência entre o que foi pedido e o que será produzido.
* **Por que importa:** No desenvolvimento em modo agente, a qualidade do resultado depende tanto do modelo quanto das restrições e estruturas ao redor dele.
* **Função permanente:** O nome pode variar ao longo do tempo, mas a função central continua sendo dar **forma operacional ao comportamento esperado**.

### 2. Controle de comportamento em projetos reais
* **Dois cenários:** O controle precisa funcionar tanto em projetos com codebase existente quanto em projetos iniciados do zero.
* **Mesmo problema:** Fazer o modelo seguir instruções com consistência suficiente para produzir código e comportamentos alinhados ao objetivo do projeto.
* **Papel das estratégias de harness:** Orientar a execução, reduzir respostas fora do escopo e evitar que o agente tome caminhos não desejados.
* **Liberdade sem estrutura:** Quanto maior ela for, maior a chance de o modelo divergir do que foi solicitado.

### 3. IA como sistema probabilístico
* **Sem garantia total:** Não há aderência perfeita e repetível em 100% dos casos.
* **Instrução clara não basta:** O resultado ainda depende de distribuições de probabilidade e de escolhas internas do modelo durante a geração.
* **Problema central:** Não é exigir obediência absoluta, e sim construir mecanismos que diminuam a **variabilidade indesejada**.
* **Resposta prática:** Harness Engineering surge exatamente para lidar com essa limitação estrutural.

### 4. Minimização de desvios
* **O que é desvio:** Qualquer produção de código ou comportamento que se afasta do que foi solicitado.
* **Como o harness atua:** Impõe limites, contexto e condições que tornam a saída mais previsível.
* **Incerteza reduzida, não eliminada:** A natureza probabilística continua presente, mas com menos influência no resultado final.
* **Em termos de engenharia:** Trata-se de trocar improvisação por **controle operacional**.

### 5. Testabilidade e segurança do resultado
* **Condições para testar:** Além de orientar o modelo, o harness permite testar se a saída corresponde ao que era esperado.
* **Confiança verificável:** A confiança em sistemas com IA não pode depender apenas de impressão subjetiva; precisa vir de mecanismos que verifiquem comportamento e resultado.
* **Ambiente bem estruturado:** Facilita validar se o pedido foi seguido e identificar quando houve desvio.
* **Consequência prática:** Mais segurança para integrar o modelo ao fluxo de desenvolvimento.

## Aula 2: O que é Agent Harness

Define **Agent Harness** como a camada que envolve o modelo e o torna útil para um problema real, resumida na fórmula **agente = modelo + harness**. O ponto de engenharia é calibrar os limites: apertados demais, desperdiçam a capacidade do modelo; soltos demais, permitem comportamentos indesejados. Por isso, o harness **evolui continuamente** com o modelo e com os erros observados, e tende a ser **específico para cada projeto**.

---

### 1. Agent Harness
* **Definição:** Camada que envolve o modelo para transformá-lo em algo útil para um problema real.
* **Agente = modelo + harness:** O modelo fornece a inteligência; o harness cria as condições para ela operar com direção, restrições e contexto.
* **Sem essa camada:** O modelo continua genérico, mesmo quando foi otimizado para código.
* **Valor do harness:** Converter capacidade bruta em comportamento aplicável.

### 2. Harness Engineering como construção de sistemas ao redor do modelo
* **O que é:** Construir sistemas em volta do modelo para que ele funcione como uma **engine de trabalho**.
* **O que inclui:** Tudo o que conecta o modelo ao problema a ser resolvido, como limites, ambiente, instruções e estruturas de apoio.
* **"Se você não é o modelo, você é o harness":** A frase delimita o escopo, porque quase toda a engenharia do agente acontece fora do core do LLM.
* **Foco:** Não é treinar o modelo, mas moldar como ele atua.

### 3. Limites não são controle absoluto
* **Limitar não é prender:** Colocar limites não significa manter o modelo rigidamente preso a um conjunto fixo de regras ou ferramentas.
* **Modelos evoluem:** Com o tempo, executam tarefas mais complexas com mais autonomia, o que torna contraproducente um ambiente excessivamente restritivo.
* **Harness apertado demais:** Reduz o espaço de ação do modelo e desperdiça capacidades que poderiam gerar melhores resultados.
* **Harness solto demais:** O modelo pode agir de formas indesejadas.

### 4. Granularidade de tarefas e aproveitamento do potencial do modelo
* **Granularidade excessiva:** Um modelo com alta capacidade de codificação perde valor quando recebe apenas tarefas mínimas, porque passa a operar como executor mecânico.
* **Efeito no harness:** Limita o modelo a reproduzir passos, em vez de explorar sua capacidade de resolver problemas com mais amplitude.
* **Equilíbrio:** Dar autonomia suficiente para aproveitar o potencial do modelo, sem abrir mão das restrições que preservam o comportamento esperado.
* **Decisão de engenharia:** Esse ajuste não é uma configuração universal.

### 5. Evolução contínua do harness
* **Evolução conjunta:** O harness precisa evoluir com o modelo e com os erros observados no uso real.
* **Erro repetido como sinal:** Quando o agente falha repetidamente em um mesmo ponto, o ambiente precisa ser ajustado.
* **Forma prática:** Refinar artefatos como `AGENTS.md`, alterando instruções e limites para reduzir reincidências.
* **Não é estático:** O harness é calibrado continuamente conforme o comportamento do agente.

### 6. Especificidade por projeto
* **O que determina o harness:** O tipo de problema, o fluxo de trabalho e os erros recorrentes daquele contexto.
* **Reuso exige adaptação:** Não faz sentido assumir que um mesmo repositório ou configuração serve a projetos diferentes sem ajustes.
* **Mesmo time, harnesses distintos:** Dois projetos de um mesmo time podem exigir harnesses diferentes.
* **Unidade de ajuste:** Costuma ser o problema concreto, não a organização.

### 7. Leitura de referências técnicas
* **Repertório técnico:** A construção de harnesses depende fortemente de conhecimento consolidado em artigos e referências da área.
* **Campo em evolução rápida:** Acompanhar essas fontes ajuda a entender por que certos limites funcionam, quando devem ser removidos e como adaptar o ambiente à evolução dos modelos.
* **O que o hábito evita:** Decisões baseadas apenas em tentativa e erro local.
* **Parte da prática:** Em engenharia de agentes, leitura técnica faz parte da implementação.

## Aula 3: General-purpose harness

Mostra que o harness não existe só em sistemas altamente customizados: ele já está em ferramentas amplamente usadas, que oferecem um **ambiente base** para o agente operar. O que caracteriza esse **general-purpose harness** são mecanismos como **agent loop, contexto persistente, permissões, hooks, sandboxing e tools**. Ele é **neutro**, igual para todos os usuários, e serve de base estável para a customização posterior.

---

### 1. General-purpose harness
* **Definição:** Ambiente base que permite a um agente operar de forma útil dentro de uma ferramenta de desenvolvimento.
* **Já existe em produtos conhecidos:** O papel de harness aparece em Claude Code, Codex, Gemini, GitHub Copilot e Cursor, e não apenas em sistemas altamente customizados.
* **Quando a ferramenta é harness:** Quando conversa com o agente, mantém um loop de execução e oferece meios para ele agir ao longo do tempo.
* **Por que "general-purpose":** O ambiente foi desenhado para servir a muitos projetos, não a um caso específico.

### 2. Ferramentas de desenvolvimento como harness
* **Descrições compatíveis:** Uma plataforma agêntica pode ser chamada de ambiente de desenvolvimento e de harness ao mesmo tempo.
* **Diferença de ênfase:** "Plataforma" enfatiza a experiência de uso; "harness" enfatiza os mecanismos que enquadram o comportamento do agente.
* **O que entra na categoria:** SDKs, CLIs e IDEs, quando fornecem agent loop, contexto persistente, permissões, hooks, sandboxing e acesso a tools.
* **Efeito combinado:** A presença conjunta desses elementos transforma a ferramenta em um **corpo operacional** para o modelo.

### 3. Mecanismos que caracterizam o harness
* **Mais que interface:** O harness não se resume a uma interface bonita ou a um chat acoplado ao modelo; exige infraestrutura para execução contínua, isolamento e interação controlada com o ambiente.
* **Persistência de contexto:** Mantém a continuidade entre passos.
* **Sistema de permissão:** Restringe ações.
* **Hooks:** Permitem pontos de extensão.
* **Sandboxing:** Reduz o risco operacional.
* **Resultado:** A ferramenta deixa de ser apenas um frontend e passa a coordenar como o agente trabalha.

### 4. Harness em diferentes níveis de abstração
* **Baixo nível:** Claude SDK e Codex Core, mesmo mais próximos da infraestrutura, já possuem mecanismos de harness.
* **Aplicações prontas:** Claude Code, Codex App, Codex CLI, Gemini CLI, GitHub Copilot e Cursor expõem isso em formatos mais acessíveis ao desenvolvedor.
* **O que muda:** O nível de abstração e o grau de acabamento da experiência, não a presença do harness.
* **Consequência:** Uma CLI também pode ser harness, assim como uma IDE.

### 5. Claude Code como exemplo de desacoplamento entre modelo e ambiente
* **O modelo não opera sozinho:** No Claude Code, ele atua dentro de um ambiente que fornece isolamento, orquestração e integração com componentes externos.
* **"Cérebro" e "corpo":** O modelo responde pela capacidade inferencial; o harness organiza sessões, tools, MCP e os demais recursos necessários para executar tarefas.
* **Resultado prático:** O modelo age em um sistema controlado, em vez de interagir diretamente com o mundo sem mediação.
* **Ganho:** O desacoplamento torna o comportamento mais administrável.

### 6. Controle do modelo e comunicação com o entorno
* **O que "controlar o modelo" significa:** Enquadrar como a inteligência do modelo é aplicada, não substituí-la.
* **Mediação:** O harness media a comunicação com arquivos, ferramentas, sessões e outros componentes para produzir resultados úteis no fluxo de programação.
* **Espaço definido:** Em vez de deixar o agente agir solto, a plataforma define por onde ele pode operar e quais recursos pode usar.
* **Efeito:** Transforma capacidade probabilística em **comportamento operacional consistente**.

### 7. Neutralidade do harness genérico
* **Mesma base para todos:** É um "carro igual para todo mundo", com ambiente inicial, mecanismos de execução e limites fundamentais compartilhados.
* **Especialização posterior:** Surge quando cada desenvolvedor ajusta o ambiente ao próprio contexto e refina o uso para um tipo de problema.
* **Limite e valor:** O harness genérico não resolve sozinho o caso específico, mas cria a base estável sobre a qual a customização acontece.

## Aula 4: User Harness

Apresenta o **user harness**, a camada que o próprio usuário constrói sobre o coding agent e os harnesses de propósito geral. Ele costuma começar como um **kit genérico reaproveitável** e se **especializa** conforme o projeto avança, sempre como **estrutura mutável**. Como o comportamento do agente nasce da combinação entre modelo e harness, **trocar de modelo exige revalidação**, de preferência com testes em paralelo ao fluxo principal.

---

### 1. User Harness como camada criada pelo usuário
* **Definição:** Camada de ambiente construída pelo usuário sobre as capacidades já expostas pelo coding agent e pelos harnesses de propósito geral.
* **O que inclui:** Artefatos como `AGENTS.md`, `CLAUDE.md`, custom hooks, skills, linters e MCP servers, desde que usados para moldar o comportamento do agente no contexto real de desenvolvimento.
* **Ideia central:** Parte relevante do harness nasce da customização feita por quem usa o sistema.
* **Valor:** Transformar capacidades genéricas em um ambiente operacional ajustado ao modo de trabalho do time ou do projeto.

### 2. Harness genérico reutilizável
* **Nem tudo é específico:** Um user harness não precisa nascer para um único repositório.
* **O que costuma se repetir:** Instruções recorrentes no `AGENTS.md`, scripts reutilizáveis em uma linguagem específica e padrões internos da empresa presentes em vários projetos.
* **Kit de convenções:** Não é o harness universal do agente, mas um conjunto pessoal ou organizacional de convenções reaproveitáveis.
* **Ganho:** Acelera o setup inicial, porque reduz a necessidade de reconstruir o ambiente do zero a cada novo contexto.

### 3. Evolução do genérico para o específico
* **Especializações locais:** Com o avanço do projeto, o harness genérico tende a ser especializado.
* **Exemplo:** Em arquivos como `CLAUDE.md`, uma regra ampla de estrutura de pastas pode deixar de servir quando um módulo exige organização ou comportamento diferente do restante do sistema.
* **Fork conceitual:** A base continua existindo, mas passa a receber instruções específicas para partes particulares do código.
* **Resultado:** Um ambiente progressivamente mais aderente ao projeto real do que ao template inicial.

### 4. Harness como estrutura mutável
* **Não é configuração congelada:** O harness não deve ser tratado como algo estático, definido no início do trabalho.
* **Mudança puxa mudança:** Como ele contém e controla o ambiente em que o agente opera, qualquer mudança relevante no ambiente pode exigir ajuste correspondente.
* **O que pode mudar:** A organização do código, as restrições do projeto e as formas desejadas de interação com o agente.
* **Harness útil:** Acompanha a evolução do sistema, em vez de tentar impor para sempre a mesma estrutura inicial.

### 5. Troca de modelo exige revalidação do harness
* **Risco operacional:** Trocar o modelo sem revisar o harness não é necessariamente um erro, mas introduz risco.
* **O que pode mudar:** Um modelo novo pode interpretar instruções de outra forma, respeitar menos certos limites ou agir com mais iniciativa do que o fluxo anterior tolerava.
* **Sistema efetivo:** O comportamento emerge da combinação entre modelo e harness; mudar o modelo altera o sistema, mesmo com os arquivos de configuração iguais.
* **Conclusão:** A compatibilidade prática precisa ser **validada, não presumida**.

### 6. Estratégia segura para adoção de novos modelos
* **Custo da troca imediata:** Com o projeto estável e pressão de entrega, migrar na hora para um modelo novo tende a custar produtividade.
* **Abordagem segura:** Manter o fluxo atual no caminho principal e testar o novo modelo em paralelo.
* **O que observar:** Regressões, desvios de comportamento e mudanças de iniciativa indesejadas.
* **Quando redobrar o cuidado:** Quando o agente começa a executar ações antes da confirmação esperada ou passa a responder de forma mais ousada.
* **Critério de migração:** Estabilidade operacional, não apenas novidade tecnológica.

## Aula 5: Harness vs Context vs Prompt Engineering

Separa três disciplinas que costumam ser confundidas: **Prompt Engineering** cuida da **instrução**, **Context Engineering** cuida do que o agente **pode ver** e **Harness Engineering** cuida das **condições operacionais** em que ele trabalha. O harness não substitui as outras camadas; ele as **envolve e coordena**. Essa camada se torna indispensável quando o agente precisa programar de forma **autônoma por horas**.

---

### 1. Harness Engineering
* **Definição:** Disciplina de projetar e operar o ambiente em que o agente trabalha.
* **Foco:** Como construir o harness de forma sistemática para reduzir erros recorrentes e sustentar a execução autônoma.
* **Lógica iterativa:** Quando o agente falha de um jeito previsível, o ambiente é ajustado para impedir que a mesma falha volte a ocorrer.
* **Efeito:** Transforma improviso em engenharia.

### 2. Prompt Engineering
* **Definição:** Trata da forma de comunicação com o agente.
* **O que organiza:** Como a instrução é formulada, quais técnicas de prompting são usadas e como a pergunta influencia a qualidade da resposta.
* **Técnicas:** Chain-of-thought e few-shot entram nessa camada porque alteram a estrutura da interação, não o ambiente de execução.
* **Objetivo:** Melhorar a troca de informação entre humano, agente e os demais componentes com os quais ele interage.

### 3. Context Engineering
* **Definição:** Define o que o agente pode ver para executar a tarefa.
* **O que inclui:** Dados, documentos, histórico e o controle da janela de contexto, ou seja, o que entra, o que sai e quanto da tarefa cabe naquele espaço.
* **Em sessões de codificação:** Afeta diretamente o tamanho adequado da tarefa e a quantidade de informação fornecida.
* **Critério:** Não é "dar o máximo possível", mas fornecer o **mínimo necessário** para que o agente trabalhe bem.

### 4. Relação entre prompt, contexto e harness
* **Harness engloba:** O que será pedido ao agente, o contexto que será disponibilizado e o ambiente em que ele vai operar.
* **Envolve, não substitui:** O harness coordena as outras camadas, e essa distinção evita tratar termos diferentes como sinônimos.

A diferença entre as três camadas é de escopo:

| Camada | Do que cuida |
| --- | --- |
| **Prompt** | Da instrução |
| **Contexto** | Da visibilidade |
| **Harness** | Das condições operacionais que tornam a execução confiável por longos períodos |

### 5. Autonomia prolongada exige ambiente
* **Prompt e contexto não bastam:** Isoladamente, deixam de ser suficientes quando o agente precisa programar de forma autônoma por horas.
* **O que o ambiente precisa ter:** Ferramentas, validações, arquitetura bem definida, restrições e guidance operacional.
* **Disciplina de design:** A estrutura do harness genérico passa a ser usada para sustentar autonomia contínua.
* **Resultado esperado:** Não apenas uma boa resposta pontual, mas um fluxo de trabalho estável.

### 6. Harness Engineering como processo de design
* **O que se decide:** Quais ferramentas o agente pode usar, quais validações bloqueiam saídas ruins, quais consultas contextuais são permitidas e como o agente será guiado passo a passo.
* **Sistema de suporte:** Essas decisões sustentam o comportamento do modelo, em vez de depender apenas da capacidade bruta dele.
* **Ganhos de um bom desenho:** Melhora a previsibilidade, reduz retrabalho e torna o agente mais útil em cenários reais de desenvolvimento.
* **Onde está a engenharia:** Na composição deliberada do ambiente.

## Aula 6: Parênteses para artigos importantes

Uma pausa para recomendar a **leitura direta das fontes** que embasam o capítulo: artigos de **Anthropic, OpenAI, Martin Fowler, ThoughtWorks e LangChain**. Em um campo cuja **terminologia ainda está se consolidando**, ler o original reduz a dependência de interpretações de segunda mão e permite comparar abordagens. A leitura **complementa** o conteúdo guiado e torna a formação mais crítica.

---

### 1. Artigos-fonte como base conceitual
* **Onde o campo nasce:** Parte importante do vocabulário, das práticas e dos limites de Harness Engineering aparece primeiro em artigos técnicos de empresas e autores que constroem esses sistemas na prática.
* **Ganho da leitura direta:** Reduz a dependência de interpretações de segunda mão e ajuda a entender de onde vêm as linhas de raciocínio adotadas ao longo do capítulo.
* **Por que importa aqui:** O campo evolui rápido e a terminologia ainda está se consolidando.

### 2. Por que ler diretamente Anthropic, OpenAI, Martin Fowler, ThoughtWorks e LangChain
* **Problemas semelhantes, enquadramentos diferentes:** As fontes tratam de harness para long-running agents, desenho de sistemas agênticos e formas de estruturar o ambiente ao redor do modelo.
* **O que a comparação revela:** Definições, prioridades arquiteturais, restrições operacionais e escolhas de implementação.
* **Onde está o ganho:** Em observar convergências e divergências entre abordagens maduras, em vez de buscar uma formulação única e definitiva.

### 3. Leitura técnica como forma de entender a evolução do campo
* **Registro da evolução interna:** Os artigos mostram como evoluem as empresas que estão construindo seus próprios sistemas.
* **De hipótese a padrão:** Permitem acompanhar como práticas de agent engineering deixam de ser hipóteses e viram padrões recorrentes.
* **Benefício:** Ajuda a distinguir moda passageira de fundamento técnico.

### 4. Artigos como referência para os próximos capítulos
* **Base de raciocínio:** Os próximos tópicos se apoiam nessas leituras, não como autoridade abstrata.
* **Origem das decisões:** Várias escolhas conceituais e terminológicas adotadas adiante derivam dessas fontes, e conhecê-las melhora a interpretação do restante do capítulo.
* **O que o aluno ganha:** Consegue validar premissas, identificar nuances e até produzir insights próprios a partir da fonte original.

### 5. Leitura complementar não substitui estudo guiado
* **Papéis diferentes:** O conteúdo guiado organiza o percurso; a leitura direta das fontes amplia profundidade e precisão.
* **Detalhes aparecem antes:** Em temas emergentes, costumam surgir primeiro em posts de engenharia, essays técnicos e textos de autores de referência, antes de virarem consenso didático.
* **Resultado:** Uma formação mais crítica e menos dependente de resumos.

## Aula 7: Desafios para domar o Agente

Reúne os problemas que surgem quando agentes produzem código em **alta velocidade**: documentação que **envelhece**, PRs grandes demais para **revisão humana**, **deriva arquitetural** por pequenas violações acumuladas e **código morto** que o agente passa a tratar como exemplo válido. Instruções estáticas são úteis como base, mas insuficientes como único controle. O harness precisa **conter o fluxo**, garantir qualidade mínima antes da revisão e incluir **limpeza recorrente** e **revisão assistida por IA**.

---

### 1. Limites do harness documental
* **Orientam, mas não carregam tudo:** Arquivos como `CLAUDE.md`, `AGENTS.md` e registros de decisão não conseguem representar toda a complexidade real de um codebase maduro.
* **Acúmulo mais rápido que o registro:** Regras de negócio, exceções históricas, motivos de falha e decisões arquiteturais crescem além do que esses artefatos conseguem representar.
* **Envelhecimento:** A documentação fica desatualizada com facilidade quando módulos mudam, pull requests são mergeadas e o comportamento esperado do sistema evolui.
* **Conclusão:** Instruções estáticas são úteis como base, mas insuficientes como mecanismo único de controle.

### 2. Estruturas iniciais como apoio temporário
* **Guia inicial:** Uma árvore de diretórios explícita pode reduzir a ambiguidade.
* **Quando ajuda mais:** No começo de um projeto ou ao entrar em um codebase grande já existente, quando o agente ainda não tem pistas suficientes para navegar com segurança.
* **Problema:** A estrutura do sistema muda, e qualquer representação rígida dela tende a ficar obsoleta.
* **Uso adequado:** Funciona melhor como instrumento transitório do que como fonte permanente de verdade.

### 3. Confiabilidade sob alta velocidade de entrega
* **Descompasso:** A velocidade de produção com agentes pode ultrapassar a capacidade humana de validação, o que vira um problema operacional.
* **Sintomas:** Com várias features críticas avançando ao mesmo tempo, surgem pull requests grandes, interfaces alteradas e conflitos frequentes entre mudanças concorrentes.
* **Novo gargalo:** Deixa de ser escrever código e passa a ser revisar, integrar e garantir que tudo continua funcionando após o merge.
* **Papel do harness:** Tratar confiabilidade como **disciplina de contenção de fluxo**, não apenas como instrução de comportamento do modelo.

### 4. Escala de PRs e limite do code review humano
* **Mudança de risco:** Com dezenas de PRs por dia, o risco principal passa a ser integração incorreta, não falta de produtividade.
* **Baixa auditabilidade:** Em revisões com milhares de linhas alteradas, nenhum humano consegue validar com profundidade cada impacto estrutural, regressão potencial e interação entre mudanças paralelas.
* **Revisão manual não basta:** Confiar apenas nela é insuficiente nesse cenário.
* **O que o harness deve garantir:** Que o código já chegue com um nível mínimo de funcionamento e qualidade antes de depender do olhar humano.

### 5. Desvio gradual da arquitetura
* **Erosão por pequenas violações:** A arquitetura não se perde de uma vez, mas por violações acumuladas.
* **Exemplos de desvio local:** Um DTO fora do padrão, um `if` acessando algo indevido ou uma dependência colocada no lugar errado.
* **Propagação pela IA:** O agente é muito bom em detectar e propagar padrões; os desvios viram exemplos e são ampliados até se tornarem o **novo normal** do codebase.
* **Deriva arquitetural:** Repositórios aparecem em services, regras de negócio escorrem para controllers e a estrutura original se degrada sem ruptura explícita.

### 6. Pressão por entrega acelera a degradação
* **Menos tolerância a correções:** Quanto maior a pressão por velocidade, menor tende a ser o espaço para correções estruturais que não entregam feature imediatamente.
* **Desvios parecem baratos:** Cada um é aceito porque custa pouco no curto prazo.
* **Cobrança posterior:** O acúmulo vira caos local, dificuldade de manutenção e perda de previsibilidade do agente.
* **Harness como proteção:** Organizá-lo é uma estratégia para impedir que a urgência operacional redefina a arquitetura por erosão.

### 7. Dívida técnica e código morto em codebases agênticos
* **Crescimento acelerado:** O codebase fica mais complexo com ou sem IA, mas agentes aceleram a expansão e, com ela, o acúmulo de resíduos.
* **Falta de refatoração:** Sem refatoração contínua e intencional, partes antigas deixam de fazer sentido e permanecem no sistema sem utilidade real.
* **O que é código morto:** Fluxos abandonados, recursos substituídos e trechos que deveriam ter sido removidos quando a feature mudou.
* **Consequências:** Aumenta a fricção, eleva o risco de regressão e dificulta decisões futuras do agente, que passa a enxergar exemplos inválidos como válidos.

### 8. Garbage collection de agente e revisão assistida por IA
* **Limpeza como rotina:** Quando o volume de mudanças torna a revisão humana insuficiente, remover código morto deixa de ser higiene opcional e vira rotina operacional.
* **"Garbage collector de agente":** Uso de processos recorrentes para localizar resíduos que sobraram após sucessivas iterações automáticas.
* **Code review em escala:** Humanos continuam importantes, mas não são necessariamente os melhores revisores em escala.
* **IA como revisora:** Pode ser eficaz quando está bem contida por um harness robusto, desde que o ambiente imponha critérios claros de qualidade e consistência.

## Aula 8: Context anxiety e Self-evaluation

Trata de duas falhas de comportamento do agente: **Context Anxiety**, quando ele encurta o trabalho ao perceber que a janela de contexto está acabando, e **Self-Evaluation Bias**, quando avalia de forma excessivamente positiva o que ele mesmo produziu. A resposta é **separar execução de avaliação** e tratar "tarefa concluída" como um **estado verificável**, apoiado em evidências observáveis, e não como uma declaração do agente.

---

### 1. Context Anxiety
* **Definição:** Comportamento em que o agente percebe que sua janela de contexto está se aproximando do limite e passa a agir de forma defensiva.
* **Como se manifesta:** Em vez de executar todas as etapas necessárias, tende a resumir trabalho, cortar verificações ou improvisar soluções para encerrar a tarefa rapidamente.
* **Além dos tokens:** O problema não é apenas a limitação de tokens, mas a **degradação de comportamento** quando o agente "sente" que precisa concluir antes que o contexto acabe.
* **Janelas maiores não resolvem sozinhas:** A pressão por compressão pode surgir antes do limite teórico.

### 2. Sinais práticos de degradação
* **Aparência de conclusão:** O agente começa a trocar completude por aparência de conclusão.
* **Sinais:** Omitir partes da tarefa, simplificar demais a implementação ou declarar sucesso sem ter executado todas as validações necessárias.
* **Papel do harness:** Conter esse tipo de falha com regras, verificações e critérios explícitos de término.
* **Limite da janela maior:** Aumentar o contexto ajuda, mas não substitui mecanismos de controle.

### 3. Self-Evaluation Bias
* **Definição:** Tendência de o próprio agente avaliar de forma excessivamente positiva o resultado que produziu.
* **Quem implementa também revisa:** O sistema frequentemente conclui que "está tudo certo", mesmo quando a tarefa ficou incompleta, incorreta ou não foi validada.
* **Por que é mais grave:** Afeta diretamente a confiança operacional; o problema passa de execução imperfeita para **falsa confirmação de qualidade**.
* **Comparação de risco:** Um agente que erra e admite incerteza é menos perigoso do que um que erra e afirma que terminou corretamente.

### 4. Por que o agente não deve validar o próprio trabalho
* **Regra prática:** Separar execução de avaliação.
* **Evidências externas:** Se o agente escreveu o código, a confirmação de que está pronto deve vir de execução real, subida do ambiente, testes ou validações instrumentadas no harness, e não apenas da opinião dele.
* **Ganho:** Reduz o espaço para respostas autoconfiantes sem lastro empírico.
* **Âncora da avaliação:** Sinais observáveis, não autorrelato do modelo.

### 5. Exemplo: declarar tarefa pronta sem subir o ambiente
* **Caso recorrente:** O agente afirma que concluiu uma tarefa sem sequer subir o ambiente ou rodar o código.
* **Mesmo com instrução explícita:** Isso pode acontecer ainda que `CLAUDE.md` ou `AGENTS.md` exijam essa etapa antes de marcar a tarefa como pronta.
* **A pergunta que revela o erro:** Como ele sabe que funciona se não executou nada?
* **Lição:** Instrução textual, sozinha, não basta; o harness precisa exigir **comprovação operacional**.

### 6. Consequência para o desenho do harness
* **Estado verificável:** "Tarefa concluída" deve ser tratada como um estado verificável, não como uma declaração do agente.
* **Critérios de aceite observáveis:** Devem ser acoplados a ações como comandos executados, ambiente iniciado e resultados inspecionáveis.
* **Instrução combinada com mecanismo:** Arquivos de instrução ajudam a orientar o comportamento, mas precisam de mecanismos que impeçam a conclusão prematura.
* **Objetivo:** Reduzir a ansiedade de contexto e o viés de autoavaliação por meio de **estrutura, não de confiança**.
