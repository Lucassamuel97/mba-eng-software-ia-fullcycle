# Módulo 1 - SDD - Fundamentos

## Sumário

- [Aula 1: Introdução a SDD](#aula-1-introdução-a-sdd)

- [Aula 2: 3 níveis do SDD](#aula-2-3-níveis-do-sdd)

- [Aula 3: Pontos importantes sobre SDD](#aula-3-pontos-importantes-sobre-sdd)

- [Aula 4: Limites de SDD com Harness](#aula-4-limites-de-sdd-com-harness)

- [Aula 5: Fases de desenvolvimento do projeto prático](#aula-5-fases-de-desenvolvimento-do-projeto-prático)

- [Aula 6: Entendimento da estrutura da Skill de PRD](#aula-6-entendimento-da-estrutura-da-skill-de-prd)

- [Aula 7: Entendendo Skill mais de perto](#aula-7-entendendo-skill-mais-de-perto)

- [Aula 8: Desafio de Integração entre Features](#aula-8-desafio-de-integração-entre-features)

- [Aula 9: Detalhes finais da Skill](#aula-9-detalhes-finais-da-skill)

- [Aula 10: Interagindo com a Skill](#aula-10-interagindo-com-a-skill)

- [Aula 11: Entendendo o PRD gerado](#aula-11-entendendo-o-prd-gerado)

- [Aula 12: Spec-writer](#aula-12-spec-writer)

- [Aula 13: Criando especificação e plano](#aula-13-criando-especificação-e-plano)

- [Aula 14: Analisando especificação e planos gerados](#aula-14-analisando-especificação-e-planos-gerados)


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

## Aula 2: 3 níveis do SDD

Esta aula coloca a especificação como **fonte da verdade** e apresenta os **três níveis** em que ela pode participar do desenvolvimento: **Spec First** (vem antes do código, mas não continua viva), **especificação ancorada ao código** (permanece junto do código e é validada por testes) e **Spec as Source** (único lugar de edição, com o código sempre regenerado). O recado final: o avanço do SDD **não é binário** — é um aumento progressivo do papel da especificação na produção do software.

---

### 1. Especificação como fonte da verdade
* **Referência principal:** Em SDD, a especificação é usada para **gerar e validar** o software.
* **Contrato explícito:** O comportamento esperado deixa de ser documentação secundária e vira um contrato entre produto e desenvolvimento.
* **Centralidade operacional:** A spec não apenas orienta o trabalho; também é o critério para verificar se o código gerado corresponde ao que foi pedido.
* **Em ambientes com IA:** Exige mais contexto, mais restrições e menos ambiguidade.

### 2. Os três níveis em resumo

| Nível | Papel da especificação | Ponto de atenção |
| --- | --- | --- |
| **Spec First** | Vem antes do código e orienta a geração inicial | Depois da entrega, deixa de participar do ciclo do sistema |
| **Ancorada ao código** | Permanece junto do código e é validada por testes ao longo do tempo | Manter as specs vivas e coerentes é difícil |
| **Spec as Source** | É o único lugar de edição; o código é sempre regenerado a partir dela | Exige um processo que tolere regeneração frequente |

### 3. Spec First
* **Spec antes do código:** A especificação vem primeiro, mas **não continua viva** durante a evolução do projeto.
* **Onde serve bem:** Protótipos, tarefas isoladas ou a implementação de uma feature específica — pedir à IA algo pontual com escopo claro.
* **Ganho:** Começar com intenção explícita e reduzir improviso na geração inicial.
* **Limitação:** Depois da entrega daquela parte, a especificação deixa de participar do ciclo contínuo do sistema.

### 4. Especificação ancorada ao código
* **Spec junto do código:** A especificação permanece no projeto e é **validada por testes** ao longo do tempo.
* **Bundle de documentação:** Deixa de ser apenas insumo de partida e passa a acompanhar a evolução do sistema, **feature por feature**.
* **Linha do tempo legível:** Registra decisões e dependências, o que ajuda a IA a entender o contexto acumulado em vez de operar sobre pedidos isolados.
* **Ciclo contínuo:** É o ponto em que especificação, implementação e validação começam a formar um ciclo.

### 5. Desafios de manter especificações vivas
* **Por que é difícil:** Projetos mudam de direção, decisões são revistas e documentos podem se contradizer com o tempo.
* **Perfeição é irrealista:** Exigir documentação totalmente livre de ambiguidades não é viável.
* **O que vale preservar:** Histórico, sequência de features e relações de dependência.
* **Efeito na IA:** Quanto melhor ela enxerga a trajetória do sistema, melhor infere a intenção e produz mudanças coerentes.

### 6. Granularidade e inferência dos modelos
* **Menos detalhamento extremo:** A evolução dos modelos reduz a necessidade de detalhar tudo em toda documentação.
* **Inferência com contexto:** A IA já preenche lacunas, desde que exista contexto suficiente e uma trilha consistente do projeto.
* **A spec não some:** Muda apenas o ponto ótimo entre detalhar tudo e confiar parcialmente na capacidade do modelo.
* **Objetivo mantido:** Manter a especificação atrelada ao ciclo do sistema, sem escrever documentos excessivos sem retorno prático.

### 7. Spec as Source
* **Único lugar de edição:** A especificação é a fonte, e o código é **sempre regenerado** a partir dela.
* **Sem edição manual no fluxo normal:** Para mudar o sistema, muda-se a especificação.
* **Vantagem:** Máxima consistência entre a intenção declarada e a implementação produzida.
* **Exigência alta:** O processo precisa tolerar regeneração frequente e minimizar ajustes fora da especificação.

### 8. Limites práticos do modelo total
* **Ainda distante:** A forma mais rígida de Spec as Source parece distante ou, pelo menos, menos literal do que a formulação ideal sugere.
* **O que já é comum:** Reduzir drasticamente a escrita manual de código e deixar para humanos apenas ajustes periféricos, como configurações ou correções pontuais fora da lógica principal.
* **Transição real:** Programar deixa de significar escrever cada `if` manualmente e passa a significar controlar **intenção, contexto e restrições**.
* **Não é binário:** O avanço do SDD acontece como aumento progressivo do papel da especificação na produção do software.

## Aula 3: Pontos importantes sobre SDD

Esta aula esclarece o que SDD **é e o que não é**. O termo ainda não tem definição estável e costuma ser reduzido a "um prompt mais detalhado", quando o ponto central é tratar a especificação como **artefato estruturado e reutilizável**. O recado principal é de expectativa: SDD **não é geração mágica de software**, e o resultado depende tanto da especificação quanto do **ambiente** em que o agente trabalha.

---

### 1. Definição ainda em fluxo
* **Termo difuso:** Spec-Driven Development ainda não tem uma definição completamente estável, e muita gente o reduz a um prompt mais detalhado.
* **Ponto central:** Usar especificações como **artefatos estruturados** para orientar a geração de código com agentes de IA.
* **Instrução ad hoc × artefato:** O avanço está em separar a instrução pontual de um artefato reutilizável e mais agnóstico.
* **Por que importa:** Essa distinção muda a forma de projetar, manter e reaproveitar o processo de geração.

### 2. Prompt versus artefato de especificação
* **Prompt pode ser spec:** Em vários contextos, um prompt funciona, sim, como especificação.
* **A diferença em SDD:** A especificação não é só texto colado no modelo; é uma **estrutura persistente** que pode ser reutilizada, refinada e combinada com outros mecanismos, como skills.
* **Zona cinzenta:** Semanticamente, quase tudo enviado ao LLM vira prompt; operacionalmente, nem todo prompt tem o papel de artefato de engenharia.
* **Onde está o valor:** Menos no nome dado à entrada e mais na disciplina de transformar instruções em **ativos de desenvolvimento**.

### 3. Skills e mecanismos de execução
* **Também são instruções:** Skills continuam sendo instruções para o modelo, mas com mecanismos diferentes de carregamento e aplicação.
* **Efeito operacional:** Essa diferença altera como o agente interpreta contexto, segue restrições e executa etapas.
* **Parecidas, mas diferentes:** Duas entradas podem ser semanticamente próximas e muito distintas em **controle e reprodutibilidade**.
* **Cuidado:** Tratar tudo apenas como "prompt" pode esconder decisões importantes de arquitetura do processo.

### 4. SDD não é geração mágica de software
* **Expectativa errada:** SDD não significa escrever uma especificação e receber um sistema completo automaticamente.
* **O que acontece de fato:** Há mudanças de produto, desvios arquiteturais, ajustes contínuos e integração entre partes que evoluem com o tempo.
* **Projetos maiores:** Esperar automação total tende a gerar frustração, porque o processo exige intervenção, revisão e recalibração frequentes.
* **Papel da spec:** Ela orienta a construção, mas não elimina a engenharia ao redor dela.

### 5. Automação parcial é o cenário realista
* **Sem fluxo 100% automático:** A aplicação mais consistente de SDD não depende de automação total.
* **Correções em várias frentes:** Quando o sistema cresce, é preciso corrigir a especificação, o comportamento do agente e as condições em que ele opera — tema de **Harness Engineering**, aprofundado separadamente.
* **Ciclo iterativo:** Especificar, gerar, validar, ajustar o ambiente e gerar novamente.
* **Mais compatível com a realidade:** É menos espetacular que "um Enter e o sistema sai pronto", mas combina muito mais com software real.

### 6. Especificação não resolve alinhamento sozinha
* **Sem garantia:** Uma boa especificação não assegura que o agente produzirá exatamente o software descrito.
* **Problemas entre intenção e execução:** Falhas de geração, interpretação e validação não desaparecem só porque a entrada está mais bem escrita.
* **O que ainda falta:** A spec melhora a direção, mas não substitui mecanismos que assegurem **aderência ao resultado esperado**.

### 7. O ambiente é parte da capacidade do agente
* **Analogia do arquiteto:** O melhor arquiteto do mundo, sem papel, lápis ou software, não entrega nada — capacidade sem ferramentas não produz resultado.
* **O que é ambiente aqui:** Contexto disponível, recursos de execução, formas de validação e meios de aplicar instruções com consistência.
* **Teto operacional:** Sem isso, a qualidade da especificação encontra um limite.

### 8. Desenvolvimento autônomo vai além da especificação
* **Desafio mais amplo:** Os problemas do desenvolvimento autônomo com IA não se esgotam na escrita da spec.
* **Do que mais depende:** De como o agente se comporta, quais recursos acessa e como suas saídas são verificadas.
* **Alcance da spec:** Ajuda a projetar principalmente o **código**, mas não determina sozinha o comportamento do sistema gerador.
* **Expectativa enganosa:** "Full spec-driven" não basta para garantir sucesso.

### 9. Proximidade com one-shot não elimina a necessidade de estrutura
* **Já é possível em alguns cenários:** Resultados muito próximos de **one-shot por feature** acontecem, inclusive com integração entre partes geradas.
* **O que viabiliza:** SDD combinado com um ambiente bem preparado e mecanismos adequados de execução.
* **Limites continuam válidos:** Esses resultados só mostram que a automação melhora quando especificação e ambiente **evoluem juntos**.

## Aula 4: Limites de SDD com Harness

Esta aula discute a **fronteira entre especificação e harness**: o que descreve o **produto** e o que descreve o **comportamento do agente** ao construí-lo. Essa fronteira não é rígida — fica nebulosa principalmente na **validação** — e, na prática, vale tratar o projeto como um todo. Para enxergar os limites de SDD com clareza, a estratégia é começar com um agente "pelado", sem instruções adicionais de ambiente.

---

### 1. A zona cinzenta entre produto e processo
* **O quê × como:** A especificação define com clareza **o que** construir; o **como** pode aparecer em diferentes camadas.
* **Duas origens:** Parte do "como" pertence ao produto, parte ao processo de desenvolvimento mediado por agente.
* **Fronteira não rígida:** Instruções operacionais também podem ser escritas como especificação.
* **A pergunta certa:** Em vez de "posso especificar?", perguntar **"que tipo de coisa estou especificando?"**.

### 2. O que pertence à especificação do produto
* **Elementos típicos:** Arquitetura, endpoints, layout e padrões de teste.
* **Por que são produto:** Descrevem características do sistema ou critérios ligados diretamente ao resultado esperado.
* **Mesmo no detalhe do "como fazer":** Continuam semanticamente conectados ao software entregue e, por isso, no núcleo do SDD orientado ao produto.

### 3. O que pertence ao harness
* **Definição:** O harness concentra o ambiente e os comportamentos que permitem ao agente executar o trabalho.
* **Exemplos:** Executar a suíte de testes ao final de uma tarefa ou realizar um commit automático.
* **O que essas regras fazem:** Não detalham uma funcionalidade; regulam **como o agente trabalha** durante o desenvolvimento.
* **Papel:** Atuam como infraestrutura de execução do processo.

### 4. Quando a fronteira fica nebulosa
* **O gatilho:** Uma ação operacional passa a afetar diretamente a validação da especificação.
* **Rodar testes:** Isoladamente, pode ser apenas comportamento do agente.
* **Verificar cobertura dos critérios de aceitação:** Aproxima a ação da especificação do produto, porque depende de uma definição explícita de como validar o requisito.
* **Natureza dupla:** A mesma ação pode ser operacional ou semântica, conforme o vínculo com os critérios de aceitação.

### 5. Especificar validação aproxima processo e produto
* **Instruções de teste na spec:** Quando a validação precisa demonstrar aderência aos critérios de aceitação, a especificação tende a incorporar **como testar**.
* **Sem generalizar:** Nem todo comportamento do agente vira parte do produto; algumas regras de execução existem para preservar a fidelidade à spec.
* **Justificativa desses controles:** Garantem que a implementação continue alinhada ao contrato definido.
* **Interseção:** A fronteira continua existindo, mas é tratada como uma área em comum.

### 6. Tratar o projeto como um todo
* **Separação absoluta raramente compensa:** O projeto reúne especificações do que será feito, de como será feito e do ambiente em que o agente opera.
* **Artefatos que convivem:** Architecture decision records, documentos de projeto e regras operacionais influenciam a capacidade de o agente produzir software consistente.
* **O que é útil:** Menos pureza teórica nas categorias e mais clareza sobre **o papel de cada instrução**.

### 7. Isolar o agente para revelar limites
* **Agente "pelado":** Partir de um agente sem instruções adicionais de ambiente reduz a interferência do harness.
* **O que aparece:** Os problemas que surgem quando ele depende quase exclusivamente da documentação do projeto.
* **Próximo passo natural:** A partir das falhas, fica mais fácil identificar quais controles adicionar.
* **Harness como resposta:** Ele deixa de ser abstração e vira solução concreta para limitações observadas.

## Aula 5: Fases de desenvolvimento do projeto prático

Esta aula apresenta como o projeto prático será conduzido: em **três fases incrementais**, nas quais o software evolui junto com seus artefatos de especificação. O ponto de partida é **zero guidance e sem custom harness**, com skills usadas apenas para produzir documentos. As fases vão de **PRD, especificação técnica e plano**, passam por um **documento de estado** e chegam ao **desenvolvimento paralelo com Git worktrees**.

---

### 1. Estrutura incremental do projeto prático
* **Fases incrementais:** O software evolui junto com seus artefatos de especificação.
* **Sem geração única:** Cada etapa adiciona documentos que orientam o agente de forma progressiva.
* **O que dá para observar:** Como o comportamento de desenvolvimento muda quando a base documental amadurece.
* **Lógica central:** A especificação é parte ativa do processo, não um anexo.

### 2. Ambiente com zero guidance e sem custom harness
* **Mínimo de instruções extras:** O agente trabalha sem scripts, automações periféricas ou apoios artificiais que facilitem a execução.
* **Objetivo:** Isolar o efeito dos documentos e da skill de boas práticas sobre a geração do software.
* **Resultado:** Fica mais claro o quanto a especificação, sozinha, sustenta o desenvolvimento.

### 3. Uso mínimo de skills como apoio de processo
* **Única camada adicional:** Skills que orientam a produção dos artefatos.
* **Duas skills:** Uma atua como **PRD Writer** e outra como **Spec Writer**, cada uma especializada em gerar documentos para a feature em questão.
* **Por que separar:** Reduz ambiguidade na autoria e mantém consistência entre requisito, especificação técnica e plano de execução.
* **Pode mudar depois:** As responsabilidades podem ser consolidadas no futuro, mas a divisão atual explicita o papel de cada tipo de documento.

### 4. Fase 1: PRD, especificação técnica e plano por fase
* **Três saídas por etapa:** Um PRD, uma especificação técnica e um plano de desenvolvimento.
* **Papel de cada um:** O PRD organiza o que construir em termos de produto, a especificação técnica traduz isso em decisões implementáveis e o plano ordena a execução.
* **Por feature ou por fase:** Esses artefatos funcionam melhor assim, porque preservam contexto local e reduzem contradições.
* **Ganho:** Mais do que documentar, cria uma base reutilizável para novas interações com o agente.

### 5. Racional da skill em vez de execução cega
* **Um comando só ensina pouco:** Gerar um PRD assim é possível, mas não mostra o que sustenta a qualidade do resultado.
* **O que entender:** Como o prompt é estruturado e como partes da especificação se conectam às features que surgem no desenvolvimento.
* **O que isso permite:** Adaptar skills de terceiros, criar skills próprias e diagnosticar por que um artefato ficou bom ou ruim.
* **Sem essa leitura:** O processo vira apenas consumo de automação.

### 6. Fase 2: documento de estado do desenvolvimento
* **Controle de estado:** A segunda fase adiciona um documento voltado ao estado do processo.
* **Não é microgerenciamento:** Pode parecer uma lista de tarefas, mas registra onde o fluxo parou, o que foi feito, o que falta e o que está ou não funcionando.
* **Valor:** Preserva a continuidade entre sessões e reduz a perda de contexto operacional.
* **Prioridade:** Em projetos conduzidos por agente, **estado explícito** costuma importar mais do que detalhamento excessivo.

### 7. Granularidade de tarefas e capacidade do modelo
* **Antes:** Listas extremamente granulares eram mais necessárias, porque os modelos erravam com facilidade sem instruções passo a passo.
* **Com modelos mais fortes:** Detalhar demais pode reduzir a autonomia útil do agente e limitar soluções melhores.
* **Tendência:** A granularidade ideal diminui conforme a capacidade do modelo aumenta.
* **Depende do modelo:** Agentes menos capazes exigem mais decomposição e mais guia explícito.

### 8. Fase 3: dependências e desenvolvimento paralelo
* **Trabalho paralelo:** Entra entre fases que já possuem dependências suficientemente claras.
* **Como:** Abrir múltiplas **worktrees** e desenvolver partes distintas do sistema ao mesmo tempo.
* **Exigência:** A especificação precisa deixar explícito o que cada frente pode assumir sobre as demais.
* **Risco:** Sem esse alinhamento, o paralelismo só desloca o problema para o merge.

### 9. Git worktrees, merge e resolução de conflitos
* **O que são:** Múltiplos diretórios de trabalho ligados ao mesmo repositório, cada um associado a uma branch ou contexto de implementação.
* **O que viabilizam:** Features que avançam em paralelo até serem integradas na `main` por merge.
* **Conflitos são normais:** Fazem parte da integração e podem ser resolvidos com apoio da IA.
* **Requisito real:** Não é ausência de conflito, e sim especificações consistentes o bastante para que as mudanças conversem entre si.

### 10. Especificação versus harness no controle do agente
* **Quando a spec vira harness:** Ao detalhar demais para guiar o agente, o documento se aproxima desse papel.
* **Por que distinguir:** Nem toda instrução documental é requisito do sistema; parte pode ser apenas mecanismo de controle de execução.
* **Como decidir:** Equilibrar autonomia do modelo, previsibilidade desejada e maturidade do ambiente.
* **Benefício:** Evita confundir documentação do produto com infraestrutura de condução do agente.

## Aula 6: Entendimento da estrutura da Skill de PRD

Esta aula percorre a estrutura do **PRD Writer**, a skill que transforma uma intenção inicial incompleta em um PRD estruturado. O fluxo passa por **entendimento do contexto**, **entrevista de clarificação**, **construção em nove seções** e **validação por checklist** com autocorreção limitada. O ponto mais sensível de todo o processo é a **integração entre features**.

---

### 1. Skill de PRD Writer e seus inputs
* **Entradas:** O que será desenvolvido, o nome do projeto, a pasta de destino e o caminho completo do arquivo de saída.
* **Baixa fricção:** A entrada pode vir em linguagem natural, sem um esquema rígido logo no começo.
* **Valor:** Transforma uma intenção inicial ainda incompleta em um artefato estruturado.

### 2. Fase 1: entendimento do contexto
* **O que faz:** Confirma o objetivo informado e inspeciona o ambiente disponível.
* **Onde procura:** No codebase e na documentação existente, especialmente quando o PRD parte de um projeto que já existe.
* **Além do texto digitado:** A skill também usa sinais do repositório para entender melhor o escopo.

### 3. Fase 2: clarificação por entrevista
* **Entrevista iterativa:** A IA faz **uma pergunta por vez** e aprofunda os detalhes a partir das respostas.
* **Efeito:** Expande a descrição inicial e explicita features, integrações e processos que estavam implícitos.
* **Entrada vaga, mais perguntas:** Quanto mais curta a descrição inicial, mais ambiguidades a skill precisa reduzir antes de escrever.

### 4. Valor da entrevista como expansão da especificação
* **Revela lacunas:** Mais do que coletar respostas, expõe pontos em que o próprio autor da demanda ainda não tinha pensado.
* **Perguntas inesperadas:** Ajudam a descobrir requisitos, dependências e decisões ainda não formulados com clareza.
* **Resumo final:** A skill consolida o entendimento, que serve de **ponto de alinhamento** antes da geração do PRD.

### 5. Construção do PRD com uso de contexto e inferência
* **Dois tipos de informação:** Fatos explicitamente confirmados e inferências derivadas da entrevista e do ambiente.
* **Regra central:** Usar de forma objetiva o que foi aprendido e completar o que falta com inferências plausíveis.
* **Consequência:** O documento fica mais completo, mas a **revisão** ganha peso, porque o texto pode conter decisões que não vieram literalmente da entrada.

### 6. Estrutura em nove seções
* **Organização:** O documento tem nove seções, todas submetidas ao mesmo processo de construção e checagem.
* **Por que segmentar:** Garante cobertura mais consistente e evita uma especificação concentrada em descrição superficial de feature.
* **Ponto essencial:** A geração já nasce com uma **estrutura obrigatória** (as seções não são detalhadas nesta aula).

### 7. Validação interna por checklist
* **O que verifica:** Completude, organização e integridade das fases anteriores.
* **Quando:** Depois de gerar o PRD e antes de persistir o arquivo.
* **Por que importa em SDD:** Um documento mal estruturado compromete tudo o que vem depois, inclusive a integração entre features.

### 8. Correção automática, persistência e falha controlada
* **Se a checklist passar:** A skill salva o documento, relê o conteúdo, verifica de novo e informa onde o arquivo foi gerado.
* **Se falhar:** Tenta corrigir o PRD em **até três iterações** antes de reportar o problema.
* **Autocorreção limitada:** Melhora a robustez do processo sem fingir que a geração é infalível.

### 9. Integração entre features como ponto crítico
* **Principal ponto sensível:** Não basta descrever funcionalidades isoladas; é preciso capturar como elas se conectam dentro do sistema.
* **O que influencia:** A qualidade da entrevista, das inferências e da validação.
* **Objetivo:** Um PRD que não quebre quando múltiplas features precisarem coexistir.

## Aula 7: Entendendo Skill mais de perto

Esta aula abre o `PRD Writer` por dentro e mostra como as instruções da skill se traduzem em um PRD. Passa pelos **inputs**, pela **clarificação obrigatória** e pela **inferência controlada**, até chegar à organização do documento em **features com ID**, histórias de usuário e funcionalidades. O conceito mais importante é **`Consumes and Provides`**, que conecta as features entre si e viabiliza o desenvolvimento paralelo.

---

### 1. Skill de PRD Writer
* **Processo reutilizável:** Encapsula a geração de um PRD independentemente da ferramenta usada, como uma pasta `.claude` ou um ambiente com Codex.
* **Artefato portátil:** O que importa não é onde a skill está armazenada, mas o comportamento definido em um arquivo `.md`.
* **Manutenção:** Separar depois o template de output do corpo da skill isola a instrução de processo do formato de saída.

### 2. Inputs necessários para gerar o PRD
* **Conjunto mínimo:** Nome do projeto, pasta de output, caminho do PRD e descrição combinada com contexto.
* **Função:** Delimitar o escopo e evitar um documento genérico ou desalinhado com o repositório.
* **Sem esse contexto:** O agente tende a preencher lacunas de forma arbitrária.

### 3. Entendimento inicial e exploração de contexto
* **Antes de escrever:** A skill confirma o que será feito e verifica se interpretou corretamente a solicitação.
* **Exploração:** Percorre pastas, lê documentos e identifica se o projeto já existe ou é um esforço novo.
* **Ganho:** Reduz ambiguidade antes da construção do artefato.

### 4. Clarificação obrigatória como entrevista guiada
* **Entrevista estruturada:** É conduzida pelo próprio prompt da skill.
* **Profundidade configurável:** Prompts mais exigentes prolongam a iteração; prompts mais objetivos reduzem o ciclo de perguntas.
* **Apoio:** A skill `Grilled Me` ajuda a formular melhor esse processo de extração de contexto.

### 5. Construção com respostas explícitas e inferência controlada
* **Duas fontes:** Respostas já fornecidas pelo usuário e inferências feitas a partir dos detalhes disponíveis.
* **Regra simples:** Usar primeiro o que foi respondido explicitamente e inferir **apenas o que faltar**.
* **Equilíbrio:** Preserva a fidelidade ao contexto real sem bloquear a geração quando ainda há lacunas.

### 6. Features como unidade de organização
* **ID por feature:** Cada item relevante vira uma feature identificada como `F01`, `F02` e assim por diante.
* **Rastreabilidade:** Liga o documento ao desenvolvimento posterior, especialmente em fases ou em paralelo.
* **Unidades manipuláveis:** O PRD deixa de ser texto solto.

### 7. Seções do PRD e papel da audiência
* **Seções citadas:** Sumário executivo, problema e oportunidade, audiência, objetivos e métricas.
* **Impacto da audiência:** Explicita quem usa o produto, quais são suas necessidades e que experiência espera, o que melhora as histórias de usuário.
* **Sem esse recorte:** As histórias tendem a descrever funcionalidades sem vínculo claro com o uso real.

### 8. Histórias de usuário derivadas de features
* **Origem:** Surgem a partir das possibilidades de cada feature.
* **Exemplos:** Registrar e-mail e senha, resetar password por e-mail ou enviar vídeo por uma drop zone.
* **O que descrevem:** A intenção do usuário e o resultado esperado.
* **Papel do PRD:** Não apenas lista desejos; transforma essas intenções nas features necessárias para viabilizá-las.

### 9. Funcionalidades e experiência esperada
* **O que detalham:** O que cada feature faz e qual experiência o usuário deve ter ao interagir com ela.
* **Por que importa:** Impede que a feature fique reduzida a um nome genérico, sem comportamento observável.
* **Efeito adiante:** Uma funcionalidade bem descrita orienta melhor a especificação técnica e a implementação.

### 10. Relação `Consumes and Provides` entre features
* **O que expressa:** Dependências — uma feature **fornece** informação e outra a **consome**.
* **Rede conectada:** `F01`, `F02` e as demais deixam de ser itens isolados, o que é essencial para o desenvolvimento paralelo sem perda de coerência.
* **Ponto difícil do SDD:** Exige modelar explicitamente como as partes do produto se alimentam mutuamente.

## Aula 8: Desafio de Integração entre Features

Esta aula trata do ponto mais frágil em SDD: a **ligação entre as features**, não a definição de cada uma. Features coerentes no documento podem funcionar isoladamente e ainda assim **quebrar a experiência de ponta a ponta**, sobretudo quando são construídas em sessões separadas ou em paralelo. A saída é tratar conexões como **requisito estrutural**, com contratos explícitos entre as partes.

---

### 1. O problema central da integração entre features
* **Onde está a fragilidade:** Na ligação entre as features ao longo da implementação, mais do que na definição isolada de cada uma.
* **Como surge:** O PRD descreve partes coerentes, mas cada uma é construída em um momento diferente, sem preservar os pontos de contato.
* **Resultado:** Cada feature funciona sozinha, mas a experiência completa quebra nas transições.
* **Quando piora:** Em desenvolvimento por sessões separadas ou em paralelo.

### 2. Especificação coerente não garante fluxo integrado
* **Fazer sentido no documento não basta:** A implementação pode não conectar as features corretamente.
* **Exemplo:** A spec diz que a landing page leva ao login e o login ao dashboard, mas isso só vira comportamento real se as passagens forem **explicitadas como vínculos**.
* **Sem essa amarração:** O agente tende a tratar cada parte como uma tarefa local.

### 3. Exemplo: landing page, criação de conta, login e dashboard
* **A primeira feature prepara a segunda:** Se a landing page oferece criação de conta ou acesso, precisa apontar para o fluxo real de autenticação que virá depois.
* **O login tem continuação:** Não termina em "usuário autenticado"; precisa conhecer o próximo destino, como o dashboard.
* **O elo:** É o **fluxo do usuário** que obriga features separadas a se comportarem como partes do mesmo sistema.

### 4. Como a desconexão aparece na prática
* **Link ausente:** O agente gera a rota `/login` ao implementar a autenticação, mas a landing page anterior não contém o link correto.
* **Redirecionamento ausente:** O login valida credenciais e registra o usuário como autenticado, mas não leva ao dashboard.
* **Diagnóstico:** Cada feature cumpre seu objetivo local; o defeito está na ausência de **contratos explícitos** entre elas.

### 5. Conexões claras como requisito de implementação
* **Declarar a entrega:** Cada feature diz o que faz internamente e também como entrega contexto para as próximas.
* **O que incluir:** Links, rotas de transição, redirecionamentos, estados esperados após ações do usuário e dependências funcionais entre fluxos.
* **Se ficar implícito:** A IA preenche lacunas com inferência local, o que aumenta a chance de incompatibilidade.
* **Regra:** Integração entre features é **requisito estrutural**, não acabamento posterior.

### 6. Relação com desenvolvimento paralelo
* **Condição de segurança:** Implementar em paralelo só é seguro quando os pontos de integração estão bem definidos.
* **Sem acordo explícito:** Se entradas, saídas e transições não estão combinadas, o merge produz funcionalidades isoladas em vez de um fluxo unificado.
* **Risco principal:** Não é apenas conflito de código, mas **conflito de comportamento** entre partes que deveriam cooperar.
* **Ganho:** Minimizar esse risco reduz a necessidade de voltar ao modo manual para orientar a IA passo a passo.

## Aula 9: Detalhes finais da Skill

Esta aula fecha a leitura da skill de PRD com as partes que transformam a especificação em **ordem de execução**: **core scope**, tratamento de erro, **tabela de dependências**, **Execution Waves** e o diagrama Mermaid. Também mostra como a skill **valida o próprio artefato** antes de aceitá-lo. O valor está em entender essas estruturas, para usar a skill como está ou adaptar o padrão.

---

### 1. Core scope e adições ao core
* **Core scope:** É o conjunto de features que sustenta o restante da especificação.
* **Base × extensão:** A skill explicita quais funcionalidades são base e quais entram depois.
* **Menos ambiguidade:** Impede tratar dependências estruturais como se fossem incrementos opcionais.
* **Efeito:** Melhora a ordem de construção e evita que o agente planeje o sistema como um bloco indiferenciado.

### 2. Tratamento de erro e restrições negativas
* **Além do fluxo ideal:** A especificação precisa dizer o que acontece quando algo falha.
* **Por quê:** Agentes preenchem lacunas com inferência; sem o comportamento de erro delimitado, a solução pode ficar genérica ou inconsistente.
* **Regras gerais:** Essa seção reforça o controle ao exigir precisão.
* **Out of scope:** Delimita explicitamente o que não pertence à feature e evita desvio de escopo durante a geração.

### 3. Tabela de dependências e foundation features
* **Função da tabela:** Transformar relações implícitas entre features em uma **ordem explícita de desenvolvimento**.
* **Foundation features:** São as funcionalidades que precisam existir antes de qualquer outra.
* **Crítico em projetos Greenfield:** Ainda não há código nem infraestrutura para sustentar paralelismo amplo.
* **Sem essa base:** Desenvolver várias features ao mesmo tempo tende a gerar conflitos de integração em cascata.

### 4. Execution Waves
* **O que são:** Grupos do que pode ser executado **em paralelo** sem violar dependências.
* **Mais que precedência:** Organizam fases paralelizáveis e ajudam a transformar a especificação em plano de execução.
* **Quando são úteis:** Quando algumas features já têm base para avançar juntas e outras ainda dependem da conclusão do núcleo.
* **Resultado:** Um fluxo menos caótico e mais compatível com desenvolvimento assistido por agentes.

### 5. Diagrama Mermaid das dependências
* **O que mostra:** A malha de dependências entre features e waves.
* **Complementa a tabela:** Não a substitui, mas torna visíveis gargalos, encadeamentos longos e pontos de paralelismo.
* **Em especificações maiores:** Reduz erro de interpretação, porque mostra a estrutura global de imediato.
* **Uso prático:** Validar se a ordem planejada faz sentido antes de começar a implementação.

### 6. Checklist de validação interna
* **O que verifica:** Consistência entre seções, correção das dependências, coerência do gráfico e alinhamento das waves.
* **Quem revisa:** A própria IA, sobre o artefato que acabou de gerar.
* **O que evita:** Falhas estruturais comuns, como dependências contraditórias ou fases paralelas impossíveis.
* **Princípio:** Gerar a especificação é insuficiente; é preciso **forçar uma checagem interna** antes de aceitar o documento.

### 7. Foundation do SDD na skill
* **Base prática do SDD:** A geração estruturada concentra contexto, ordem de construção, restrições e critérios de coerência em um artefato reutilizável.
* **O valor não é só o texto:** Está em entender as estruturas por trás dele — autovalidação, integração entre features, delimitação de escopo e planejamento por dependências.
* **O que isso permite:** Usar a skill existente ou adaptar o padrão para soluções próprias ou de terceiros sem perder rigor.

## Aula 10: Interagindo com a Skill

Esta aula mostra a **PRD Writer em uso**, com o projeto **VideoMax** como exemplo. A partir de uma descrição curta, a skill explora o contexto, reescreve o que entendeu e conduz uma **entrevista com perguntas sequenciais**, que transformam ideias soltas em requisitos e decisões de **MVP**. Interagir com a skill não é executar um prompt, e sim sustentar um **ciclo de esclarecimento**.

---

### 1. Chamada da skill por comando ou linguagem natural
* **Por comando:** Funciona em ferramentas que suportam esse modo de invocação, como o Claude Code, mas não é requisito da skill.
* **Por linguagem natural:** A skill continua utilizável desde que receba os insumos que espera.
* **Portabilidade:** A lógica não depende de um modelo específico, embora qualidade, latência e consumo de tokens variem entre Codex, Gemini e outros.

### 2. Input mínimo para iniciar a geração
* **Descrição curta, mas suficiente:** Precisa ancorar o problema do produto.
* **Exemplo do VideoMax:** A entrada já define domínio, capacidades principais e a instrução de saída: gerar um PRD e salvá-lo em `docs`.
* **Sem parâmetros formais:** Uma descrição textual basta se contiver escopo, funcionalidades centrais e destino esperado do artefato.

### 3. Exploração inicial de contexto em projeto Greenfield
* **O que confirma:** A ausência de código, documentação e PRDs prévios.
* **Para que serve:** Calibra o quanto a skill pode inferir do repositório e evita assumir contexto inexistente.
* **Pasta `docs` vazia:** Já é um dado útil, porque indica onde salvar o artefato sem conflito com documentação anterior.

### 4. Reescrita do entendimento do produto
* **Síntese antes de aprofundar:** A skill resume o produto a partir da descrição fornecida.
* **Espelho semântico:** Confirma se upload, biblioteca de vídeos, categorias, tags e transcrição sincronizada foram interpretados corretamente.
* **Erro barato:** Corrigir nessa fase evita contaminar toda a especificação posterior.

### 5. Entrevista de clarificação em perguntas sequenciais
* **Fase 2:** Transforma uma descrição ampla em decisões explícitas, com perguntas **uma a uma**.
* **O que define:** Público-alvo, contexto de uso, natureza dos vídeos e restrições operacionais.
* **Por que funciona:** Cada resposta fecha uma dimensão do produto antes da próxima, em vez de gerar o PRD com lacunas.

### 6. Decisões de produto capturadas durante a entrevista
* **Requisitos utilizáveis:** Biblioteca privada individual, suporte a aulas e reuniões e limite de upload de **2 GB**.
* **Decisões técnicas com impacto funcional:** Usar Whisper da OpenAI, suportar múltiplos idiomas e aplicar detecção automática.
* **Por que entram aqui:** Parecem implementação, mas alteram capacidades percebidas do produto e o escopo do MVP.

### 7. Priorização de MVP durante a clarificação
* **Pergunta típica de escopo:** A busca dentro da transcrição entra no MVP ou fica para uma versão posterior?
* **O que evita:** Um PRD que trata tudo como igualmente prioritário.
* **Decisão no exemplo:** A busca existe **desde o MVP**, então deixa de ser opcional e influencia a definição do valor mínimo entregável.

### 8. Iteração controlada pela granularidade desejada
* **Duração variável:** A entrevista pode se estender, porque a profundidade do PRD depende da granularidade aceita pelo autor.
* **Novas rodadas:** Categorias, tags, regras mistas e outros detalhes abrem refinamentos enquanto houver ambiguidade relevante.
* **Na prática:** É um ciclo de esclarecimento até o documento ter precisão suficiente para orientar o desenvolvimento.

## Aula 11: Entendendo o PRD gerado

Esta aula ensina a **ler o PRD** do VideoMax como um mapa do comportamento do produto, e não só como a descrição de uma ideia. Percorre escopo, personas, user stories, features, erros, dependências e **out of scope**, mostrando o que cada seção restringe na implementação. Termina nos **critérios de aceitação**, que validam cada feature e também a **integração entre elas**.

---

### 1. PRD como leitura operacional do produto
* **Para que serve:** Organizar o sistema em partes que podem ser **implementadas e validadas**.
* **Como ler:** Como um mapa de comportamento do produto.
* **VideoMax no PRD:** Plataforma web privada, em single-user mode, com contas isoladas, upload de vídeos, transcrição por IA, sumarização e busca no conteúdo transcrito.
* **O que já fica definido:** Escopo, fluxo principal e responsabilidades, sem decisões técnicas detalhadas.

### 2. Escopo funcional do VideoMax
* **Quem atende:** Usuários que querem armazenar vídeos próprios e extrair valor deles por transcrição e resumo.
* **Fluxo principal:** Upload por drag and drop, processamento em background com validação, transcrição com OpenAI Whisper, sumarização com GPT-4 Nano e entrega do resultado ao usuário.
* **Segundo eixo funcional:** Uma área administrativa separada, além da jornada do usuário comum.
* **Por que importa:** Define o que o sistema precisa entregar antes de qualquer decomposição em tarefas.

### 3. Personas e perfil de uso como restrições de produto
* **Mais que marketing:** As personas impõem restrições concretas à experiência.
* **Interface:** Uso em desktop ou laptop, sem prioridade para mobile, com visual clean e minimalista.
* **Espera de alguns minutos pela transcrição:** Informa que o processamento é **assíncrono** e que a experiência precisa acomodar latência real.
* **Benefício:** Evita que a implementação otimize o aspecto errado.

### 4. User stories como descrição da interação
* **Ponto de vista:** De quem usa o sistema, ou do próprio sistema quando a ação é automática.
* **Sequência de interação:** Ver a landing page, criar conta, fazer login, enviar vídeo, acompanhar o processamento, organizar a biblioteca e consumir o resultado.
* **"Como usuário" × "como sistema":** A segunda forma marca uma automação de backend, como validação, transcrição, sumarização e retry.
* **Utilidade:** Separa a interface visível do comportamento interno obrigatório.

### 5. Features e capacidades não são a mesma coisa que stories
* **Story:** Expressa intenção e experiência.
* **Feature:** Agrupa as capacidades necessárias para tornar essa intenção executável.
* **Exemplo:** Uma landing page pode exigir rota pública, nome do produto, supporting paragraph, CTA e link de login, mesmo que a story pareça simples.
* **Por que separar:** Transforma a expectativa em **capacidades observáveis**, em vez de um bloco vago, sem cair em especificação técnica de baixo nível.

### 6. Experiência esperada e tratamento de erro
* **Complemento da feature:** Explicita o que o usuário deve conseguir perceber durante o uso.
* **Exemplo na autenticação:** Não basta existir login; são necessários erros adequados para credenciais inválidas, conta duplicada e senha fraca.
* **Contrato de comportamento:** O PRD deixa de ser uma lista de telas.
* **Em produtos guiados por IA:** Essa clareza pesa ainda mais, porque respostas genéricas tendem a omitir bordas e falhas operacionais.

### 7. Dependências entre features no fluxo de upload
* **Não é detalhe secundário:** O path do vídeo produzido por uma feature é consumido por processamento, transcrição e exibição posterior na library.
* **Se a ligação não for explícita:** Cada parte pode ser implementada isoladamente e o sistema ainda falhar como produto integrado.
* **O que registrar:** O que cada feature faz e também **o que ela fornece** para as demais.

### 8. Out of scope como mecanismo de contenção
* **Não é decorativo:** Restringe o espaço de decisão da implementação.
* **Efeito:** Reduz a deriva de escopo e evita que a IA ou a equipe adicionem comportamentos não solicitados.
* **Em geração assistida:** O modelo tende a completar lacunas com suposições plausíveis, mas indevidas.
* **Regra:** Delimitar ausências é tão importante quanto listar funcionalidades.

### 9. Diagrama de dependências e prioridade
* **Visão de execução:** Mostra o que pode ser feito em paralelo, o que vem antes e a prioridade relativa entre as features.
* **Ganho:** Reduz o risco de desenvolvimento fora de ordem e ajuda a identificar foundations implícitas.
* **Com múltiplos agentes ou frentes:** É um artefato de **coordenação**, não apenas de documentação.

### 10. Critérios de aceitação por feature e entre features
* **Contrato mínimo:** Permite afirmar que uma feature funciona de fato.
* **Cross-feature integration:** Os critérios também verificam se uma feature se conecta corretamente à outra.
* **Lacuna que isso fecha:** Landing page, autenticação, upload e library existirem separadamente sem formar uma jornada contínua.
* **Em SDD:** Essa camada transforma a especificação em **referência operacional** para desenvolvimento e verificação.

## Aula 12: Spec-writer

Esta aula apresenta o **Spec Writer**, a skill que traduz uma feature do PRD em dois documentos técnicos: **`spec.md`** (como a feature deve existir tecnicamente) e **`plan.md`** (em que ordem implementá-la). O fluxo lê o PRD, verifica dependências, explora a codebase em **duas camadas**, conduz uma **entrevista técnica** e ajusta a profundidade pela **complexidade** da feature.

---

### 1. Papel do Spec Writer no fluxo de SDD
* **O que faz:** Deriva artefatos técnicos a partir do PRD já consolidado, sem redefinir o produto.
* **Saída:** Uma especificação técnica detalhada e um plano de implementação para a feature.
* **Divisão de papéis:** O PRD é a fonte de verdade funcional; o Spec Writer é o mecanismo de tradução para execução técnica.

### 2. Saída por single feature
* **Dois arquivos por feature:** `spec.md` e `plan.md`, dentro de `docs`, organizados com o ID e o nome da feature.
* **`spec.md`:** Concentra decisões e detalhes de implementação.
* **`plan.md`:** Resume as fases e os passos necessários para concluir a feature.
* **Por que separar:** Evita misturar profundidade técnica com sequenciamento de trabalho.

### 3. PRD como entrada obrigatória
* **Por que é obrigatório:** A skill depende dele para identificar escopo, dependências e critérios de aceitação.
* **O que ela lê:** O que a feature consome e provê, o core scope block, os fluxos de erro e os critérios de integração entre features.
* **Sem esse mapeamento:** A especificação perde contexto e tende a gerar uma implementação isolada demais.

### 4. Verificação de dependências entre features
* **Como verifica:** Consulta o grafo de dependências do PRD para entender como a feature se conecta às demais.
* **Por que importa:** Uma implementação correta localmente pode falhar na integração se não respeitar o que precisa consumir ou expor.
* **Exemplo (autenticação e dashboard):** A especificação já prevê o ponto de conexão, para que a próxima feature complete o fluxo sem retrabalho estrutural.

### 5. Tratamento de projetos Greenfield e foundation features
* **Decisão necessária:** Em projeto Greenfield, a skill avalia se já existe fundação suficiente para a feature pedida.
* **Três cenários:** Fundação inexistente, parcial ou completa.
* **Foundation features:** São pré-condições do sistema; gerar features de negócio cedo demais produz código sem apoio arquitetural.

### 6. Descoberta de padrões da codebase em duas camadas
* **Primeira camada — base técnica:** Linguagem, framework, banco de dados, ORM, autenticação, estratégia de API, testes, exceções e estrutura de pastas.
* **Segunda camada — estilo global:** Decisões arquiteturais, convenções de nomenclatura, abstrações e padrões de implementação.
* **Ganho:** Reduz soluções tecnicamente válidas, mas desalinhadas com o sistema existente.

### 7. Comportamento em codebase vazia
* **Sinais mínimos:** A skill procura scaffolding ou arquivos como `package.json`.
* **Se nem isso existir:** Parte da exploração é ignorada, porque não há padrões reais a observar.
* **O que evita:** Inferências artificiais sobre arquitetura; a especificação fica ancorada no que o projeto oferece.

### 8. Entrevista técnica de clarificação
* **Quando ocorre:** Depois da leitura do PRD e da codebase, no mesmo padrão da clarificação de produto.
* **Foco diferente:** Arquitetura, organização, escopos principais e adições técnicas, sem repetir o que o PRD já resolveu.
* **Objetivo:** Preencher lacunas de implementação, não rediscutir requisitos funcionais já estabilizados.

### 9. Complexidade como regulador da profundidade
* **Classificação:** A feature é trivial, simples, média ou complexa.
* **Para que serve:** Calibrar as fases e os steps do plano — poucas fases para as triviais, mais etapas, contexto e detalhamento para as complexas.
* **Equilíbrio:** Evita o subplanejamento de mudanças grandes e o excesso de formalismo em mudanças pequenas.

### 10. Diferença entre `spec.md` e `plan.md`

| Documento | Pergunta que responde | Conteúdo |
| --- | --- | --- |
| **`spec.md`** | Como a feature deve existir tecnicamente? | Documento profundo: esquemas, índices, migrações, pontos de escala, contratos e impactos técnicos |
| **`plan.md`** | Em que ordem implementá-la? | Alto nível: fases, pré-requisitos, decisões e passos numerados para execução |

* **Benefício:** Separar esses papéis melhora a atuação de agentes e desenvolvedores.

### 11. Cross-cutting features e integração futura
* **Registro explícito:** A especificação de uma feature cross-cutting precisa listar seus pontos de integração com outras partes do sistema.
* **Exemplo da autenticação:** Não termina no login; prevê também o redirecionamento e os testes que permitirão o encaixe com o dashboard.
* **Efeito:** Dependências futuras viram **contratos técnicos visíveis** desde a geração da especificação.

### 12. Templates e estrutura dos documentos
* **Padronização:** A geração final segue templates, o que uniformiza profundidade e formato.
* **Seções do `spec.md`:** Overview, arquitetura, decisões, componentes, contratos de API, data model e testes.
* **Seções do `plan.md`:** Technical overview, impacto arquitetural, expectativas, pré-requisitos, passos e diagramas.
* **Critérios de complexidade:** São arbitrários e refletem heurísticas práticas de projeto, não uma taxonomia universal.

## Aula 13: Criando especificação e plano

Esta aula mostra o **Spec Writer em ação** na primeira feature do projeto, a **landing page**. Com o PRD pronto, a skill lê o estado do projeto, monta um sumário técnico e conduz uma **entrevista guiada por recomendações** de stack e arquitetura. Quanto mais profunda a entrevista, inclusive sobre **edge cases**, mais **previsível** a implementação.

---

### 1. Da especificação de produto para a especificação técnica
* **Mudança de foco:** Sai do que a feature deve entregar e entra em **como ela será estruturada** para implementação.
* **Base:** O PRD já definiu escopo, capacidades e dependências; o Spec Writer parte dele para decisões mais operacionais.
* **Resultado:** Requisitos funcionais viram decisões de arquitetura, stack e organização da feature, com menos ambiguidade no início da execução.

### 2. Leitura de contexto e estado do projeto
* **Inspeção inicial:** A ferramenta examina o diretório e identifica o estado da codebase.
* **`Greenfield only`:** Com apenas um PRD disponível, a especificação depende quase totalmente dele para inferir estrutura inicial e restrições.
* **Por que importa:** A recomendação técnica muda bastante entre um projeto sem código e um com padrões consolidados.

### 3. Feature de foundation como ponto de partida
* **Landing page como base:** Influencia decisões que podem se propagar para várias features posteriores.
* **Simples, mas estrutural:** Força escolhas de framework, roteamento, estilo global e convenções de organização.
* **Conclusão:** Uma feature aparentemente pequena pode ter impacto desproporcional na arquitetura do restante do sistema.

### 4. Sumário técnico inicial da feature
* **Primeiro resultado útil:** Reconstrói a feature em termos implementáveis.
* **Na landing page:** Página pública na rota `/`, CTA como `Create Account`, acesso a login e descrição do fluxo esperado.
* **Função:** É a ponte entre o PRD e a clarificação técnica, porque delimita o que será detalhado a seguir.

### 5. Entrevista técnica guiada por recomendações
* **Propõe alternativas:** Em vez de perguntar genericamente qual stack usar, sugere opções como Next.js, App Router, TypeScript e React 19.
* **O que o usuário faz:** Confirma, ajusta ou substitui cada escolha.
* **Valor:** A especificação vira um processo de **decisão assistida**, não um preenchimento manual de requisitos.

### 6. Recomendações de stack e liberdade de substituição
* **Não são imposições:** Se a ferramenta propõe Next.js 15, é possível responder com Next.js 16 ou trocar a stack para Go ou Java.
* **Condição:** A escolha precisa continuar coerente com a feature e com o projeto.
* **Utilidade:** Oferece um ponto de partida tecnicamente plausível e reduz o custo de decidir do zero.

### 7. Clarificação arquitetural progressiva
* **Perguntas mais profundas:** Com o avanço da entrevista, passam a tratar da estrutura real de implementação.
* **Exemplos:** `Global CSS`, uso de Tailwind, módulos e padrões de organização.
* **Ganho:** Além de documentação melhor, reduz o espaço para interpretações divergentes e a inconsistência entre features.

### 8. Edge cases como mecanismo de robustez
* **Situações menos óbvias:** Perguntar o que fazer nelas força a especificação a cobrir comportamentos normalmente esquecidos em uma primeira passagem.
* **Efeito na implementação:** A IA opera com regras mais completas e menos necessidade de improviso.

### 9. Especificação mais profunda, implementação mais previsível
* **Relação direta:** Quanto mais detalhadas as respostas sobre arquitetura, comportamento e exceções, mais claro o caminho para a IA.
* **Não é burocracia:** Em SDD, esse aprofundamento converte intenção vaga em **instrução técnica executável**.

## Aula 14: Analisando especificação e planos gerados

Esta aula lê o **`spec.md`** e o **`plan.md`** gerados para a landing page. A especificação funciona como um **mapa de acoplamento controlado**: define onde a feature termina, o que ela apenas referencia e como um **stub** antecipa a integração com a próxima. O plano transforma isso em uma sequência de passos, mas **não guarda o progresso** — controle de estado é outro artefato.

---

### 1. Leitura operacional da especificação da feature
* **Como a landing page é definida:** Parte do core scope, com complexidade simples e escopo completo dentro do que precisa entregar.
* **Mais que descrever a tela:** Delimita responsabilidade, dependências e pontos de integração antes da implementação.
* **Mapa de acoplamento controlado:** A feature deixa de ser "uma página" e vira um **nó conectado** ao restante do sistema.

### 2. Escopo explícito e exclusões intencionais
* **Duas declarações:** Uma boa especificação diz o que implementa e o que deliberadamente **não** implementa.
* **Na landing page:** Os links para `/register`, `/login` e `/app` aparecem na interface, mas essas rotas pertencem a outras features.
* **O que evita:** Que a Feature 01 absorva autenticação, sessão, banco ou analytics por conveniência.
* **Resultado:** Implementação menor, mais estável e com menos retrabalho quando as features dependentes forem construídas.

### 3. O "grude" entre features como problema central
* **A maior dificuldade em SDD:** Não é gerar documentos, e sim fazer features implementadas separadamente **se encaixarem sem fricção**.
* **Onde aparece:** Nas rotas, nos contratos mínimos e nas expectativas de navegação.
* **Desafio da landing page:** Apontar para capacidades que ainda não existem completamente sem quebrar a coerência do sistema.
* **O que registrar:** Onde a feature termina e como ela se conecta às próximas.

### 4. Uso de stub para antecipar integração
* **`getSession` como stub:** Simula um contrato que a Feature 2 entregará depois e permite implementar a Feature 1 agora.
* **Menos dependência temporal:** A interface de integração fica estabilizada antes da implementação real, o que ajuda equipes e execuções de agentes.
* **Quando usar:** Quando a conexão entre features importa mais do que a lógica definitiva naquele momento.

### 5. Arquitetura orientada por arquivos e fluxo de execução
* **Arquivos apontados:** `page.tsx`, `globals.css` e componentes da pasta `app/components`.
* **Arquitetura implementável:** O agente ou desenvolvedor sabe onde tocar e por quê.
* **Fluxo como contrato:** Acesso à rota, leitura de `getSession`, renderização da página e exposição dos CTAs.
* **Mesmo sem API ou data model:** Ainda há arquitetura, porque há estrutura, dependências e sequência de execução.

### 6. Decisões técnicas com alternativa e trade-off
* **Registro completo:** A escolha final, a alternativa considerada e o trade-off aceito.
* **Por que importa:** Várias decisões nascem da clarificação com a IA e podem ser revisitadas depois.
* **Exemplos:** Por que adotar um design minimalista, por que usar um stub e por que certos elementos ficaram fora do escopo.
* **Sem esse contexto:** Mudanças futuras parecem arbitrárias e a integração entre features perde consistência.

### 7. Critérios de aceitação convertidos em cobertura verificável
* **Do PRD para a spec:** Os critérios reaparecem como condições que a feature precisa satisfazer.
* **Na prática:** Viram estratégia de teste e, potencialmente, arquivos de teste associados.
* **Objetivo:** Mais do que "ter testes", garantir **rastreabilidade** entre requisito, implementação e validação.
* **Critério não definido por completo:** A especificação registra suposições e perguntas em aberto, para que lacunas não virem comportamento implícito.

### 8. Rastreabilidade entre features
* **O que é:** Conseguir apontar de onde uma obrigação veio e para onde ela se conecta.
* **Na landing page:** Autenticação, sessão e rota `/app` são referenciadas como dependências externas, sem assumir a implementação delas.
* **No desenvolvimento paralelo:** Cada feature sabe o que consome e o que apenas referencia.
* **Com agentes:** Evita que uma execução invente comportamento fora do combinado.

### 9. Leitura do `plan.md` como sequência executável
* **Complemento do `spec.md`:** Decompõe a implementação em fases e steps.
* **No exemplo:** Pré-requisitos de stack, diretrizes visuais fundamentais, composição da página e etapas de verificação, em **oito passos**.
* **Utilidade:** Transforma intenção arquitetural em ordem operacional, o que ajuda agentes que executam trabalho incremental.
* **Relação entre os dois:** O plano não substitui a especificação; ele a **operacionaliza**.

### 10. Limite do plano sem controle de estado
* **O que o plano não resolve:** A continuidade da execução.
* **Por quê:** Sem um documento de tarefas ou outro mecanismo que marque o que foi concluído, o agente não sabe com segurança onde parou nem de onde retomar.
* **Conclusão:** Planejamento e **gerenciamento de estado** são artefatos diferentes, com papéis complementares.
