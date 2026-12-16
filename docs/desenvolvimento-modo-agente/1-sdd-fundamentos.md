# Módulo 1 - SDD - Fundamentos

## Sumário

- [Aula 1: Introdução a SDD](#aula-1-introdução-a-sdd)

- [Aula 2: 3 níveis do SDD](#aula-2-3-níveis-do-sdd)

- [Aula 3: Pontos importantes sobre SDD](#aula-3-pontos-importantes-sobre-sdd)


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
