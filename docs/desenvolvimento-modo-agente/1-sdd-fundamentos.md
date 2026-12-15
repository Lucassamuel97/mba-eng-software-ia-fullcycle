# Módulo 1 - SDD - Fundamentos

## Sumário

- [Aula 1: Introdução a SDD](#aula-1-introdução-a-sdd)

- [Aula 2: 3 níveis do SDD](#aula-2-3-níveis-do-sdd)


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
