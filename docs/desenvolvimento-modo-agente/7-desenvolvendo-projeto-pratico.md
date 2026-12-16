# Módulo 7 - Desenvolvendo projeto prático

## Sumário

- [Aula 1: PRD Writer e Tracking](#aula-1-prd-writer-e-tracking)

- [Aula 2: Gerando arquivo de tracking](#aula-2-gerando-arquivo-de-tracking)

- [Aula 3: SpecWriter na prática](#aula-3-specwriter-na-prática)


## Aula 1: PRD Writer e Tracking

Nesta aula, o **PRD Writer** ganha uma responsabilidade adicional: além de organizar a definição do produto, passa a gerar o **tracking de progresso** do projeto. O acompanhamento é **derivado das features do PRD** e gravado em **JSON**, formato mais previsível que texto livre. O `tracking.json` funciona como **fonte objetiva de estado para o Harness**, útil quando o agente perde contexto ou várias features evoluem em paralelo.

---

### 1. PRD Writer como gerador de especificação e tracking
* **Papel mantido:** O PRD Writer continua transformando uma ideia inicial de produto em uma definição organizada.
* **Responsabilidade adicional:** Agora ele também gera o tracking de progresso do projeto.
* **O que muda:** Não é o conceito de PRD, e sim o fato de ele produzir um artefato operacional para acompanhar a execução.
* **Problema que resolve:** A coordenação necessária quando o desenvolvimento precisa manter fronteiras mais claras e lidar com tarefas em paralelo.

### 2. Tracking derivado do PRD
* **Origem:** O tracking inicial nasce da própria estrutura definida no PRD, em vez de ser criado manualmente depois.
* **Alinhamento entre escopo e execução:** As features registradas são exatamente aquelas que o PRD definiu para o produto ou para o ciclo de desenvolvimento.
* **Efeito:** O acompanhamento deixa de ser uma anotação solta e passa a refletir a modelagem feita na etapa de definição.

### 3. Por que usar JSON no acompanhamento
* **Fragilidade do texto livre:** O modelo pode mudar o formato, omitir features, duplicar informações ou renomear etapas de forma inconsistente.
* **Estrutura previsível:** Um arquivo JSON reduz essa variabilidade com campos claros e dados organizados para leitura por outros processos.
* **Vantagem real:** Não elimina o erro por completo, mas diminui a fricção operacional e aumenta a confiabilidade do fluxo.

### 4. Papel do tracking.json no Harness
* **Fonte objetiva de estado:** O `tracking.json` serve ao Harness especialmente quando o agente perde contexto ao longo de sessões extensas.
* **Decisões escondidas:** Pontos importantes podem ficar perdidos no histórico, e o problema cresce quando várias features evoluem ao mesmo tempo.
* **Registro estável:** Com o progresso externalizado em um arquivo estruturado, o sistema consulta o que já foi feito.

### 5. Estrutura de acompanhamento no cenário do VideoMax
* **Além do informal:** No VideoMax, o acompanhamento não se limita a marcar se uma feature está em andamento ou concluída.
* **Organização:** O arquivo de tracking segue as features que o PRD Writer definiu durante a geração do PRD, criando relação direta entre planejamento e execução.
* **Ganho:** Melhora a leitura do progresso tanto para o agente quanto para processos auxiliares do fluxo.

### 6. Geração isolada do JSON
* **PRD já existente:** A mesma skill pode ser usada para gerar apenas o JSON de tracking.
* **Vantagem:** Evita retrabalho e permite introduzir o acompanhamento estruturado em projetos cuja definição já foi produzida.
* **Ponto central:** Preservar a conexão lógica com o PRD, ainda que o tracking seja gerado em um passo separado.

## Aula 2: Gerando arquivo de tracking

Esta aula mostra, na prática, a geração do `PRDProgress.json` a partir de um **PRD já existente**, sem recriar o documento inteiro. O arquivo transforma as features em **itens discretos e rastreáveis**, com status, dependências, tags e waves. Dentro do **Harness**, ele também ajuda a **restringir o agente ao escopo da feature correta**.

---

### 1. Geração do arquivo de tracking a partir do PRD
* **Sem recriar o PRD:** O `PRDProgress.json` é gerado a partir do documento existente.
* **Reaproveitamento:** A especificação já pronta é usada para produzir apenas o artefato operacional que organiza a execução do projeto.
* **Pedido explícito:** Em vez de repetir o fluxo completo, o comando pede a leitura do PRD e a geração somente do JSON de tracking.
* **Ganho:** Reduz retrabalho e mantém consistência entre planejamento e acompanhamento.

### 2. Papel específico do PRD Writer neste fluxo
* **Mudança relevante:** A skill passa a gerar `PRDProgress.json` por padrão.
* **Valor da alteração:** Não é redefinir o PRD, mas transformar as features já descritas em uma estrutura rastreável para execução.
* **Artefato intermediário:** A skill continua próxima da versão anterior, porém agora conecta especificação e controle operacional.
* **Efeito no uso:** O acompanhamento deixa de depender de texto livre.

### 3. Prompt para gerar apenas o tracking
* **Comando:** O `/prd-writer` pode receber o PRD e uma instrução direta, como gerar o arquivo JSON de tracking do projeto com base nas features.
* **Exigência central:** A skill deve interpretar o PRD existente e devolver apenas o arquivo de progresso, sem regenerar o PRD completo.
* **Quando usar:** Quando o planejamento já está estabilizado e o objetivo passa a ser controlar a implementação.
* **Ganho:** Especializar a saída para a etapa atual do processo.

### 4. Estrutura produzida no `PRDProgress.json`
* **Campos das features:** Status inicial `pending`, nomes, dependências e agrupamentos, como tags de domínio ou áreas funcionais.
* **No exemplo:** Aparecem categorias como `background processing`, `pipeline` e `video player`, além da organização em waves e do total de 12 features.
* **Transformação:** O conteúdo narrativo do PRD vira itens discretos e acompanháveis.
* **Resultado:** Uma representação mais adequada para a coordenação entre etapas e agentes.

### 5. Controle de fluxo no Harness
* **Função mais operacional:** Além de acompanhar o progresso, o tracking restringe o agente ao escopo da feature correta.
* **O que evita:** Que o agente avance para outra frente antes da hora ou misture responsabilidades.
* **Mecanismo simples:** O arquivo funciona como contenção e direcionamento.
* **Quando é mais útil:** Quando vários agentes passam a interagir com o mesmo projeto.

## Aula 3: SpecWriter na prática

Esta aula apresenta a versão modificada do **Spec Writer**, que passa a gerar o `contract.md` junto do `spec.md` e do `plan.md`. O novo artefato converte os **critérios de aceitação do PRD** para o formato **GWT** (`Given`, `When`, `Then`) e cria uma ponte entre requisito e desenvolvimento. A skill parte do PRD e de uma feature específica, com opções para **aceitar confirmações automaticamente** e **abrir uma issue no GitHub**.

---

### 1. Contract.md como camada executável dos critérios de aceitação
* **Função:** O `contract.md` transforma os critérios de aceitação do `PRD.md` em um formato mais legível e operacional para implementação.
* **Organização em GWT:** O comportamento esperado é descrito em `Given`, `When`, `Then`, o que facilita validar se a feature atende ao que foi definido no produto.
* **Novidade:** Os critérios do PRD são derivados para um artefato intermediário voltado à execução da feature.

### 2. Formato GWT para descrever comportamento
* **Três partes:** GWT expressa um contrato funcional com contexto inicial, ação executada e resultado esperado.
* **Exemplo de login:** Dado que existe uma tela de login, quando os dados do formulário são preenchidos e o botão é acionado, então o usuário deve estar autenticado.
* **Menos ambiguidade:** O formato obriga a explicitar pré-condição, interação e efeito observável.

### 3. Continuidade dos artefatos `spec.md` e `plan.md`
* **Complemento, não substituição:** A skill modificada mantém os artefatos anteriores.
* **`spec.md`:** Continua sendo a especificação técnica da feature.
* **`plan.md`:** Mantém o passo a passo de implementação.
* **Ganho do `contract.md`:** Fica entre a intenção do produto e a execução técnica, criando uma ponte mais clara entre requisito e desenvolvimento.

### 4. Entrevista técnica e confirmação automática
* **Entrevista técnica:** O Spec Writer pode conduzi-la para esclarecer detalhes antes de gerar a feature.
* **Comando `auto accept`:** Elimina a necessidade de responder cada confirmação manualmente e assume aceite automático das perguntas e decisões propostas.
* **Quando é útil:** Em demonstração, prototipação rápida ou geração inicial de artefatos.
* **Pressuposto:** Exige confiança no fluxo definido.

### 5. Automação opcional com criação de issue
* **Instrução `create issue`:** Além de gerar os arquivos da feature, o fluxo pode abrir uma issue no GitHub.
* **Ganho:** Aproxima especificação e rastreamento operacional, reduzindo trabalho manual na passagem do planejamento para a execução.
* **Em times com backlog:** Ajuda a manter consistência entre o que foi especificado e o que entrou no fluxo de desenvolvimento.

### 6. Geração de feature a partir do PRD
* **Como acionar:** Ao informar que a geração deve usar o PRD e apontar uma feature específica, como a feature 01, o Spec Writer lê o contexto existente e produz os artefatos correspondentes.
* **Ponto central:** Não é apenas "gerar arquivos", mas reaproveitar a definição consolidada no `PRD.md` para produzir especificação técnica, plano e contrato comportamental alinhados.
* **O que evita:** Reescrever requisitos e criar divergência entre intenção de produto e implementação.
