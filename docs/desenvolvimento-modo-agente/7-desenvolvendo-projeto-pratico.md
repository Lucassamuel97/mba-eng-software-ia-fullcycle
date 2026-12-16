# Módulo 7 - Desenvolvendo projeto prático

## Sumário

- [Aula 1: PRD Writer e Tracking](#aula-1-prd-writer-e-tracking)

- [Aula 2: Gerando arquivo de tracking](#aula-2-gerando-arquivo-de-tracking)

- [Aula 3: SpecWriter na prática](#aula-3-specwriter-na-prática)

- [Aula 4: Avaliando arquivos gerados e contract.md](#aula-4-avaliando-arquivos-gerados-e-contractmd)

- [Aula 5: Desenvolvendo Landing Page](#aula-5-desenvolvendo-landing-page)

- [Aula 6: Evaluator](#aula-6-evaluator)

- [Aula 7: Avaliação e report gerado](#aula-7-avaliação-e-report-gerado)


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

## Aula 4: Avaliando arquivos gerados e contract.md

Esta aula examina os arquivos gerados e aprofunda o `contract.md` como **contrato operacional**: o artefato que permite a outra pessoa ou a outro agente executar e validar a feature **sem contexto implícito**. Ele reúne **pré-requisitos de ambiente**, **quality gates**, **manifesto de cobertura** e cenários por **surface**, ilustrados com a landing page. O mesmo documento guia quem constrói e quem valida, e conecta **Harness e SDD**.

---

### 1. Papéis de `spec.md`, `plan.md` e `contract.md`
* **`spec.md`:** Concentra a especificação geral da feature, incluindo arquitetura e escopo funcional.
* **`plan.md`:** Traduz a especificação em uma sequência de implementação, organizada em passos ou estágios.
* **`contract.md`:** Não descreve apenas o que construir; define as condições concretas para executar e validar a feature.

### 2. `contract.md` como contrato operacional
* **Feature testável:** O `contract.md` permite que outra pessoa ou outro agente teste a feature sem depender de contexto implícito.
* **Ambiente explícito:** Indica runtime services, rota alvo e ferramentas de avaliação.
* **Exemplo:** `Next.js Dev Runtime` no `VideoMax Web` e um browser real com `Playwright CLI`.
* **Sem esse detalhamento:** A implementação pode até existir, mas a validação falha por ausência de infraestrutura mínima.

### 3. Pré-requisitos de ambiente como checklist executável
* **Complexidade variável:** Projetos simples exigem poucos componentes, mas features reais frequentemente dependem de múltiplos serviços, como Next.js, RabbitMQ, Kafka e microserviços auxiliares.
* **Lista verificável:** O contrato precisa registrar esses pré-requisitos, porque testar uma feature pressupõe reproduzir o ambiente em que ela roda.
* **Origem da falha:** Se quem avalia não consegue satisfazer os pré-requisitos, o problema não está necessariamente na feature, mas na impossibilidade de executar o cenário previsto.

### 4. Quality gates no contrato
* **Função:** Registram quais verificações mínimas precisam passar antes de considerar a feature aceitável.
* **Neste caso:** Entram execução via NPM, lint com ESLint e build do projeto.
* **Ganho:** A qualidade deixa de ser uma expectativa subjetiva e passa a ser uma condição objetiva de aceite.

### 5. Manifesto de cobertura
* **Função:** Mapeia o que precisa ser validado e quem cobre cada parte da feature.
* **Exemplo da landing page:** A cobertura parte da UI `Public 01` e afirma que a rota `/` deve carregar corretamente.
* **O que evita:** Lacunas de teste, porque cada requisito visível da feature fica associado a uma surface específica de validação.

### 6. Surfaces e detalhamento dos cenários
* **O que são surfaces:** Camadas ou áreas observáveis do sistema que precisam ser verificadas; a cobertura é organizada por elas.
* **Exemplo:** Na surface de UI com `public access`, um visitante anônimo acessa `/` sem cookies, em especial sem `VideoMax Session`.
* **Teste reproduzível:** A formulação define estado inicial, ação executada e expectativas observáveis.

### 7. Critérios observáveis da landing page
* **Sinais concretos de sucesso:** Uma feature de UI só fica bem especificada quando o contrato os descreve.
* **No caso da landing page:**
  - exibição do produto;
  - elementos no topo da interface;
  - presença do CTA de registro;
  - opção de login na navegação;
  - comportamento de redirecionamento após autenticação;
  - consistência de identidade visual.
* **Dupla utilidade:** Esses itens orientam a implementação e a avaliação, porque convertem intenção de produto em evidências verificáveis.

### 8. Contrato como referência comum para implementar e avaliar
* **Guia simultâneo:** O contrato, como fonte de verdade, serve a quem constrói e a quem valida.
* **Documento único:** Informa o ambiente, os gates e os cenários cobertos, reduzindo retrabalho causado por interpretações diferentes da feature.
* **Custo crescente:** Quanto mais complexa a feature e mais numerosos os critérios de aceitação, mais extenso e difícil de gerar o contrato se torna.

### 9. Harness e SDD trabalhando juntos
* **Condição:** A combinação depende de um contrato suficientemente explícito para conectar geração, execução e validação.
* **Uso pelo Harness:** Saber o que precisa estar disponível e o que deve ser verificado.
* **Uso pelo fluxo guiado por especificação:** Restringir a implementação ao comportamento esperado.
* **Resultado:** Agentes diferentes conseguem colaborar com menos dependência de contexto informal.

## Aula 5: Desenvolvendo Landing Page

Esta aula acompanha a implementação da landing page, guiada por `spec.md`, `plan.md` e `contract.md`. O agente implementador **não trabalha por interpretação livre**: prepara o repositório e o ambiente, percorre os estágios do plano e encerra com uma **final verification** contra os gates do contrato. Nessa etapa ele também **corrige inconsistências** e, com a validação satisfeita, o **tracking** da feature é atualizado.

---

### 1. Implementação orientada por artefatos
* **`spec.md`:** Define o comportamento esperado.
* **`plan.md`:** Organiza as etapas de execução.
* **`contract.md`:** Estabelece os critérios verificáveis que precisam ser cumpridos.
* **Ponto novo:** O agente implementador não trabalha por interpretação livre; ele executa a feature sob restrições explícitas de contrato.

### 2. `contract.md` como referência de validação
* **Dupla função:** O contrato orienta a implementação e define como ela será validada.
* **Se não for cumprido:** O agente perde a capacidade de verificar se o resultado está correto, porque os critérios de aceitação deixam de ser objetivos.
* **Fonte operacional de verdade:** O `contract.md` guia a construção e, ao mesmo tempo, sustenta a checagem final.

### 3. Pré-requisitos do contrato
* **Insumos antes da validação:** Imagens, dados ou configuração de ambiente exigidos pelo contrato precisam existir previamente.
* **Responsabilidade do implementador:** Preparar esse contexto para testar a feature por conta própria e permitir que outro agente reproduza a avaliação depois.
* **Risco:** Sem isso, a implementação pode parecer pronta, mas falhar por ausência de ambiente reproduzível.

### 4. Validação por critérios de aceitação e por camadas
* **Critério por critério:** A verificação não é genérica; é feita item a item, com separação por camadas do sistema.
* **Camadas possíveis:** O contrato pode exigir checagens em API, serviço, worker, CLI ou UI, dependendo da feature.
* **Na landing page:** A ênfase está na interface, mas a estrutura já suporta features mais complexas com múltiplas camadas técnicas.

### 5. Preparação do repositório antes da implementação
* **Estado controlado:** O repositório precisa estar organizado antes de executar a feature.
* **O que inclui:** Inicializar o versionamento quando necessário, criar commits descritivos e isolar o trabalho em uma branch específica, como `f01-landing-page`.
* **Ganho:** Reduz ambiguidade, facilita rastreabilidade e evita que a feature se misture com mudanças anteriores.

### 6. Acionamento da implementação da feature
* **Formas de apontar:** A execução pode indicar diretamente a feature, como `F01`, ou a pasta correspondente.
* **Reforço de contexto:** Vale adicionar referências, como páginas de design ou artefatos de system design, mesmo quando a skill já possui instruções fortes.
* **Por que reforçar:** Reduz a margem de interpretação, o que é especialmente útil quando a tarefa envolve detalhes visuais ou estruturais.

### 7. Pipeline de execução do agente implementador
* **Pré-flight:** O agente verifica dependências e confirma se consegue subir o ambiente.
* **Fases do plano:** Depois, percorre as etapas definidas no `plan.md`, como `Stage 1`, `Stage 2` e `Stage 3`.
* **`final verification`:** No encerramento, os gates do contrato são checados junto com testes automatizados, como os executados via Playwright.

### 8. Revisão automática e ajuste do resultado
* **Não termina no primeiro resultado:** Durante a verificação final, o agente pode identificar inconsistências visuais ou funcionais.
* **Exemplos:** Ícone invertido ou cor incorreta, corrigidos antes de concluir a tarefa.
* **Refinamento:** A validação não é apenas binária; ela também atua como mecanismo de melhoria da entrega.

### 9. Atualização do tracking da feature
* **Mudança de status:** Quando a implementação satisfaz o fluxo de validação, a feature pode ser marcada como `Implemented` no arquivo de progresso, como `PRD Progress`.
* **Do planejamento ao registro:** O tracking estruturado deixa de ser apenas planejamento e passa a registrar o avanço real da execução.
* **Fechamento do ciclo:** Une definição, implementação e acompanhamento do estado da feature.

## Aula 6: Evaluator

Esta aula apresenta o **evaluator**, uma skill que verifica a feature **depois da implementação**, com uma visão externa à do agente implementador. Ele usa o `contract.md` como **referência objetiva**, localiza o escopo pelo `progress.json` e registra evidências em screenshots, report e chat. A adoção é uma **decisão deliberada de qualidade**, porque envolve custo adicional de tokens e a escolha do nível de restrição da skill.

---

### 1. Avaliação externa com um agente separado
* **O que é:** Um evaluator é uma skill usada para verificar uma feature depois que a implementação foi concluída.
* **Por que separar:** Mesmo quando o implementador faz autoverificação, uma avaliação externa pode encontrar problemas que passaram despercebidos no fluxo principal.
* **Relação com o contrato:** O evaluator não redefine os critérios de aceitação; ele os consome do `contract.md` como referência objetiva para julgar se a entrega corresponde ao especificado.

### 2. Papel do `contract.md` na avaliação
* **Base operacional da checagem:** O contrato de implementação e aceitação passa a sustentar a avaliação.
* **Sem avaliar "por impressão":** O evaluator compara a feature com critérios já estabelecidos para aquela página ou comportamento.
* **Ganho:** Reduz subjetividade e aproxima a validação do que foi pedido originalmente.

### 3. Uso combinado de `progress.json`, contrato e identificação da feature
* **`progress.json`:** A skill o consulta para localizar o contexto da execução e identificar o que precisa ser avaliado.
* **Contrato e feature:** Ela também acessa o contrato correspondente e recebe explicitamente qual feature deve inspecionar.
* **O que evita:** Avaliações soltas, porque a verificação fica amarrada ao escopo correto do projeto.

### 4. Saídas produzidas pelo evaluator
* **Screenshots:** Ajudam na validação visual.
* **Report final:** Consolida o resultado.
* **Mensagens no chat:** Expõem observações rápidas ou problemas detectados.
* **Valor:** Não está só em dizer "passou" ou "falhou", mas em registrar por que chegou àquele resultado.

### 5. Execução guiada por steps
* **Sequência explícita:** Olhar o projeto, carregar o projeto, acessar o contrato e executar verificações para confirmar se está tudo ok.
* **Por que detalhar:** Quando a avaliação precisa ser confiável, os steps reduzem ambiguidade e limitam interpretações excessivamente livres do modelo.
* **Onde ajuda mais:** Em tarefas em que o custo de um falso positivo é alto.

### 6. Granularidade da skill e nível de restrição
* **Skills pequenas:** Funcionam bem quando a tarefa é simples e o modelo consegue inferir o restante com segurança.
* **Skills completas e restritivas:** Em avaliações mais sensíveis, permitem controlar melhor o comportamento esperado e acompanhar cada etapa da execução.
* **Escolha não fixa:** Depende do contexto, do risco da tarefa e do grau de autonomia que se quer dar ao agente.

### 7. Custo adicional de adicionar um evaluator
* **Mais tokens:** O evaluator aumenta o custo operacional porque introduz mais uma execução de agente.
* **Justificativa:** O custo precisa ser compensado pelo ganho de confiança na entrega, principalmente quando a feature tem critérios de aceitação importantes ou impacto alto.
* **Decisão deliberada:** Em fluxos mais rigorosos, é uma escolha de qualidade, não um passo obrigatório em qualquer cenário.

### 8. Inferência do modelo e simplificação futura
* **Menos steps explícitos:** À medida que os modelos ficam mais capazes, o agente infere melhor o procedimento adequado.
* **Controle continua necessário:** O que muda é o ponto de equilíbrio entre instrução detalhada e autonomia.
* **Contextos críticos:** Ainda faz sentido manter instruções mais prescritivas, mesmo com modelos mais inteligentes.

## Aula 7: Avaliação e report gerado

Esta aula mostra o evaluator em execução: ele recebe a feature ou o contrato, roda os **Quality Gates**, captura **evidência visual** com o Playwright CLI e classifica cada critério como aprovado, reprovado ou **indeterminado**. O resultado fica registrado no `eval report`, um **artefato persistente**. A aula também separa **`implemented` de `done`**: a feature só é encerrada após a confirmação humana pendente, com link para as evidências.

---

### 1. Execução do evaluator por PRD, feature ou contrato
* **Contexto de entrada:** O evaluator consome o contexto da feature a partir do PRD e do contrato já definidos.
* **Entrada flexível:** Pode receber o ID da feature, como `F01`, ou diretamente o contrato, desde que consiga inferir onde está a especificação que deve validar.
* **Ganho:** Reduz atrito operacional, porque a avaliação continua ancorada no contrato mesmo com chamadas de diferentes níveis de detalhe.

### 2. Avaliação baseada em critérios contratuais
* **Comparação objetiva:** Com o `contract.md` como fonte de verdade, a implementação é comparada aos critérios observáveis já definidos.
* **Três resultados possíveis:** Cada critério passou, falhou ou ficou indeterminado.
* **Por que importa:** O resultado é rastreável, e o aceite funcional vira evidência auditável em vez de uma impressão subjetiva de que "funcionou".

### 3. Quality Gates e validação automatizada
* **Antes da análise visual:** O evaluator executa os Quality Gates configurados, como os três gates mencionados no fluxo.
* **Pré-condições objetivas:** Os gates sustentam a aprovação técnica da feature e cobrem verificações automatizáveis que já fazem parte do pipeline local.
* **Próximo passo:** Quando todos passam, a avaliação segue para camadas que exigem inspeção adicional, como a interface.

### 4. Uso do Playwright CLI para evidência visual
* **Depois dos gates:** O Playwright CLI sobe para capturar screenshots e comparar o comportamento visual da feature.
* **Relação com o contrato:** A etapa não o substitui; ela operacionaliza critérios que dependem de observação da UI e gera artefatos concretos para revisão.
* **Valor prático:** Anexar prova visual ao processo de aceite, em vez de deixar a validação apenas na memória de quem testou.

### 5. Status indeterminado e verificação manual
* **Quando aparece:** A ferramenta detecta que a decisão final depende de julgamento humano, especialmente em aspectos visuais ou subjetivos.
* **Estado intermediário:** O evaluator não marca falha automática, mas também não considera a tarefa 100% concluída.
* **O que evita:** Falsos positivos, porque a automação cobre o que é objetivo e a revisão manual fecha o que exige interpretação.

### 6. Relatório de avaliação como artefato persistente
* **O que o `eval report` registra:** O que foi executado, o que passou, o que não passou e quais evidências foram geradas, incluindo screenshots quando aplicável.
* **Além da consulta momentânea:** O relatório é útil para auditoria, retrabalho e comprovação de aceite.
* **Em times com múltiplos agentes ou sessões longas:** Esse registro reduz a perda de contexto.

### 7. Relação entre `progress.json` e conclusão real
* **`implemented` não é `done`:** Um status não significa necessariamente o outro.
* **Checagem manual pendente:** O progresso pode refletir que a implementação foi concluída, mas a validação final ainda não.
* **Por que distinguir:** Separa entrega técnica de aceite completo e evita encerrar algo que ainda depende de confirmação humana.

### 8. Fechamento da feature com link para evidências
* **Atualização para `done`:** Ocorre no progresso da feature quando a revisão manual termina e o resultado é aceito.
* **Ponto mais importante:** Não é apenas mudar o campo de status, mas associar a ele o link do relatório gerado.
* **Resultado:** O encerramento fica acompanhado da comprovação do que foi avaliado, preservando rastreabilidade de ponta a ponta.
