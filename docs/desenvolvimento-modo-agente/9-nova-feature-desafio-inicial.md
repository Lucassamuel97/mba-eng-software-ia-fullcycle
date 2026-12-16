# Módulo 9 - Nova feature - desafio inicial

## Sumário

- [Aula 1: Organizando documentações](#aula-1-organizando-documentações)

- [Aula 2: Assets estáticos e problemas relacionados no contrato](#aula-2-assets-estáticos-e-problemas-relacionados-no-contrato)

- [Aula 3: Geração de script de assets](#aula-3-geração-de-script-de-assets)

- [Aula 4: Implementando feature de upload](#aula-4-implementando-feature-de-upload)

- [Aula 5: Validando implementação](#aula-5-validando-implementação)

- [Aula 6: Executando simplify](#aula-6-executando-simplify)

- [Aula 7: AGENTS.md improver](#aula-7-agentsmd-improver)


## Aula 1: Organizando documentações

A nova feature, o **upload de vídeo**, começa pela **documentação como artefato de alinhamento**, e não pelo código. A aula separa a feature em **plano, Spec e Contract**, registra decisões operacionais como o **fire-and-forget sem retry** e discute **onde e quando publicar** a especificação. O recado é que o processo deve ser **proporcional** ao tamanho da equipe e ao impacto da feature, e que a geração por agente **não elimina a revisão humana**.

---

### 1. Documentação como artefato de alinhamento
* **Não começar pelo código:** Isso vale quando o objetivo é coordenar implementação, revisão e responsabilidade entre pessoas.
* **Artefatos inspecionáveis:** Transformar a ideia em documentos reduz a falsa sensação de progresso gerada por código iniciado sem acordo prévio sobre escopo e fluxo.
* **No upload de vídeo:** Documentar antes deixa explícito o que será construído, quais partes do sistema participam e quais decisões ainda precisam de validação humana.

### 2. Estrutura da feature com plano, Spec e Contract
* **Plano:** Organiza a intenção e o recorte do trabalho.
* **Spec:** Descreve a solução e o comportamento esperado.
* **Contract:** Explicita interfaces, integrações e expectativas operacionais que outras partes do sistema precisam respeitar.
* **Por que separar:** Evita que requisitos de negócio, desenho da solução e compromissos de integração fiquem misturados em um único texto difícil de revisar.

### 3. Fluxo da feature de upload de vídeo
* **Fluxo ponta a ponta:** O cenário precisa ser descrito assim porque a complexidade real da feature está na coordenação entre componentes.
* **Entrada e processamento:** O arquivo é solto na interface, enviado ao back-end e processado pelo FFmpeg em modo fire-and-forget.
* **Persistência e consulta:** O vídeo é salvo em storage local junto com o thumbnail e depois recuperado por uma rota que lista os uploads recentes, passando por use cases e pelo repositório do Prisma.
* **Ganho de documentar o caminho:** O time consegue discutir comportamento, dependências e riscos antes de abrir a implementação.

### 4. Fire-and-forget sem retry como decisão explícita
* **Decisão operacional:** Declarar que o processamento no FFmpeg é fire-and-forget e não possui retry não é detalhe de implementação.
* **O que afeta:** Confiabilidade, tratamento de falhas e expectativa de recuperação automática; por isso precisa aparecer cedo na documentação.
* **Sem esse registro:** O time pode assumir comportamentos diferentes e produzir implementações incompatíveis entre si.

### 5. Status da especificação no PRD
* **Feature pendente:** Se a especificação foi gerada, mas a implementação não começou, o status no PRD precisa comunicar exatamente isso.
* **O que o status mede:** Não apenas a existência de documento, mas a responsabilidade e o estágio real de execução.
* **Quando alterar:** Mudar o estado quando o desenvolvimento começa evita que documentação publicada em `main` seja interpretada como entrega em andamento ou já consolidada.

### 6. Publicar cedo em `main` ou subir junto com a implementação
* **Publicar cedo:** Torna a feature visível para todo o time e favorece alinhamento antecipado, especialmente em contextos maiores.
* **Subir junto com a implementação:** Reduz a exposição de rascunhos e pode simplificar o fluxo em equipes pequenas ou em trabalho mais individual.
* **Sem regra universal:** A escolha depende de como a equipe coordena descoberta, revisão e execução.

### 7. `main`, branch de desenvolvimento, branch isolada e worktree
* **O local comunica algo:** Onde a especificação vive indica o grau de estabilidade e compartilhamento esperado.
* **`main`:** Em muitos times é tratada como referência pública e, frequentemente, como reflexo do que está em produção; publicar ali exige cuidado com status e clareza.
* **Branch própria ou worktree:** Quando a feature ainda precisa de isolamento, permitem gerar, revisar e iterar sem contaminar a linha principal de trabalho.

### 8. Processo proporcional ao tamanho da equipe
* **Critério de crescimento:** O processo documental precisa crescer com o impacto da feature e com a quantidade de pessoas envolvidas.
* **Solo ou dupla:** Raramente precisam de um fluxo pesado para cada especificação, porque o custo de coordenação é baixo e a comunicação é direta.
* **Times maiores:** A documentação em branch principal, combinada com revisão e discussão, reduz ambiguidades e distribui contexto sem depender de conversas informais.

### 9. Features bloqueantes exigem mais cuidado documental
* **Redução de risco:** Quando uma feature é core e bloqueia outras, a documentação deixa de ser conveniência e passa a cumprir esse papel.
* **Upload como capacidade central:** Em uma plataforma de upload de vídeos, outras entregas dependem de ele existir e estar corretamente definido.
* **O que estabilizar antes:** Decisões de fluxo, armazenamento, listagem e processamento, para que o restante do sistema não avance sobre premissas frágeis.

### 10. Geração por agente não elimina revisão humana
* **O que o agente acelera:** A produção inicial dos artefatos, sem substituir validação técnica e alinhamento coletivo.
* **Ponto de partida:** Especificações geradas automaticamente nunca devem ser aceitas cegamente como verdade final.
* **O que continua necessário:** Revisão, iteração e eventualmente code review sobre os artefatos, para confirmar que a feature realmente deve ser construída daquele jeito.

## Aula 2: Assets estáticos e problemas relacionados no contrato

O `contract.md` também descreve a **infraestrutura mínima de teste**, e a dificuldade muda quando ele passa a exigir **arquivos reais no disco**, os **Static Inputs**. A aula usa o caso do vídeo **acima de 2 GB** para mostrar que nem todo requisito pode ser resolvido pela IA ou versionado no Git. A saída é **gerar o asset por script** e manter o binário no `.gitignore`.

---

### 1. Contrato como fonte de infraestrutura de teste
* **Além do comportamento funcional:** O `contract.md` explicita a infraestrutura mínima necessária para desenvolver e validar a feature.
* **`persistent state`:** Usuários, tokens de sessão e vídeos já cadastrados costumam ser simples de preparar, porque são registros persistidos no banco.
* **Onde o problema muda:** Quando o contrato passa a exigir arquivos reais no disco.
* **Nova dependência:** O contrato deixa de depender só de dados estruturados e passa a depender de assets estáticos reproduzíveis.

### 2. Static Inputs e o papel das fixtures de arquivo
* **O que são `Static Inputs`:** Arquivos concretos exigidos pelos testes e fluxos da feature.
* **Exemplos:** Um MP4 válido, um arquivo com formato não suportado, um vídeo com codec inválido e um arquivo acima do limite permitido.
* **Por que existem:** Certas validações só fazem sentido sobre artefatos reais: duração inspecionada por `ffprobe`, codec efetivo, extensão, estrutura do contêiner e tamanho em bytes.
* **Condição para executar o contrato:** Os arquivos precisam existir de forma previsível; sem isso, a feature fica especificada, mas não testável.

### 3. Nem todo requisito do contrato pode ser resolvido automaticamente pela IA
* **Onde a IA ajuda:** Na geração de alguns arquivos pequenos, como um MP4 válido usado como exemplo de upload, desde que o contrato deixe claro o que o arquivo precisa satisfazer.
* **Quando funciona melhor:** Quando o asset é barato de produzir e tem critérios objetivos, como formato e tamanho aproximado.
* **Limitação:** Aparece quando o arquivo é caro, grande demais ou sensível demais para ser criado de forma ingênua.
* **Risco:** Nesses casos, depender apenas da geração automática introduz incerteza operacional.

### 4. O caso crítico do arquivo acima de 2 GB
* **Exigência do teste:** Verificar o limite máximo de upload pede um arquivo que realmente ultrapasse o valor configurado, por exemplo mais de 2 GB.
* **Não commitar:** Esse asset aumenta drasticamente o custo de versionamento, clonagem e armazenamento.
* **Solução prática:** Tratar o arquivo grande como artefato gerado, não como artefato versionado.
* **Divisão de papéis:** O contrato continua exigindo o input, mas a equipe decide como materializá-lo durante o `test setup`.

### 5. Gerar assets grandes por script
* **Estratégia mais segura:** Um script de geração é indicado quando o arquivo é grande ou inconveniente para versionar.
* **O que o script oferece:** Documenta como produzir o asset e permite recriá-lo sempre que o ambiente for montado, com reprodutibilidade e sem binários pesados no repositório.
* **No vídeo `oversized`:** O script gera o arquivo localmente, e o resultado fica fora do versionamento.
* **Efeito:** O contrato continua atendido sem transformar o repositório em depósito de mídia.

### 6. Git ignore e fronteira entre código e artefato
* **Separação clara:** Colocar o vídeo gerado no `.gitignore` distingue código-fonte de artefato temporário de teste.
* **O que fica versionado:** O script, porque expressa a regra de construção; o binário final não precisa permanecer no histórico.
* **Ganho:** Reduz ruído no repositório e evita commits acidentais de arquivos enormes.
* **Manutenção do ambiente:** A equipe sabe exatamente o que deve ser recriado e o que deve ser compartilhado.

### 7. Dependências externas já disponíveis não são o foco do problema
* **`ffmpeg` e `ffprobe`:** Entram como dependências externas do fluxo, mas o ponto central não é instalá-las nem explicá-las novamente.
* **Problema real:** Fornecer inputs compatíveis com o contrato para que essas ferramentas possam validar duração, codec e estrutura do vídeo.
* **Ordem de dependência:** A ferramenta externa só se torna útil quando os assets estáticos corretos já existem.
* **Dificuldade prática:** Está menos na ferramenta e mais na preparação dos arquivos certos.

### 8. Não existe "almoço grátis" em features dependentes de arquivos reais
* **Decisões obrigatórias:** Features que operam sobre mídia, datasets ou outros binários exigem definir origem, geração, armazenamento e versionamento dos insumos.
* **Em software de IA:** Não é aceitável pedir que a IA crie datasets aleatórios sem critérios, porque o teste deixa de ser confiável e reproduzível.
* **No upload de vídeo:** Validar formato, codec e limite de tamanho exige exemplos concretos que satisfaçam essas condições.
* **Síntese:** O contrato define a necessidade; a engenharia define a estratégia operacional para cumpri-la.

## Aula 3: Geração de script de assets

Esta aula cria o **script avulso** que gera o vídeo de 2 GB sob demanda, usando um **arquivo esparso** produzido com `dd`. Mostra como conferir o resultado comparando `ls` e `du` e aponta o **limite da técnica** quando o upload realmente acontece. O script passa a integrar o **harness**: é registrado em `AGENTS.md` e fica no **branch da feature**, separado da documentação estável em `main`.

---

### 1. Fixtures grandes fora do controle de versão
* **Arquivos pequenos:** Podem ser versionados sem custo relevante.
* **Vídeo de 2 GB:** Introduz problemas de repositório, sincronização e armazenamento.
* **Solução:** Manter apenas os artefatos leves no controle de versão e gerar o arquivo grande sob demanda.
* **Ganho:** Preserva a reprodutibilidade dos testes sem inflar o projeto com binários desnecessários.

### 2. Script avulso como parte da especificação da feature
* **Inputs no contrato:** Quando a feature depende de inputs estáticos específicos, eles precisam aparecer no contrato técnico da implementação.
* **Exigência nova:** Além de samples menores e referências de thumbnail, surge um script separado para gerar `oversize-video.mp4` fora do repositório.
* **Papel do script:** Vira parte do setup operacional da feature, não apenas um detalhe de infraestrutura.

### 3. Arquivo esparso com `dd`
* **O que é:** Um arquivo esparso representa um tamanho lógico grande sem ocupar blocos proporcionais em disco.
* **Como criar:** Com `dd` e `seek`, o tamanho reportado é de 2 GB, embora o consumo físico seja próximo de zero.
* **Utilidade:** Testar validações baseadas em metadado de tamanho sem armazenar um vídeo real desse porte.

### 4. `ls` versus `du` na validação do resultado
* **O que distinguir:** A verificação do arquivo oversized depende de separar tamanho aparente de uso real em disco.
* **`ls -lh`:** Mostra o tamanho lógico do arquivo.
* **`du -h`:** Mostra os blocos efetivamente alocados no file system.
* **O que a diferença confirma:** O script gerou um artefato grande para o sistema, mas barato para o disco.

### 5. Limite da técnica no upload real
* **O que resolve:** O problema de armazenamento local.
* **O que não resolve:** O custo de transmissão quando o upload realmente ocorre.
* **Por quê:** Se a aplicação valida o tamanho a partir do fluxo enviado, os dados ainda precisam trafegar como stream para que o servidor observe o metadado e processe a entrada.
* **Conclusão:** A técnica é excelente para fixture local, mas exige atenção ao comportamento do pipeline de upload.

### 6. Harness para agentes em domínio específico
* **Harness neste contexto:** Conjunto de instruções, scripts e referências que evita que o agente fique perdido durante a implementação.
* **O que muda:** A documentação e o fluxo técnico já definidos são estendidos com um script operacional que o agente executa quando precisa de um arquivo acima de 2 GB.
* **Sem esse suporte:** A automação tende a falhar justamente nas partes menos triviais do domínio.

### 7. Registro do script em `AGENTS.md`
* **Criar não basta:** O agente precisa saber que o script existe e quando usá-lo.
* **Onde documentar:** O caminho do gerador da fixture oversized entra, de forma curta e objetiva, em `AGENTS.md` ou no arquivo equivalente usado pelo ambiente.
* **Efeito:** A anotação transforma conhecimento implícito em instrução executável para testes futuros.

### 8. Separação entre `main` e branch da feature
* **Em `main`:** Pode ser publicada a documentação consolidada.
* **No branch da feature:** Permanecem isolados os scripts e as mudanças de implementação.
* **Ganho:** Reduz ruído no histórico principal e deixa claro o que é especificação estável e o que ainda está em desenvolvimento.
* **Na fixture oversized:** A ideia e o contrato podem entrar antes, mas a materialização técnica fica restrita ao branch `feature-03`.

## Aula 4: Implementando feature de upload

A feature de upload é implementada por agentes, e o que mais pesa é o **harness** em volta da ferramenta, não o plugin ou framework usado. O `contract.md` passa a orientar a verificação entre **subagentes** de implementação e de avaliação, com liberdade para **interromper o fluxo** quando o erro se repete. Um relatório todo aprovado indica **conformidade processual**, mas não substitui a **revisão humana** do resultado.

---

### 1. Harness como camada principal de execução
* **O que define:** Como a implementação e a avaliação são orquestradas entre agentes, o que pesa mais do que o nome do plugin ou do framework.
* **Ferramentas variam no formato:** Codex, Claude Code, Open Code ou outras; a diferença relevante está no processo montado em volta delas.
* **Onde está o valor:** Quando o fluxo depende de contrato, fases de validação e interrupção controlada para correção, está na engenharia do processo, não na interface da ferramenta.

### 2. Skills customizadas e contrato como critério de qualidade
* **Novo papel do `contract.md`:** Deixa de ser apenas documentação e passa a orientar a verificação entre agentes.
* **Por que customizar skills:** Fluxos genéricos não cobrem igualmente bem projetos com restrições específicas, como validações contratuais entre implementação e avaliação.
* **Limite da automação pronta:** Se o critério principal é aderência ao contrato, ela pode ser insuficiente mesmo com recursos avançados, como workflows ou superpowers.

### 3. Interromper o fluxo para corrigir o agente
* **Pipeline não é intocável:** A implementação assistida por agentes precisa admitir interrupção quando o sistema entra em padrões repetidos de erro.
* **O que ajustar:** Parar a execução para corrigir o agente, a skill ou o ambiente evita desperdiçar contexto, tempo e custo na mesma falha.
* **Arquitetura aplicada ao fluxo:** Esse controle faz parte de arquitetura de software aplicada ao desenvolvimento, porque transforma tentativa e erro em aprendizado operacional.

### 4. Subagentes e isolamento da janela de contexto
* **Menos pressão no contexto:** Subagentes aliviam a janela principal e separam responsabilidades dentro do fluxo.
* **Papéis paralelos:** Um agente pode implementar a feature enquanto outro avalia, sem misturar raciocínios, logs e artefatos no mesmo espaço de execução.
* **Ganho:** Melhora a rastreabilidade e permite inspecionar etapas específicas, como a avaliação da parte 3, sem perder o controle do processo maior.

### 5. Implementação seguida de avaliação estruturada
* **Ciclo `implement feature`:** Produz uma primeira entrega, que só ganha valor real depois de passar por um evaluator.
* **O que o evaluator faz:** Realiza o dispatching da etapa de verificação, confere fases, checa aderência ao contrato e consolida um relatório.
* **Status possíveis:** `clean`, `fail`, `block` ou necessidade de revisão manual.
* **Inspeção humana:** Itens aprovados indicam conformidade processual; ainda é preciso validar se o resultado corresponde à intenção de produto e de interface.

### 6. Avaliação automatizada com arquivos temporários e Playwright CLI
* **Como verifica o upload:** O evaluator cria arquivos temporários para confirmar o comportamento do fluxo e aciona o Playwright CLI para executar testes.
* **Além da leitura estática:** A avaliação também observa efeitos concretos da implementação.
* **Por que é útil em upload:** Valida a integração entre interface, envio de arquivo e resposta do sistema.

### 7. Escolha do modelo no evaluator
* **Nem sempre o mais caro:** O evaluator não precisa usar sempre o modelo mais caro ou mais inteligente disponível.
* **Tarefas de checklist:** Em conferência de critérios e leitura de resultados, modelos mais baratos podem entregar velocidade melhor com custo menor de tokens.
* **Decisão de engenharia operacional:** Usar capacidade máxima em toda etapa pode degradar o tempo de execução sem ganho proporcional de qualidade.

### 8. Maturidade do projeto reduz atrito operacional
* **Esforço inicial:** Não está em programar a feature, mas em estabilizar testes, assets, scripts, ambiente e CI/CD.
* **Com a infraestrutura madura:** Os ajustes grosseiros diminuem e o fluxo com agentes fica mais previsível e fluido.
* **Ganho de escala:** Criar o "framework em volta do Hello World" custa mais no começo, mas reduz fricção nas próximas entregas.

### 9. Aprovação automática não substitui revisão de resultado
* **O que o relatório indica:** 19 itens aprovados e atributos de qualidade em estado `clean` mostram que o processo executou corretamente os critérios definidos.
* **O que não garante:** Que a solução final corresponda ao que se imaginava, especialmente quando a especificação foi gerada de forma mais automática ou a referência visual não foi detalhada o suficiente.
* **Validação final:** Precisa comparar implementação, documentação, design esperado e pull request gerada.

## Aula 5: Validando implementação

A validação de uma **entrega parcial** parte do **contrato**: nesta etapa, o upload deve permanecer em `validando`, e isso é o resultado esperado, não uma falha. A aula percorre o **teste manual** no sistema em execução e mostra que a evidência mais forte é a **persistência dos artefatos** na pasta `uploads`. A **PR** reúne essas evidências, e a decisão de merge continua sendo **humana**.

---

### 1. Contrato como critério de verdade
* **Ponto de partida:** A validação de uma entrega parcial começa pelo contrato, não pela interface.
* **Comportamento correto nesta etapa:** Não é concluir todo o processamento, mas permanecer em `validando`, conforme definido anteriormente.
* **O que isso evita:** Interpretar como falha o resultado esperado para um recorte incompleto da feature.
* **Regra:** Quando a implementação corresponde ao escopo combinado, o contrato vale mais do que a expectativa intuitiva de "ver tudo pronto".

### 2. Validação em ambiente publicado
* **O que significa:** Conferir a entrega no sistema em execução, usando a URL real exposta pelo processo.
* **Fluxo operacional:** Identificar a porta da web, abrir a tela de login, autenticar com um usuário válido e acessar a área de upload em `/app`.
* **Por que importa:** Confirma a integração real entre front-end e back-end, em vez de apenas sugerir que o código parece correto localmente.
* **Evidência comportamental:** O sistema aceita a navegação, autentica e permite iniciar o upload.

### 3. Upload manual como prova funcional
* **Para que serve:** Verificar se a feature entregue realmente aceita um arquivo e registra o estado correspondente.
* **O que observar:** Ao arrastar um arquivo para a interface, o ponto principal é confirmar que o item entra no sistema e passa a exibir `validando`, não observar um fluxo completo de mídia.
* **Sucesso parcial:** Se o contrato prevê a permanência nesse estado, o resultado não é pendência acidental.
* **Leitura correta:** Depende de comparar o que apareceu na tela com o que foi prometido no escopo.

### 4. Evidência visual não substitui persistência
* **Sinais úteis, mas insuficientes:** Um thumbnail que aparece ou desaparece após atualizar a página não encerra a validação.
* **Por quê:** A interface pode refletir estados transitórios, cache, comportamento incompleto ou integração ainda parcial com etapas futuras.
* **Confirmação mais forte:** Vem da persistência real dos artefatos gerados.
* **Indício × evidência:** Em uma feature de upload, ver algo na tela é indício; encontrar os arquivos corretos no disco é evidência operacional.

### 5. Inspeção manual da pasta `uploads`
* **Prova concreta:** A pasta `uploads` mostra que o sistema persistiu os artefatos esperados.
* **O que procurar:** Pelo menos dois resultados: o arquivo de vídeo enviado, como o `.mkv`, e o thumbnail correspondente ao upload realizado.
* **Atenção a resíduos:** Pode existir um thumbnail de teste produzido por automações anteriores, como o evaluator; é preciso distinguir os artefatos do teste atual.
* **Objetivo:** Não é apenas "ver arquivos", mas relacionar cada arquivo ao comportamento observado na interface.

### 6. Artefatos persistidos e interpretação correta
* **O que são:** Resultados materiais da execução da feature: arquivos gravados, thumbnails gerados e demais saídas que permanecem após a interação do usuário.
* **Por que importam:** Sobrevivem à atualização da página e permitem validar que houve efeito real no sistema.
* **Coerência entre tela e disco:** Existe quando o upload aparece como `validando` e os arquivos correspondentes estão em `uploads`.
* **Conclusão sustentada:** Essa combinação mostra que a entrega aderiu ao escopo parcial implementado.

### 7. PR como pacote de validação
* **Mais que juntar commits:** A pull request consolida as evidências da entrega.
* **O que uma PR bem formada reúne:** Critérios de aceitação, processo de implementação, artefatos utilizados e histórico de commits.
* **O que permite revisar:** Não só o código, mas também a justificativa da solução, em um pacote rastreável para a revisão humana final antes do merge.
* **Efeito no merge:** Deixa de ser um ato de confiança cega e passa a ser uma decisão baseada em evidências.

### 8. Revisão humana final e fechamento da entrega
* **Decisão humana:** Continua necessária mesmo com automação, ambiente funcional e PR pronta.
* **O que verificar:** Se o comportamento corresponde exatamente ao recorte prometido: upload funcionando, status em `validando` e arquivos persistidos em disco.
* **Fechamento:** Se as evidências batem com o contrato, a entrega está correta para esta fase e a branch pode ser encerrada após o merge.
* **O que isso evita:** Cobrar da implementação atual responsabilidades que pertencem a features futuras.

## Aula 6: Executando simplify

O `simplify` entra perto do fim da implementação como etapa de **refino estrutural**: melhora a qualidade interna do código sem alterar o objetivo funcional da feature. A revisão é feita por **agentes especializados** sobre o diff, dentro dos limites impostos pelos **gates**, que são **determinísticos**. A aula recomenda **sessão nova** para essa etapa, valoriza a decisão de **não mudar** e fecha com o registro do **aprendizado operacional**.

---

### 1. Papel do `simplify` no fluxo de entrega
* **Quando rodar:** Perto do fim da implementação, antes do fechamento da branch.
* **O que procura:** Oportunidades de simplificação, extração, agrupamento e redução de duplicação, sem alterar o objetivo funcional da feature.
* **Mudança de foco:** No fluxo de upload já validado, a atenção sai do comportamento de negócio e vai para a qualidade interna do código.
* **Passo recorrente:** Funciona como acabamento técnico antes de novos commits finais ou da consolidação da pull request.

### 2. Revisão automatizada por múltiplos agentes
* **Agentes especializados:** A simplificação pode ser precedida por uma revisão distribuída, em que cada agente observa aspectos como eficiência, reuso e simplificação.
* **Foco no diff:** Em vez de analisar o código de forma genérica, os agentes procuram melhorias localizadas no que acabou de ser alterado.
* **Ganho:** Reduz o escopo da revisão e aumenta a chance de encontrar ajustes concretos, como código duplicado ou métodos sem utilidade.
* **Exemplo:** A detecção de um `dead update method` no `video repository` sinaliza código potencialmente removível ou refatorável.

### 3. `Simplify` como etapa acoplável ao agente de desenvolvimento
* **Instrução de fechamento:** O `simplify` pode ser incorporado ao próprio agente que implementa a feature.
* **Sem depender de plugin:** A decisão automatiza o hábito de revisar a estrutura do código, mas não precisa ficar presa a um plugin específico.
* **Ponto central:** É o comportamento esperado do agente: depois de implementar, ele também tenta melhorar a forma do código.
* **Efeito:** O processo fica mais previsível e depende menos de revisão manual para ajustes mecânicos.

### 4. Gates como limite arquitetural
* **Função:** Impedem que a simplificação ultrapasse os limites arquiteturais aceitos pelo projeto.
* **Por que são necessários:** Um simplificador pode propor mudanças que alteram a organização do código além do desejado; testes e validações automáticas são barreiras objetivas contra desvios.
* **Quando o gate falha:** A refatoração deixa de ser apenas "mais elegante" e passa a ser inválida para aquele contexto.
* **Resultado:** É possível aceitar agressividade na busca por simplificação sem perder controle sobre o padrão da base.

### 5. Determinismo e amadurecimento das convenções
* **Com o amadurecimento:** As convenções internas ficam mais explícitas e o agente tende a se desviar menos.
* **Valor do gate:** Pequenos desvios ainda podem surgir, e o gate é determinístico: não negocia com interpretações subjetivas sobre estilo ou intenção.
* **Regra simples:** Se a mudança fere uma restrição codificada, ela é barrada.
* **Estabilidade:** A decisão final deixa de depender apenas do julgamento do modelo.

### 6. Isolamento de contexto para simplificação
* **Nova sessão:** Criar uma sessão própria para a simplificação melhora a qualidade do contexto fornecido ao agente.
* **Risco de herdar sessão:** Mesmo com subagentes em janelas separadas, uma sessão anterior pode carregar ruído, instruções antigas ou decisões que já não são relevantes.
* **Ganho da limpeza:** Concentra o agente no diff atual e nas regras vigentes.
* **Quando ajuda mais:** Quando a implementação passou por várias interações longas.

### 7. Refatorar também inclui decidir não mudar
* **Justificar o que fica:** Uma boa etapa de simplificação não apenas altera código; também explica o que não vale a pena alterar.
* **Resultado útil:** Não é "mudar o máximo possível", mas deduplicar, reutilizar e simplificar apenas onde o ganho compensa.
* **Parte da revisão técnica:** Quando o agente encontra um ponto e decide não mexer, a justificativa entra na revisão.
* **Efeito:** Evita refatorações cosméticas e preserva mudanças proporcionais ao benefício real.

### 8. Aprendizado operacional e atualização de `CLAUDE.md` e `AGENTS.md`
* **O que capturar:** O que o agente aprendeu, onde teve dificuldade e quais instruções poderiam evitar problemas futuros.
* **Onde consolidar:** Em arquivos operacionais como `CLAUDE.md` e `AGENTS.md`, já usados como suporte ao trabalho dos agentes.
* **Tipo de registro:** Ajustes finos no processo, como prompts melhores, restrições mais claras e verificações adicionais.
* **Ciclo:** Cada rodada de simplificação alimenta a próxima com contexto mais preciso.

## Aula 7: AGENTS.md improver

Esta aula usa o que aconteceu na sessão para melhorar o `AGENTS.md`: onde o agente travou, **faltou alguma informação**. O plugin **Claude MD Improver** acelera essa revisão com score, problemas e diffs sugeridos, mas exige **curadoria humana**, porque sugestão automática não é instrução obrigatória. A estratégia é a **atualização incremental**, incorporando a cada feature apenas o que provou utilidade.

---

### 1. Artefatos do processo de avaliação
* **O que o processo de eval pode produzir:** Screenshots por critério de aceitação, relatório de execução, quality gates e referências ao persistent state usado durante a validação.
* **No fluxo de upload:** Permite verificar que um teste rejeitado, como o de tamanho de arquivo, foi capturado também pela interface gráfica e não apenas pelo back-end.
* **Por que aumenta a confiança:** Conecta comportamento observado, critérios de aceitação e insumos usados pelo agente.

### 2. Aprendizado operacional a partir da sessão
* **Mais que gerar código:** Uma sessão de desenvolvimento também revela onde o agente travou e quais instruções estavam ausentes ou ambíguas.
* **Pergunta útil:** Quando o agente "sofre", qual informação faltou para ele prosseguir com segurança?
* **Onde registrar:** A resposta pode ser consolidada no `AGENTS.md`, para que a próxima iteração herde esse contexto e repita menos erros.

### 3. Plugin `Claude MD Improver`
* **O que faz:** Inspeciona o código e o `CLAUDE.md` da sessão para sugerir melhorias que possam prevenir falhas futuras.
* **Camada auxiliar:** Apoia o processo manual de reflexão: identifica lacunas, propõe ajustes e apresenta um diagnóstico com score, problemas e diffs sugeridos.
* **Valor:** Não está em decidir pelo desenvolvedor, mas em acelerar a descoberta de pontos fracos na documentação operacional.

### 4. Sugestões automáticas exigem curadoria humana
* **Não é obrigatório aceitar:** Sugestão automática não é instrução obrigatória.
* **Tendência à verbosidade:** Esses revisores podem empurrar o arquivo para um detalhamento sem ganho proporcional, especialmente quando o projeto ainda não precisa daquela informação.
* **Critério:** Se a ausência da instrução não causou problema real na execução, adicionar mais texto pode só aumentar ruído e custo cognitivo.

### 5. Score e diagnóstico não substituem julgamento
* **Sinalizador, não verdade:** O score do plugin, como uma grade B, não é uma medida objetiva da qualidade do `AGENTS.md`.
* **Itens marcados como faltantes:** `npm test`, health endpoint ou descrições detalhadas de portas dinâmicas precisam ser avaliados no contexto do estágio atual do projeto.
* **Boa documentação operacional:** Não é a que maximiza checklist, e sim a que melhora a execução do agente com o menor excesso possível.

### 6. Ajustes úteis: comandos, quality checks e logs
* **Alto valor prático:** Algumas recomendações se destacam porque reduzem ambiguidade operacional.
* **Exemplos:** Incluir atalhos como `npm run gates`, corrigir typos, registrar checks como `tsc`, `eslint` e `depcruise` e explicitar a localização de logs.
* **Efeito no agente:** Ele valida o sistema com menos tentativa e erro.
* **Diferença para detalhes desnecessários:** Esses ajustes melhoram discoverability e depuração sem inflar demais o arquivo.

### 7. `AGENTS.md` como memória de trabalho do sistema
* **Guia de continuidade:** O `AGENTS.md` treina o próximo agente e a próxima iteração.
* **Memória acumulativa:** Cada revisão bem escolhida transforma dificuldade observada em instrução reutilizável.
* **Efeito prático:** Reduz a dependência de contexto humano implícito e torna o fluxo mais previsível quando múltiplos agentes entrarem em cena.

### 8. Atualização incremental em vez de documentação total
* **Estratégia mais eficiente:** Revisar o arquivo a cada feature e incorporar apenas o que provou utilidade, sem aceitar toda sugestão imediatamente.
* **O que o ciclo evita:** Tanto documentação insuficiente quanto documentação inchada.
* **Na orquestração paralela com subagentes:** Essa disciplina fica ainda mais importante, porque instruções excessivas e pouco precisas escalam confusão em vez de coordenação.
