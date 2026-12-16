# Módulo 9 - Nova feature - desafio inicial

## Sumário

- [Aula 1: Organizando documentações](#aula-1-organizando-documentações)

- [Aula 2: Assets estáticos e problemas relacionados no contrato](#aula-2-assets-estáticos-e-problemas-relacionados-no-contrato)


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
