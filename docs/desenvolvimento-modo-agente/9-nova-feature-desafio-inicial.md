# Módulo 9 - Nova feature - desafio inicial

## Sumário

- [Aula 1: Organizando documentações](#aula-1-organizando-documentações)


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
