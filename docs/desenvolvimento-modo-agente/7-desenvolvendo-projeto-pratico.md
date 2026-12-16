# Módulo 7 - Desenvolvendo projeto prático

## Sumário

- [Aula 1: PRD Writer e Tracking](#aula-1-prd-writer-e-tracking)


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
