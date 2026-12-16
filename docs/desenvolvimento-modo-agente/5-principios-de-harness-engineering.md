# Módulo 5 - Princípios de Harness Engineering

## Sumário

- [Aula 1: Princípios e Ambiente](#aula-1-princípios-e-ambiente)

- [Aula 2: Orquestração de subagentes](#aula-2-orquestração-de-subagentes)


## Aula 1: Princípios e Ambiente

Estabelece o primeiro princípio do módulo: o **ambiente de execução** influencia o resultado tanto quanto, e muitas vezes mais do que, o **modelo**. Modelos melhores reduzem a rigidez necessária, mas não eliminam a necessidade de estrutura, e pedir que o modelo **"tente melhor"** não corrige um ambiente mal especificado. O modelo fornece capacidade; o **harness** a converte em comportamento útil.

---

### 1. Ambiente antes do modelo
* **Peso do ambiente:** O ambiente de execução influencia o resultado tanto quanto, e muitas vezes mais do que, o modelo em si.
* **Modelo é necessário, mas não suficiente:** Sem capacidade ele não executa bem a tarefa, mas só isso não produz um sistema utilizável.
* **De onde vem o desempenho real:** De quão bem o contexto, as restrições e as condições de operação foram organizados.
* **Modelo forte, ambiente fraco:** Em sistemas agentes, essa combinação ainda produz resultados fracos.

### 2. Melhoria de modelo não elimina a necessidade de estrutura
* **Menos restrições explícitas:** Modelos melhores inferem mais contexto e lidam melhor com ambiguidades.
* **O ambiente continua importante:** A evolução apenas reduz parte da rigidez necessária para orientar a execução.
* **Complementares:** Capacidade do modelo e qualidade do ambiente não competem entre si.
* **Ganho desperdiçado:** Com o ambiente mal especificado, o avanço do modelo não se converte integralmente em resultado.

### 3. Custo, tempo e qualidade de entrega
* **Parece pronto, mas pode não funcionar:** Entregas rápidas e baratas podem gerar algo que parece uma feature pronta, sem garantia de funcionamento real.
* **Contraste citado:** Uma execução de 20 minutos, com custo de 9 dólares, diante de outra com mais tempo e mais gasto, mostra que velocidade isolada pode produzir um sistema inferior ou até quebrado.
* **Mais investimento na condução:** O resultado tende a incluir funcionamento correto e melhor UX.
* **Falsa eficiência:** É o que costuma resultar de otimizar apenas custo e latência sem controlar a qualidade do ambiente.

### 4. UX como critério avaliável
* **Mais que aparência:** UX envolve um sistema funcional, utilizável e alinhado a critérios de qualidade perceptível.
* **Critérios explícitos:** Podem ser usados até para pedir que uma IA avalie o que está "bonito" ou "feio" segundo parâmetros definidos.
* **Subjetivo operacionalizável:** Uma noção subjetiva se torna parcialmente operacionalizável dentro do processo.
* **Consequência:** O ambiente também inclui a forma como a qualidade é medida.

### 5. Ambiente subespecificado limita o agente
* **Causa do progresso lento:** Pode não ser incapacidade do modelo, mas falta de especificação do ambiente.
* **Caso do Codex:** O problema não era simplesmente competência insuficiente da ferramenta, e sim ausência de definição adequada das condições de trabalho.
* **O que o agente precisa:** Fronteiras, contexto e critérios claros para operar com consistência.
* **Sem isso:** As falhas se repetem, porque o sistema não sabe exatamente o que caracteriza sucesso.

### 6. "Try harder" não corrige falhas estruturais
* **Esforço × estrutura:** Mandar o modelo "tentar melhor" atua no esforço, mas não na estrutura que orienta a execução.
* **Erro repetido com mais custo:** É o efeito de insistir no mesmo processo quando a falha vem de contexto incompleto, critérios vagos ou organização ruim do harness.
* **Correção efetiva:** Domar o ambiente, ou seja, especificar melhor, organizar melhor e reduzir ambiguidades.

### 7. Harness como principal determinante do resultado
* **Dependência do harness:** O resultado final de um sistema agente depende fortemente do harness usado para enquadrar a execução.
* **O que isso inclui:** Como o ambiente foi organizado, quais critérios foram definidos e como o trabalho foi conduzido até a entrega.
* **Mesmo modelo, resultados diferentes:** Grandes diferenças de qualidade entre execuções podem surgir sem trocar de modelo.
* **Síntese:** O modelo fornece capacidade; o harness converte essa capacidade em comportamento útil.

## Aula 2: Orquestração de subagentes

Defende começar pelo **harness padrão**, que já coordena subagentes, em vez de montar workflows complexos antes da hora, o que seria **otimização prematura**. O **paralelismo** só compensa com tarefas bem especificadas e delimitadas, apoiado em recursos como **fork de contexto**, **sessões separadas com arquivos** e **WorkTrees**. A decisão de orquestrar mais deve partir da **dor real do processo**.

---

### 1. Harness como orquestrador padrão
* **Por onde não começar:** Pela construção de workflows complexos, troca constante de modelos ou encadeamentos artificiais entre agentes.
* **Coordenação já existente:** Ferramentas de harness como Claude Code e Codex já executam boa parte dela automaticamente, inclusive decidindo quando lançar subagentes.
* **Custo de forçar o paralelismo:** Costuma aumentar tempo, custo e complexidade sem ganho proporcional.
* **Ponto de partida:** Assumir que o harness padrão já resolve uma grande parte do problema.

### 2. Otimização prematura em sistemas com agentes
* **O que é:** Criar uma engenharia sofisticada de subagentes antes de validar a entrega do software.
* **Alternativa mais simples:** Em muitos casos, um modelo mais capaz resolveria o problema com menos esforço do que um arranjo elaborado de agentes especializados.
* **Overhead de contexto:** Um agente precisa repassar informações para outro, que por sua vez depende de mais transferência e coordenação.
* **Duplicação:** Se o harness já faz isso internamente, reimplementar o mecanismo só piora o processo.

### 3. Paralelismo exige especificação clara
* **Condição:** Executar agentes em paralelo só faz sentido quando as tarefas têm fronteiras, critérios e objetivos claros.
* **Sem especificação:** O paralelismo vira desorganização, porque os agentes não sabem exatamente o que produzir nem como suas saídas se relacionam.
* **O que é orquestrar:** Distribuir responsabilidades específicas, não disparar vários agentes em uma única sessão esperando que o sistema se organize sozinho.
* **Previsibilidade:** Depende mais da qualidade da decomposição do trabalho do que da quantidade de agentes em execução.

### 4. Desenvolvimento de software é verificável por etapas
* **Não é um comando único:** O trabalho não acontece de uma vez, com o sistema pronto no final.
* **Quem verifica as etapas:** Avaliações automatizadas, os próprios agentes e também o usuário final.
* **Limite das cadeias enormes:** Essa natureza reduz o valor de estratégias que tentam "atualizar o mundo" de uma vez só com muitos subagentes.
* **Orquestração útil:** É a que acompanha a natureza **incremental e verificável** do desenvolvimento.

### 5. Fork de contexto em subagentes
* **Como funciona:** Um subagente pode operar a partir de um fork do contexto pai, em vez de começar do zero.
* **Herança:** Recebe dados já presentes na sessão anterior e continua o trabalho a partir desse estado inicial.
* **Ganho:** Reduz a necessidade de reconstruir contexto manualmente a cada delegação.
* **Reforço do princípio:** A ferramenta já oferece estruturas internas de coordenação que não precisam ser reimplementadas externamente.

### 6. Sessões separadas com persistência por arquivos
* **Recurso teammate do Claude:** Agentes podem trabalhar em sessões separadas e se comunicar por meio de arquivos gerados entre eles.
* **Persistência de estado:** Não depende de uma conversa contínua entre agentes, mas de artefatos compartilhados que carregam a informação necessária.
* **Vantagem:** A comunicação fica mais controlável e explícita, especialmente quando o processo precisa ser auditável ou retomado depois.
* **Condição:** Só funciona bem quando o fluxo de troca de arquivos está alinhado com responsabilidades bem definidas.

### 7. Isolamento com WorkTrees
* **O que permitem:** Executar subagentes em ambientes isolados, cada um com seu próprio espaço de trabalho.
* **Quando ajudam:** Quando múltiplas frentes precisam evoluir sem interferência direta entre si.
* **O que não resolvem:** A necessidade de coordenação conceitual; com tarefas ambíguas ou muito interdependentes, o isolamento apenas desloca a complexidade para a integração posterior.
* **Onde está o benefício:** Quando cada subagente atua sobre uma parte claramente delimitada do trabalho.

### 8. Quando vale usar muitos subagentes
* **Bom caso:** Tarefas extremamente repetitivas, como refatorar trechos equivalentes de um codebase.
* **Por que compensa:** A divisão do trabalho é clara, o risco de conflito é menor e o ganho de throughput tende a compensar a coordenação adicional.
* **Caso arriscado:** Tarefas muito diferentes no mesmo contexto, como usar um modelo para planejar e outro para executar em uma cadeia complexa, aumentam bastante a chance de confusão operacional.
* **Regra:** Quanto mais heterogênea a tarefa, maior deve ser o cuidado com a orquestração.

### 9. Critério prático de decisão
* **Ponto real de dor:** A decisão depende de latência, custo, repetição, capacidade do modelo ou forma de cobrança.
* **Regime de cobrança:** Se o ambiente cobra por tokens, assinatura ou outro regime operacional, o desenho da execução precisa considerar esse custo.
* **Escolha madura:** Não reinventar a roda, mas identificar onde o processo falha e aplicar coordenação adicional apenas onde ela produz ganho concreto.
* **O que define o resultado:** O tipo de trabalho delegado aos subagentes determina se haverá aceleração ou apenas complexidade extra.
