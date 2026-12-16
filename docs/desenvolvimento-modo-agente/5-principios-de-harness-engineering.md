# Módulo 5 - Princípios de Harness Engineering

## Sumário

- [Aula 1: Princípios e Ambiente](#aula-1-princípios-e-ambiente)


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
