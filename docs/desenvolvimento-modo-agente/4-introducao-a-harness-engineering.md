# Módulo 4 - Introdução a Harness Engineering

## Sumário

- [Aula 1: Introdução e o que esperar](#aula-1-introdução-e-o-que-esperar)

- [Aula 2: O que é Agent Harness](#aula-2-o-que-é-agent-harness)


## Aula 1: Introdução e o que esperar

Aula de **abertura** do módulo. Apresenta **Harness Engineering** como a prática de criar **limites e condições de execução** para que o modelo opere em um ambiente mais controlado. Como a IA é **probabilística**, o objetivo não é obediência absoluta, e sim **reduzir desvios** e tornar o resultado **testável**, o que dá segurança para integrar o modelo ao fluxo de desenvolvimento.

---

### 1. Harness Engineering
* **Definição:** Prática de criar limites e condições de execução para que um modelo opere dentro de um ambiente mais controlado.
* **Objetivo:** Não é "melhorar a inteligência" do modelo de forma abstrata, mas reduzir o espaço para desvios e aumentar a aderência entre o que foi pedido e o que será produzido.
* **Por que importa:** No desenvolvimento em modo agente, a qualidade do resultado depende tanto do modelo quanto das restrições e estruturas ao redor dele.
* **Função permanente:** O nome pode variar ao longo do tempo, mas a função central continua sendo dar **forma operacional ao comportamento esperado**.

### 2. Controle de comportamento em projetos reais
* **Dois cenários:** O controle precisa funcionar tanto em projetos com codebase existente quanto em projetos iniciados do zero.
* **Mesmo problema:** Fazer o modelo seguir instruções com consistência suficiente para produzir código e comportamentos alinhados ao objetivo do projeto.
* **Papel das estratégias de harness:** Orientar a execução, reduzir respostas fora do escopo e evitar que o agente tome caminhos não desejados.
* **Liberdade sem estrutura:** Quanto maior ela for, maior a chance de o modelo divergir do que foi solicitado.

### 3. IA como sistema probabilístico
* **Sem garantia total:** Não há aderência perfeita e repetível em 100% dos casos.
* **Instrução clara não basta:** O resultado ainda depende de distribuições de probabilidade e de escolhas internas do modelo durante a geração.
* **Problema central:** Não é exigir obediência absoluta, e sim construir mecanismos que diminuam a **variabilidade indesejada**.
* **Resposta prática:** Harness Engineering surge exatamente para lidar com essa limitação estrutural.

### 4. Minimização de desvios
* **O que é desvio:** Qualquer produção de código ou comportamento que se afasta do que foi solicitado.
* **Como o harness atua:** Impõe limites, contexto e condições que tornam a saída mais previsível.
* **Incerteza reduzida, não eliminada:** A natureza probabilística continua presente, mas com menos influência no resultado final.
* **Em termos de engenharia:** Trata-se de trocar improvisação por **controle operacional**.

### 5. Testabilidade e segurança do resultado
* **Condições para testar:** Além de orientar o modelo, o harness permite testar se a saída corresponde ao que era esperado.
* **Confiança verificável:** A confiança em sistemas com IA não pode depender apenas de impressão subjetiva; precisa vir de mecanismos que verifiquem comportamento e resultado.
* **Ambiente bem estruturado:** Facilita validar se o pedido foi seguido e identificar quando houve desvio.
* **Consequência prática:** Mais segurança para integrar o modelo ao fluxo de desenvolvimento.

## Aula 2: O que é Agent Harness

Define **Agent Harness** como a camada que envolve o modelo e o torna útil para um problema real, resumida na fórmula **agente = modelo + harness**. O ponto de engenharia é calibrar os limites: apertados demais, desperdiçam a capacidade do modelo; soltos demais, permitem comportamentos indesejados. Por isso, o harness **evolui continuamente** com o modelo e com os erros observados, e tende a ser **específico para cada projeto**.

---

### 1. Agent Harness
* **Definição:** Camada que envolve o modelo para transformá-lo em algo útil para um problema real.
* **Agente = modelo + harness:** O modelo fornece a inteligência; o harness cria as condições para ela operar com direção, restrições e contexto.
* **Sem essa camada:** O modelo continua genérico, mesmo quando foi otimizado para código.
* **Valor do harness:** Converter capacidade bruta em comportamento aplicável.

### 2. Harness Engineering como construção de sistemas ao redor do modelo
* **O que é:** Construir sistemas em volta do modelo para que ele funcione como uma **engine de trabalho**.
* **O que inclui:** Tudo o que conecta o modelo ao problema a ser resolvido, como limites, ambiente, instruções e estruturas de apoio.
* **"Se você não é o modelo, você é o harness":** A frase delimita o escopo, porque quase toda a engenharia do agente acontece fora do core do LLM.
* **Foco:** Não é treinar o modelo, mas moldar como ele atua.

### 3. Limites não são controle absoluto
* **Limitar não é prender:** Colocar limites não significa manter o modelo rigidamente preso a um conjunto fixo de regras ou ferramentas.
* **Modelos evoluem:** Com o tempo, executam tarefas mais complexas com mais autonomia, o que torna contraproducente um ambiente excessivamente restritivo.
* **Harness apertado demais:** Reduz o espaço de ação do modelo e desperdiça capacidades que poderiam gerar melhores resultados.
* **Harness solto demais:** O modelo pode agir de formas indesejadas.

### 4. Granularidade de tarefas e aproveitamento do potencial do modelo
* **Granularidade excessiva:** Um modelo com alta capacidade de codificação perde valor quando recebe apenas tarefas mínimas, porque passa a operar como executor mecânico.
* **Efeito no harness:** Limita o modelo a reproduzir passos, em vez de explorar sua capacidade de resolver problemas com mais amplitude.
* **Equilíbrio:** Dar autonomia suficiente para aproveitar o potencial do modelo, sem abrir mão das restrições que preservam o comportamento esperado.
* **Decisão de engenharia:** Esse ajuste não é uma configuração universal.

### 5. Evolução contínua do harness
* **Evolução conjunta:** O harness precisa evoluir com o modelo e com os erros observados no uso real.
* **Erro repetido como sinal:** Quando o agente falha repetidamente em um mesmo ponto, o ambiente precisa ser ajustado.
* **Forma prática:** Refinar artefatos como `AGENTS.md`, alterando instruções e limites para reduzir reincidências.
* **Não é estático:** O harness é calibrado continuamente conforme o comportamento do agente.

### 6. Especificidade por projeto
* **O que determina o harness:** O tipo de problema, o fluxo de trabalho e os erros recorrentes daquele contexto.
* **Reuso exige adaptação:** Não faz sentido assumir que um mesmo repositório ou configuração serve a projetos diferentes sem ajustes.
* **Mesmo time, harnesses distintos:** Dois projetos de um mesmo time podem exigir harnesses diferentes.
* **Unidade de ajuste:** Costuma ser o problema concreto, não a organização.

### 7. Leitura de referências técnicas
* **Repertório técnico:** A construção de harnesses depende fortemente de conhecimento consolidado em artigos e referências da área.
* **Campo em evolução rápida:** Acompanhar essas fontes ajuda a entender por que certos limites funcionam, quando devem ser removidos e como adaptar o ambiente à evolução dos modelos.
* **O que o hábito evita:** Decisões baseadas apenas em tentativa e erro local.
* **Parte da prática:** Em engenharia de agentes, leitura técnica faz parte da implementação.
