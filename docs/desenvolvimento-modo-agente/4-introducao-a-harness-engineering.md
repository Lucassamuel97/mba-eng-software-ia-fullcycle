# Módulo 4 - Introdução a Harness Engineering

## Sumário

- [Aula 1: Introdução e o que esperar](#aula-1-introdução-e-o-que-esperar)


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
