# Módulo 2 - SDD em um projeto prático

## Sumário

- [Aula 1: Iniciando desenvolvimento](#aula-1-iniciando-desenvolvimento)

- [Aula 2: Instalando Skill para Next.js](#aula-2-instalando-skill-para-nextjs)

- [Aula 3: Desenvolvendo primeira feature e PR](#aula-3-desenvolvendo-primeira-feature-e-pr)


## Aula 1: Iniciando desenvolvimento

Esta aula prepara a **base do projeto** antes da primeira feature. O ponto de partida é um **scaffold manual** do Next.js, que poupa tokens em algo já padronizado, seguido da organização dos arquivos de **guidance** (`CLAUDE.md` e `AGENTS.md`). Com o **commit inicial**, o repositório remoto e uma **branch de feature**, o fluxo fica pronto para a implementação sequencial.

---

### 1. Bootstrap inicial do projeto
* **Duas opções em Greenfield:** Com SDD, o ponto de partida pode ser a geração completa pelo agente ou a criação manual de um scaffold básico.
* **Scaffold manual:** Usar `npx create-next-app@latest --yes` reduz o gasto de token em algo padronizado e já resolvido pelo ecossistema.
* **Esforço do agente preservado:** O agente fica para o que depende de especificação e decisão arquitetural.
* **Efeito em Next.js:** A escolha acelera o início sem comprometer a abordagem orientada por especificação.

### 2. Separação entre especificação e guidance do agente
* **Ausência deliberada:** Não ter `CLAUDE.md` no início é proposital quando o foco ainda está em entender especificação, geração e fluxo de trabalho.
* **Guidance fino vem depois:** Ele pertence a uma etapa posterior, quando já faz sentido observar erros recorrentes, ajustar comportamento e refinar instruções.
* **O que a separação evita:** Confundir base conceitual com tuning operacional.
* **Ordem:** Primeiro se consolida o processo de desenvolvimento; depois se cerca o agente com controles mais específicos.

### 3. `AGENTS.md` gerado pelo Next.js
* **Origem:** Em versões recentes do Next.js, o scaffold pode incluir um `AGENTS.md` com instruções voltadas ao contexto da versão instalada.
* **Finalidade:** Alertar sobre breaking changes, diferenças de APIs e mudanças na estrutura de arquivos, especialmente quando a versão atual está distante da usada em referências anteriores.
* **Documentação operacional:** No bootstrap automático, o arquivo evita que o agente escreva código com premissas antigas.
* **Efeito prático:** Menos erros causados por conhecimento desatualizado do framework.

### 4. Relação entre `CLAUDE.md` e `AGENTS.md`
* **Carregamento obrigatório:** Quando `CLAUDE.md` contém uma referência como `@AGENTS.md`, o arquivo referenciado é sempre carregado no contexto do agente.
* **Reaproveitamento:** Instruções mantidas por ferramentas ou frameworks podem ser injetadas como guidance durante a execução no Claude Code.
* **Solução pragmática:** O projeto mantém um arquivo nativo do ecossistema e, ao mesmo tempo, garante compatibilidade com a ferramenta do agente.
* **Não é a única forma:** Existem outras maneiras de organizar isso, mas esta resolve bem a integração entre convenções diferentes.

### 5. Unificação com link simbólico
* **Alternativa comum:** Centralizar o conteúdo em `CLAUDE.md` e fazer `AGENTS.md` apontar para ele com `ln -s CLAUDE.md AGENTS.md`.
* **Sem duplicação:** O link simbólico garante que qualquer alteração em um ponto reflita no outro nome de arquivo esperado pelas ferramentas.
* **Quando é útil:** Quando diferentes componentes do fluxo procuram convenções distintas para guidance.
* **Troca opcional:** Se o projeto já funciona com arquivos separados, a mudança não é obrigatória; ela apenas simplifica a manutenção.

### 6. Commit inicial da base do projeto
* **Próximo passo:** Depois de ajustar o scaffold e os arquivos de guidance, o estado é registrado com um `git commit`.
* **O que ele fixa:** Estrutura inicial, branch principal e arquivos auxiliares que influenciam o comportamento do agente.
* **Rastreabilidade:** Ter esse marco cedo facilita rastrear mudanças posteriores e separar o que pertence ao bootstrap do que pertence às features.
* **Ponto de restauração:** Em fluxos com automação e agentes, ele é ainda mais valioso.

### 7. Repositório remoto e colaboração por pull request
* **Publicar cedo:** Colocar o projeto em um repositório remoto logo no início prepara o fluxo para colaboração, revisão e integração contínua.
* **Além do local:** O trabalho passa a suportar push, pull request e merge de forma organizada.
* **Disciplina incremental:** Mesmo com desenvolvimento inicialmente sequencial, essa estrutura cria disciplina para a evolução em incrementos.
* **Histórico e auditoria:** O repositório remoto também é a base para histórico compartilhado e auditoria das mudanças.

### 8. Branch de feature para implementação sequencial
* **Isolar a entrega:** Enquanto o desenvolvimento é linear, uma branch como `feature-01-landing-page` é suficiente para isolar a próxima entrega.
* **Padrão simples:** Sair da `main`, implementar a feature e depois abrir uma pull request para reintegração.
* **Unidade de trabalho:** Com o repositório remoto já configurado, a branch organiza commits, revisão e merge.
* **`worktree` fica para depois:** Entra quando houver necessidade real de paralelismo entre frentes.

### 9. Comandos Bash no contexto do agente
* **Ação que entra no contexto:** No Claude Code, executar um comando com a sintaxe apropriada faz com que a ação também entre no contexto do agente.
* **Mais que texto:** O agente não recebe apenas instruções textuais; também observa mudanças operacionais, como troca de branch ou criação de arquivos.
* **Menos desencontro:** Reduz a distância entre o estado real do repositório e o estado assumido pelo agente.
* **Qualidade da execução:** Em ferramentas orientadas por contexto, a visibilidade do ambiente faz parte da qualidade da execução.

## Aula 2: Instalando Skill para Next.js

Pedir uma feature apenas em **linguagem natural**, com referência ao PRD, funciona, mas deixa quase toda a interpretação com o agente. Esta aula complementa o pedido com a skill **`Next Best Practice`**, mostrando como identificá-la, instalá-la via `npx` e escolher o **escopo** da instalação. O resultado é um **guidance mínimo**: um meio-termo entre liberdade total e execução roteirizada.

---

### 1. Implementação por linguagem natural com referência ao PRD
* **Pedido simples:** O agente pode receber apenas uma instrução em linguagem natural, como usar `@PRD` e a identificação de uma feature específica, por exemplo `EN01`.
* **Inferência do agente:** Ele decide sozinho como organizar a implementação, quais arquivos alterar e quais decisões técnicas tomar.
* **Custo da facilidade:** Há menos atrito para começar, mas quase toda a responsabilidade de interpretação passa para o agente.
* **Complemento recomendado:** Quando o objetivo é mais consistência técnica, vale acrescentar guidance explícito ao pedido.

### 2. Skill de boas práticas para Next.js
* **Orientação adicional:** A skill `Next Best Practice` funciona como uma fonte extra de orientação durante a implementação.
* **Além do PRD:** Em vez de o agente decidir tudo só com base no PRD, informa-se que a execução deve seguir boas práticas específicas de desenvolvimento com Next.js.
* **Menor espaço de decisão:** A skill restringe as escolhas do agente e aumenta a chance de o resultado seguir convenções adequadas do ecossistema.
* **Mesmo objetivo funcional:** No pedido da landing page, ela adiciona critérios técnicos sem mudar o que a tarefa deve entregar.

### 3. Localização e identificação da skill
* **Nome exato:** A referência usada pelo agente é o nome da skill registrado no catálogo, neste caso `Next Best Practice`.
* **Onde aparece:** Está no `skills.sh` como uma skill criada pela Vercel e associada a boas práticas de Next.js.
* **Ponto importante:** Não basta saber que a skill existe; é preciso identificar corretamente o nome que será usado para instruir o agente.
* **Sem referência precisa:** O guidance não consegue ser aplicado de forma confiável.

### 4. Instalação via NPX
* **Comando da página:** A instalação pode ser feita com `npx`, executando no terminal o comando fornecido pela página da skill.
* **Processo interativo:** O fluxo baixa o pacote, confirma a instalação e pergunta onde a skill deve ser registrada.
* **Padronização:** O `npx` evita configuração manual de arquivos e padroniza a instalação no ambiente local.
* **Ganho:** Para quem trabalha com ferramentas orientadas por agente, acelera a preparação do projeto sem exigir integração artesanal.

### 5. Escopo da instalação: projeto ou global
* **Escopo do projeto:** A skill fica disponível apenas naquele repositório.
* **Escopo global:** A skill passa a ser reutilizável em todos os projetos da máquina do usuário.
* **O que a escolha afeta:** A portabilidade e o reaproveitamento da configuração.
* **Quando usar global:** Se a mesma orientação de Next.js será usada repetidamente, a instalação global reduz trabalho operacional.

### 6. Link simbólico e organização dos arquivos
* **Referência em vez de cópia:** Ao instalar com link simbólico, a ferramenta aponta para a origem instalada e não duplica os arquivos da skill em vários locais.
* **Vantagens:** Simplifica a manutenção e economiza espaço.
* **Quando importa:** Quando a mesma skill será compartilhada entre vários projetos no mesmo ambiente.
* **Consequência prática:** Uma estrutura mais limpa e menos sujeita a divergências entre cópias.

### 7. Convenções de diretório para agentes
* **Origem do atrito:** Parte dele vem das convenções de diretório adotadas por cada ecossistema.
* **Caminhos diferentes:** `.agents/skills` sugere uma convenção mais universal, enquanto o Claude adota estruturas próprias, como `.claude`.
* **Impacto:** A diferença não impede o uso, mas afeta interoperabilidade e previsibilidade para quem trabalha com múltiplas ferramentas de agente.
* **Ambientes padronizados:** Convenções comuns reduzem a fricção de configuração.

### 8. Guidance mínimo antes de usar skills mais prescritivas
* **O que muda:** Com `Next Best Practice`, o agente continua recebendo a tarefa em linguagem natural, mas opera com um conjunto explícito de boas práticas.
* **Meio-termo:** Fica entre a liberdade total e a execução rigidamente roteirizada.
* **Evolução natural:** Usar uma skill de implementação mais prescritiva, com passos mais claros e maior controle sobre como o agente executa a tarefa.
* **Quando avançar:** Esse passo aumenta a previsibilidade quando a complexidade da implementação cresce.

## Aula 3: Desenvolvendo primeira feature e PR

A primeira feature, a **landing page**, é implementada a partir da **especificação** já pronta e com a skill citada explicitamente no prompt. A aula acompanha o ciclo completo: execução autônoma, **validação visual com Playwright CLI**, commit com descrição contextual e **pull request** com sumário, testes e checklist. O recado é que uma especificação detalhada não garante acerto de primeira, mas **melhora as decisões** tomadas durante a execução.

---

### 1. Classificação da execução guiada por skill
* **Camada de guidance:** Uma skill ativa no ambiente funciona como orientação operacional para o agente.
* **Uso explícito no prompt:** Com Claude Code e as skills já configurados, a novidade é citar a skill no prompt para disparar a implementação da feature.
* **Menos ambiguidade:** O agente é forçado a operar com convenções mais próximas do stack adotado, como as boas práticas de Next.js.
* **Ganho principal:** Não é "ensinar" o framework ao modelo, mas restringir a forma como ele toma decisões durante a geração.

### 2. Geração da feature a partir da especificação
* **Ponto de partida:** A implementação da landing page parte diretamente da especificação preparada anteriormente.
* **Papel central do SDD:** A execução automática só se torna confiável quando a feature já tem direção clara, critérios de aceitação e limites definidos.
* **Materializar decisões:** O agente não está "inventando produto"; está materializando uma decisão já tomada.
* **Onde está o investimento:** O esforço maior acontece antes da codificação, e não durante o commit.

### 3. Execução autônoma do ambiente e adaptação de porta
* **Estado real da máquina:** Ao subir o projeto, o agente precisa lidar com situações como portas já ocupadas.
* **Exemplo:** A aplicação não ficou presa à porta padrão e foi iniciada em `3005` após detectar conflito nas anteriores.
* **Autonomia operacional mínima:** No modo agente, não basta gerar código; é preciso executar, inspecionar e continuar o fluxo sem intervenção manual a cada detalhe do ambiente.

### 4. Validação visual com Playwright CLI
* **Sem depender de MCP:** O Playwright CLI permite automatizar a inspeção visual e a interação com a aplicação sem uma integração via MCP.
* **O que o agente faz:** Abre o browser, captura screenshots, registra snapshots e verifica a renderização das seções implementadas, em vez de apenas assumir que a interface ficou correta.
* **Quando é especialmente útil:** Quando os critérios de aceitação incluem estrutura visual, presença de CTAs e consistência de layout.
* **Mudança na validação:** Ela deixa de ser puramente textual e passa a observar o comportamento real da interface.

### 5. Screenshots como artefato de aceitação
* **Referência futura:** Os snapshots gerados durante a execução podem orientar evoluções futuras da mesma feature.
* **Uma feature "grudando" na outra:** A próxima implementação pode comparar sua saída com evidências visuais já aceitas anteriormente.
* **Em Harness Engineering:** Os screenshots podem virar parte dos critérios de aceitação e ajudar a preservar a continuidade entre entregas sucessivas.

### 6. Entrega parcial com links preparados para a próxima feature
* **Correta mesmo incompleta:** A landing page foi considerada correta sem navegação funcional em `create account` e `login`.
* **Contrato de integração:** Os links existem para a próxima feature, mas não precisam concluir o fluxo enquanto a autenticação não foi implementada.
* **Feature bem recortada:** Em SDD, ela entrega o que foi especificado agora e deixa pontos de extensão explícitos para o próximo passo.
* **Resultado:** Uma sequência de incrementos conectados, em vez de uma tentativa de resolver tudo de uma vez.

### 7. Commit automatizado com descrição contextual
* **Mais que um `git commit` mecânico:** O agente usa o diff para produzir uma mensagem e uma descrição alinhadas ao que foi alterado.
* **Rastreabilidade:** O histórico passa a refletir a intenção e o escopo da mudança, não só um texto genérico escrito às pressas.
* **Em times com muitas entregas pequenas:** Reduz o atrito na revisão e facilita entender por que determinada alteração entrou naquela branch.

### 8. Pull request com sumário, testes e checklist de revisão
* **Três frentes:** A pull request gerada automaticamente traz o resumo da mudança, as evidências de validação e os pontos de revisão humana.
* **No exemplo:** Aparecem `npm test`, build executado, smoke test manual no browser e a orientação para verificar se a identidade visual corresponde ao estilo minimalista definido no PRD.
* **Limite do modo agente:** A automação acelera a produção e a documentação da mudança, mas a revisão final continua dependendo de julgamento humano.
* **Onde o humano mais pesa:** Nos aspectos visuais e na aderência ao produto.

### 9. Especificação detalhada como mecanismo de assertividade
* **Efeito principal:** Não é garantir que tudo funcione de primeira, e sim aumentar a qualidade das decisões tomadas durante a execução.
* **Recorte claro:** Quanto mais claro o recorte da feature, mais cedo aparecem edge cases, dependências e pontos de integração entre etapas do projeto.
* **Antecipar incertezas:** Em vez de descobrir os problemas só no fim, o processo transforma parte deles em instruções verificáveis.
* **Continuidade:** Essa é a base para uma feature evoluir naturalmente para a próxima sem perder coerência arquitetural ou funcional.
