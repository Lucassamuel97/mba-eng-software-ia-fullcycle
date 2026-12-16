# Módulo 2 - SDD em um projeto prático

## Sumário

- [Aula 1: Iniciando desenvolvimento](#aula-1-iniciando-desenvolvimento)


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
