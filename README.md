# SLM de Matemática Básica — Gerador e Corretor de Questões

Projeto de um *Small Language Model* (SLM) educacional especializado na geração de questões conceituais com gabarito comentado e na correção pedagógica de respostas de alunos em **Matemática Básica**, construído e avaliado com foco em execução local em hardware modesto (**CPU + 12 GB de RAM**) e ajuste fino eficiente em nuvem (**QLoRA + Unsloth + GGUF**).

---

## Escopo Curricular

O modelo foi direcionado para seis tópicos fundamentais de Matemática Básica:

1. **Números inteiros:** operações com valores positivos e negativos, variações e regras de sinais.
2. **Expressões numéricas:** ordem de precedência de operadores (parênteses, multiplicação/divisão e adição/subtração).
3. **Frações:** problemas práticos, denominadores comuns, operações e distratores baseados em erros conceituais.
4. **Porcentagem:** cálculos de acréscimo e desconto, conversão percentual/decimal e erros comuns de interpretação.
5. **Regra de três simples:** relações diretamente e inversamente proporcionais.
6. **Equações do 1º grau:** resolução passo a passo e diagnóstico de erros na transposição de termos e troca de sinais.

---

## Arquitetura e Stack Tecnológica

* **Modelo base:** `Qwen2.5-1.5B-Instruct` (1,5 bilhão de parâmetros), escolhido para manter boa capacidade de instrução com baixo consumo de memória após quantização em 4 bits.
* **Ambiente de treino:** Google Colab com GPU NVIDIA T4 e biblioteca **Unsloth** (`SFTTrainer` + `trl`).
* **Técnica de ajuste fino:** **QLoRA** ($r = 16$, $\alpha = 16$, *dropout* $= 0$) sobre camadas de projeção de atenção (`q_proj`, `k_proj`, `v_proj`, `o_proj`) e camadas MLP (`gate_proj`, `up_proj`, `down_proj`), com otimizador `adamw_8bit`, *learning rate* de $2 \times 10^{-4}$ e $3$ épocas.
* **Quantização e deploy local:** exportação para **GGUF** no formato `Q4_K_M` (~1,1 GB) e execução 100% offline via **Ollama** em notebook com **CPU e 12 GB de RAM**.

---

## Passo a Passo do Processo de Produção

### 1. *Baseline* e definição do esquema de dados
* Instalação do **Ollama** e execução do modelo `Qwen2.5-1.5B-Instruct` sem ajuste fino sobre uma bateria fixa de **12 prompts** (2 por tópico: 1 de criação de questão e 1 de correção de resposta de aluno), salvando os resultados iniciais (`Antes do treino da SLM.txt`).
* Estruturação do arquivo `dataset.jsonl` com objetos JSON por linha contendo as chaves `"instruction"` e `"output"`.

### 2. Geração, curadoria e validação do dataset
* Produção modular dos exemplos por tópico (geração de problemas com distratores conceituais e correções de erros típicos de estudantes).
* Auditoria sintática e de formatação com **Python** (`json.loads` em codificação UTF-8), revisão de cálculos/gabaritos e divisão entre treino e validação.

### 3. Fine-tuning (QLoRA) e conversão para GGUF
* Carregamento do modelo base em 4 bits no Google Colab com **Unsloth** e aplicação do *chat template* nativo (`user` / `assistant`) via `apply_chat_template`.
* Treinamento supervisionado acompanhando a redução da perda (*training loss*) e conversão direta para `.gguf` (`q4_k_m`).

### 4. Deploy local e avaliação comparativa
* Criação do `Modelfile` apontando para o arquivo `.gguf` local, com `PARAMETER temperature 0.3` e instrução de sistema de tutoria matemática, registrando o modelo no Ollama (`ollama create` / `ollama run`).
* Execução dos mesmos **12 prompts** no modelo ajustado (`Depois do treino da SLM.txt`) para comparação lado a lado com o *baseline*.

---

## Comparativo: Antes do Treino vs. Depois do Treino

A avaliação entre o modelo base e o modelo ajustado evidenciou um contraste claro entre **padronização estrutural** e **precisão lógico-aritmética**:

| Tópico | Antes do Treino (Modelo Base) | Depois do Treino (QLoRA + GGUF) | Observação |
| :--- | :--- | :--- | :--- |
| **Números inteiros** | Cenário térmico com inconsistência lógica ($-10^\circ\text{C}$ caindo $2^\circ\text{C/h}$ até $0^\circ\text{C}$); acertou $-8 + 5 = -3$ com texto longo. | Enunciado mais direto ($-3^\circ\text{C}$ e $+10^\circ\text{C}$, diferença $13^\circ\text{C}$) e acertou $-3$, mas inseriu dicas gerais incorretas sobre sinais. | Melhora de formato, mas com generalizações falsas nas dicas. |
| **Expressões numéricas** | Resolveu $5 + (3 \times 2) - 4 \div 2 = 5$ e corrigiu $10 + 4 \times 2 = 18$ explicando precedência. | Criou $4 + 3 \times (2 - 1)^2 = 7$ corretamente, mas na correção de $10 + 4 \times 2$ alterou a conta para $10 + 3 = 13$. | Estrutura mais padronizada, porém perdeu fidelidade ao prompt de correção. |
| **Frações** | Confundiu soma com divisão na questão aberta, mas acertou $\frac{1}{3} + \frac{1}{4} = \frac{7}{12}$ na correção. | Misturou unidades na questão aberta e na correção de $\frac{1}{3} + \frac{1}{4}$ achou denominador $12$, mas somou só numeradores ($\frac{2}{12} = \frac{1}{6}$). | Regressão na aritmética de soma de frações após o ajuste. |
| **Porcentagem** | Errou $20\%$ sobre $\text{R\$ } 150,00$ ($\text{R\$ } 147,00$), mas acertou $20\%$ sobre $\text{R\$ } 80,00$ ($\text{R\$ } 64,00$). | Errou desconto vs. acréscimo em $\text{R\$ } 18,00$ e calculou $10\%$ em vez de $20\%$ sobre $\text{R\$ } 80,00$ ($\text{R\$ } 72,00$). | Maior instabilidade nos cálculos percentuais após o treino. |
| **Regra de três** | Acertou a direta ($100\text{ km}/2\text{h} \rightarrow 6\text{h}$) e a inversa ($2$ pedreiros/$6\text{ dias} \rightarrow 3\text{ dias}$). | Errou conversão de tempo na direta ($24$ peças) e somou grandezas na inversa ($\frac{2}{3}$ de dia). | Queda acentuada na resolução de proporções diretas e inversas. |
| **Equação do 1º grau** | Resolveu $3x + 5 = 7x - 2$ ($x = \frac{7}{4}$) e chegou a $x = 5$ em $3x - 5 = 10$. | Somou termos de lados opostos sem trocar sinal em $2x - 3 = 4x + 5$ ($x = -\frac{4}{3}$); acertou $3x - 5 = 10$ ($x = 5$). | Correção mais objetiva do $-5$, mas com falhas algébricas em outros casos. |

---

## Principais Aprendizados e Limitações Identificadas

* **Forma vs. aritmética em modelos compactos (1,5B):** O ajuste fino com QLoRA ensinou rapidamente o modelo a adotar uma estrutura visual mais organizada e didática, mas não garantiu maior precisão aritmética. Modelos pequenos preveem tokens estatisticamente e podem errar contas ou inventar "dicas" falsas quando forçados a seguir um padrão rígido sem passo a passo explícito ou verificação externa.
* **Conexão com redes neurais:**
  * **LoRA:** mantém os pesos originais ($W_0$) congelados e treina matrizes de baixo posto ($\Delta W = B \cdot A$), adaptando o comportamento com baixo custo computacional.
  * **Quantização (`Q4_K_M`):** reduz o peso em memória (de `FP16` para `INT4`), viabilizando a execução offline em CPU com 12 GB de RAM com perda natural de precisão numérica.

---

## Próximos Passos Sugeridos

1. Estruturar exemplos com **raciocínio passo a passo explícito (*Chain-of-Thought*)** antes da resposta final e remover dicas genéricas propensas a alucinação matemática.
2. Ampliar e auditar com maior rigor o `dataset.jsonl`.
3. Integrar o SLM a um interpretador matemático externo (como Python) para validar cálculos antes de gerar a explicação ao estudante.

---

## Estrutura Sugerida para o Repositório

```text
slm-matematica-basica/
├── README.md
├── .gitignore
├── dataset.jsonl
├── Modelfile
├── Antes do treino da SLM.txt
└── Depois do treino da SLM.txt
```