# tokfert-pt

**Tokenização e memória de estado fixo em modelos recorrentes para o português**

![status](https://img.shields.io/badge/status-resultado_pr%C3%A9--registrado-blue?style=flat-square)
![resultado](https://img.shields.io/badge/crit%C3%A9rio_pr%C3%A9--registrado-n%C3%A3o_atendido-lightgrey?style=flat-square)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)

> **TL;DR (EN):** A controlled, pre-registered study of whether tokenizer *fertility* (tokens per unit of content) costs fixed-state models (Mamba-2, Gated DeltaNet) more in-context recall than attention, with content held fixed. **The pre-registered linear criterion is not met by any architecture (null result).** An exploratory, non-pre-registered pattern shows a sharp accuracy drop for Mamba-2 and Gated DeltaNet between 3 and 6 tokens per word, absent in attention and in a 3:1 hybrid. Small models, synthetic task, 3 seeds. Paper draft: [`artigo/main.pdf`](artigo/main.pdf).

## Pergunta

Com o conteúdo mantido fixo, a acurácia de recuperação em contexto cai mais depressa com o número de tokens por palavra (*k*) em modelos de estado fixo do que em atenção? Se cai, por quê?

Três hipóteses concorrentes, definidas antes do experimento:

- **H0 (só capacidade):** o limite é o tamanho do estado em bits, que não muda com *k*. Não há interação arquitetura × *k*.
- **H1 (distância):** cada token extra adiciona decaimento e interferência, tenha ele conteúdo ou não.
- **H2 (composição):** o modelo precisa montar a chave com *k* tokens antes de decidir o que guardar.

## Resultado resumido

O experimento sintético treinou atenção, Mamba-2, Gated DeltaNet e um híbrido 3:1 do zero: **510 execuções, 3 sementes, cerca de 49 horas de GPU** numa RTX 5070 Ti. Há também uma checagem com 10 modelos pré-treinados (5 pares Mamba/Pythia).

| O que | Resultado |
| --- | --- |
| **Critério pré-registrado** (inclinação linear da acurácia em *k* mais íngreme que a da atenção) | **Não atendido por nenhuma arquitetura.** Por isso, o pré-treino do Nível 2 não foi executado, como a regra de decisão mandava. |
| **Modelo logístico misto pré-registrado** | Não pôde ser estimado de forma útil: a atenção chegou a 100% em todas as células com *k* ≤ 4 (separação quase completa). Não é evidência em nenhuma direção. |
| **Padrão exploratório** (não pré-registrado, escolhido depois de ver os dados) | Mamba-2 e Gated DeltaNet ficam estáveis até *k* = 3 e caem forte em *k* = 4 e 6. Atenção e híbrido ficam perto do teto. |
| **Mecanismo (só Mamba-2)** | Um controle com tokens distratores aleatórios, que iguala o comprimento sem exigir composição, degrada bem menos. Isso sugere composição de chave e não distância (H2 sobre H1). Para atenção e Gated DeltaNet o controle não é informativo (várias execuções não aprenderam). |
| **Modelos pré-treinados** | Sem sinal consistente de que o Mamba paga mais pela fertilidade do que o Pythia. |

Acurácia exata com 64 pares, condição real, média de 3 sementes (valores gerados em `artigo/numeros.tex`):

| Arquitetura | k=1 | k=2 | k=3 | k=4 | k=6 |
| --- | --- | --- | --- | --- | --- |
| Mamba-2 (maior estado) | 0,91 | 0,99 | 0,99 | 0,73 | 0,47 |
| Gated DeltaNet (3.072 floats/camada) | 0,89 | 0,91 | 0,91 | 0,69 | 0,58 |

**Como ler isso, sem exagerar:**

- O padrão de limiar é **exploratório** e foi observado com apenas 3 sementes. Deve ser lido como hipótese para um estudo confirmatório, não como efeito confirmado.
- Os modelos são pequenos (0,3 a 1M de parâmetros fora do embedding) e a tarefa é sintética. O efeito pode mudar em escala ou com texto natural.
- Os tokenizadores de subpalavra para o português têm fertilidade de 1,4 a 2,0 tokens por palavra, bem abaixo da região onde a queda aparece. Isso sugere que a fertilidade não é um custo extra de recuperação nessa faixa, mas pode virar um em modelos de caractere ou byte. É uma extrapolação, não um resultado medido.

Os desvios do pré-registro, as falhas de desenho e as limitações estão listados no artigo (seções "Deviations from the pre-registration", "Pitfalls we hit" e "Limitations").

## Desenho

- **Tarefa:** MQAR com palavras de *k* tokens, em que cada palavra carrega exatamente 12 bits para qualquer *k* (W = 4096 = 2¹²). Com *k* = 1, 2, 3, 4 e 6, os alfabetos têm A = 4096, 64, 16, 8 e 4 tokens.
- **Controle com distratores:** cada palavra é um token seguido de *k* − 1 tokens aleatórios de um alfabeto separado, sorteados de novo em cada posição. Isso iguala o número de passos de recorrência sem exigir composição.
- **Regimes de comprimento:** no regime principal (`conteudo`), todos os *k* treinam com o mesmo número de pares. No regime `tokens`, o número de pares é dividido por *k*. Este último mede extrapolação de comprimento e não entra nas conclusões.
- **Pré-registro:** hipóteses, métrica, regra de decisão e relevância mínima (0,05 de inclinação) fixados antes do experimento em [`PREREGISTRO.md`](PREREGISTRO.md).

## Estrutura

```
tokfert/
  modelos.py            atenção, Mamba-2, Gated DeltaNet e híbrido 3:1 (fla); tamanho do estado
  utils.py              sementes, JSONL, id das execuções, checagem de GPU livre
  nivel0/               lista telefônica com Mamba x Pythia (só inferência)
  nivel1/tarefa.py      MQAR com palavras de k tokens, bits fixos e controle com distratores
  nivel1/treino.py      treino e avaliação de uma execução
  nivel1/grade.py       expansão da grade de fatores e execução com retomada
  nivel2/               pré-treino em português (preparado, NÃO executado)
  analise/              inclinações, bootstrap, Holm, regra de decisão, modelo logístico misto
configs/                smoke, varredura de LR, grade do Nível 1, Nível 2
scripts/                nivel0.py, nivel1.py, nivel2.py, artigo.py (linha de comando)
tests/                  tarefa sintética, análise, orçamento em bytes
resultados/             saídas brutas (JSONL) e analise_nivel1_prelim/ (CSVs e decisao.json)
artigo/                 rascunho do artigo (main.tex, main.pdf, figuras, tabelas)
```

## Instalação

Versões em `requirements-lock.txt`. Para refazer o ambiente:

```bash
cd ~/tokfert-pt
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128   # RTX 5070 Ti é sm_120
pip install -r requirements.txt huggingface_hub
# Kernels Triton do Mamba-2/3, sem compilar a extensão CUDA do Mamba-1:
MAMBA_SKIP_CUDA_BUILD=TRUE pip install --no-build-isolation mamba-ssm
# causal-conv1d compilado para sm_120 com o nvcc 12.8 do env conda rapids_stable (~10 min):
E=~/miniconda3/envs/rapids_stable
CUDA_HOME=$E PATH=$E/bin:$PATH TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=8 CAUSAL_CONV1D_FORCE_BUILD=TRUE \
    pip install --no-build-isolation --no-cache-dir causal-conv1d
pytest                                   # CPU
python scripts/verificar.py              # CPU: versões, caminhos rápidos, configs
python scripts/verificar.py --gpu        # GPU: um passo por arquitetura
```

`tokfert/_compat.py` cobre dois pacotes sem build para essa placa: um módulo vazio no lugar do
`selective_scan_cuda` (Mamba-1, não usado) e um `flash_attn_func` sobre o SDPA do PyTorch (atenção
causal sem padding, conferida contra uma implementação de referência: erro máximo de 3×10⁻⁷).

Nada no Hugging Face exige login ou aceite de termos: Mamba, Pythia e o GigaVerbo-v2 são públicos.

## Como reproduzir

Todos os comandos que usam a GPU abortam se houver **outro processo** nela. Use `--forcar` para rodar mesmo assim.

**Nível 0** (menos de 10 h de GPU):

```bash
python scripts/nivel0.py rodar --tamanhos 130m 370m 790m 1.4b 2.8b
python scripts/nivel0.py analisar
```

Os dois modelos rodam em fp32: o Pythia quebra em meia precisão (em bf16, o Pythia-160M foi de 60% para 0%).

**Nível 1** (núcleo do projeto):

```bash
python scripts/nivel1.py rodar --grade configs/nivel1_smoke.yaml --resultados resultados/smoke.jsonl
python scripts/nivel1.py rodar --grade configs/nivel1_lr.yaml    --resultados resultados/lr.jsonl
python scripts/nivel1.py listar --grade configs/nivel1_grade.yaml
python scripts/nivel1.py rodar  --grade configs/nivel1_grade.yaml --resultados resultados/nivel1.jsonl
python scripts/nivel1.py analisar --resultados resultados/nivel1.jsonl --n-pares-eval 64
```

A grade completa tem 850 execuções com 5 sementes. O artigo reporta o piloto com 3 sementes (510 execuções), que
é o que está em `resultados/`. `listar` mostra a estimativa de horas.

**Artigo:** `python scripts/artigo.py` regenera todas as figuras, tabelas e números (`numeros.tex`) a partir de
`resultados/`, e `latexmk -pdf main.tex` dentro de `artigo/` compila o PDF.

**Nível 2** (só se a decisão do Nível 1 mandar seguir; **a decisão preliminar foi não seguir**, ver
`resultados/analise_nivel1_prelim/decisao.json`):

```bash
python scripts/nivel2.py baixar          # treino completo (42 GB)
python scripts/nivel2.py pretokenizar
python scripts/nivel2.py contar          # ajustar n_camadas para ~125M fora do embedding
python scripts/nivel2.py treinar --arq gdn --tokenizador sp_bpe_16k --semente 0
python scripts/nivel2.py amostras
python scripts/nivel2.py avaliar --execucao execucoes/nivel2/gdn_sp_bpe_16k_s0
```

## Decisões de desenho no código

- **Alfabeto mínimo exato.** W = 4096 = 2¹² dá A = 4096, 64, 16, 8 e 4 para k = 1, 2, 3, 4 e 6.
  Todos os códigos são usados, então nenhum token sozinho identifica a palavra.
- **Controle com distratores.** Os distratores são sorteados de novo em cada posição (também nas consultas).
  Um token constante seria fácil de ignorar para um modelo seletivo.
- **Conteúdo pareado.** Chaves, valores e ordem das consultas são sorteados antes dos distratores;
  com a mesma semente, o conteúdo é idêntico entre os k e entre as condições.
- **Acerto exato** com teacher forcing, que equivale à decodificação gulosa. A acurácia por token
  fica como diagnóstico.
- **Regra de reinício.** Uma execução que diverge ou termina com perda perto do acaso é retreinada com nova
  inicialização, no máximo duas vezes, mantendo dados e avaliação. Nenhuma execução é descartada.
- **Falhas são registradas** (status "falhou") e não são repetidas automaticamente.

## Limitações conhecidas

- Três sementes, modelos pequenos e tarefa sintética.
- O Mamba-2 tem menos parâmetros fora do embedding que os outros, então as comparações entre arquiteturas não são pareadas em parâmetros.
- Os kernels não são determinísticos: a mesma semente deu 41% e 69% em duas execuções da mesma configuração de Mamba-2 num piloto.
- Com o alfabeto mínimo exato, *k* = 1 é o caso mais difícil para aprendizado em nível de token (4.096 tokens raros), o que confunde a ponta de *k* baixo da curva.
- O controle com distratores não é aprendido pela atenção nessa escala, então H1 não pôde ser testada para ela.
- O trio de 1B da HazyResearch (atenção, Mamba e Based) e os benchmarks RULER-PT e OneRULER em português não estão integrados.
- A faixa de fertilidade do Nível 2 é estreita (1,36 a 1,94 tokens por palavra) comparada à do Nível 1.
- O GigaVerbo-v2 não tem licença única; vale a de cada fonte.
- O Mamba-3 constrói e tem caminho rápido, mas não está nas grades.

## Autor

Diego S. N. dos Santos, UFOP.

<!-- Defina a licença do código. Depois de publicar o artigo, adicione um CITATION.cff e troque o TODO de disponibilidade de código em artigo/main.tex pelo link deste repositório. -->
