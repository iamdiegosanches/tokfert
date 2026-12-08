# tokfert-pt

Código do pré-projeto **"Tokenização e memória de estado fixo em modelos recorrentes para o português"**
([documento](https://claude.ai/artifact/M6RAQZecD26J2CY6KF7BWG)).

A pergunta é se a fertilidade da tokenização (tokens por unidade de conteúdo) prejudica mais a
recuperação em contexto de modelos de estado fixo (Mamba-2, Gated DeltaNet) do que a de
transformers, com o conteúdo mantido fixo. O método tem três níveis de custo crescente.

> **Status (24/11/2026):** ambiente instalado em `.venv`, testes passando na CPU (21 aprovados,
> 1 pulado), modelos do Nível 0 baixados e pipeline do Nível 0 validado na CPU. Os tokenizadores do
> Nível 2 foram treinados numa amostra de 2,2 GB. **Nada rodou na GPU ainda.** O primeiro passo é
> `python scripts/verificar.py --gpu` e, depois, os smoke tests abaixo.

## Estrutura

```
tokfert/
  modelos.py            atenção, Mamba-2, Gated DeltaNet e híbrido 3:1 (fla); tamanho do estado
  utils.py              sementes, JSONL, id das execuções, checagem de GPU livre
  nivel0/               lista telefônica com Mamba x Pythia (só inferência)
  nivel1/tarefa.py      MQAR com palavras de k tokens, bits fixos e controle com distratores
  nivel1/treino.py      treino e avaliação de uma execução
  nivel1/grade.py       expansão da grade de fatores e execução com retomada
  nivel2/tokenizadores  SentencePiece 4K/16K/64K na mesma amostra; fertilidade
  nivel2/dados.py       amostra do GigaVerbo-v2, pré-tokenização, carregador com orçamento em bytes
  nivel2/pretreino.py   pré-treino com checkpoints e BPB de validação
  nivel2/avaliar.py     agulhas no palheiro em português, comprimento em bytes
  analise/              inclinações, bootstrap, Holm, regra de decisão, modelo logístico misto
configs/                smoke, varredura de LR, grade do Nível 1, Nível 2
scripts/                nivel0.py, nivel1.py, nivel2.py (linha de comando)
tests/                  tarefa sintética, análise, orçamento em bytes
```

## Instalação

Já feita em `.venv` (versões em `requirements-lock.txt`). Para refazer:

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

## Ordem de execução

Todos os comandos que usam a GPU abortam se houver **outro processo** nela (a checagem vale antes
de cada execução da grade). Use `--forcar` para rodar mesmo assim.

**Nível 0** (menos de 10 h de GPU):

```bash
python scripts/nivel0.py rodar --tamanhos 130m 370m 790m 1.4b 2.8b
python scripts/nivel0.py analisar
```

Smoke test esperado: a atenção (Pythia) acima do Mamba na lista telefônica (Jelassi et al., 2024).
Os dois rodam em fp32: o Pythia quebra em meia precisão (em bf16, o Pythia-160M foi de 60% para 0%).
No teste na CPU com 4 amostras, o Mamba-130M ficou acima do Pythia-160M em k = 1; com 4 amostras
isso não quer dizer nada, mas vale olhar no smoke test com mais amostras.

**Nível 1** (núcleo do projeto):

```bash
python scripts/nivel1.py rodar --grade configs/nivel1_smoke.yaml --resultados resultados/smoke.jsonl
python scripts/nivel1.py rodar --grade configs/nivel1_lr.yaml    --resultados resultados/lr.jsonl
python scripts/nivel1.py listar --grade configs/nivel1_grade.yaml
python scripts/nivel1.py rodar  --grade configs/nivel1_grade.yaml --resultados resultados/nivel1.jsonl
python scripts/nivel1.py analisar --resultados resultados/nivel1.jsonl --n-pares-eval 64
# resultado final com 5 sementes:
python scripts/nivel1.py rodar  --grade configs/nivel1_grade.yaml --resultados resultados/nivel1.jsonl --sementes 0 1 2 3 4
```

Smoke test esperado: em k = 1, a atenção resolve o MQAR e o Mamba-2 com estado 4 fica abaixo do
de estado 32. Antes da grade, ajustar em `nivel1_grade.yaml` as taxas de aprendizado (da varredura) e
os tamanhos de estado, para que todas as arquiteturas comecem entre 85% e 95% em k = 1.

A grade completa tem 850 execuções com 5 sementes (10 combinações de arquitetura e estado,
17 condições de k, controle e regime). `listar` mostra a estimativa de horas.

**Nível 2** (só se a decisão do Nível 1 mandar seguir). A validação, os primeiros 2,2 GB do treino e os
três tokenizadores já estão em `dados/` e `tokenizadores/`. Falta baixar o treino completo (42 GB),
que repete a mesma ordem de documentos:

```bash
python scripts/nivel2.py baixar          # treino completo; a validação sai idêntica
python scripts/nivel2.py pretokenizar
python scripts/nivel2.py contar          # ajustar n_camadas para ~125M fora do embedding
python scripts/nivel2.py treinar --arq gdn --tokenizador sp_bpe_16k --semente 0
python scripts/nivel2.py amostras
python scripts/nivel2.py avaliar --execucao execucoes/nivel2/gdn_sp_bpe_16k_s0
```

## Decisões de desenho no código

- **Alfabeto mínimo exato.** W = 4096 = 2¹² dá A = 4096, 64, 16, 8 e 4 para k = 1, 2, 3, 4 e 6.
  Todos os códigos são usados, então nenhum token sozinho identifica a palavra.
- **Controle com distratores.** Em k = 1, cada palavra é seguida de k − 1 tokens aleatórios de
  um alfabeto separado, sorteados de novo em cada posição (também nas consultas). Um token constante
  seria fácil de ignorar para um modelo seletivo.
- **Conteúdo pareado.** Chaves, valores e ordem das consultas são sorteados antes dos distratores;
  com a mesma semente, o conteúdo é idêntico entre os k e entre as condições.
- **Acerto exato** com teacher forcing, que equivale à decodificação gulosa. A acurácia por token
  fica como diagnóstico.
- **Logits só nas posições de alvo**, para não guardar [lote × comprimento × vocabulário].
- **Corpus intercalado.** No GigaVerbo-v2 as fontes se agrupam dentro de cada arquivo parquet. O download
  pega um documento de cada um dos 56 arquivos por vez, em ordem fixa, para misturar as fontes.
- **Orçamento em bytes por fronteira de documento.** Todos os tokenizadores veem exatamente os
  mesmos documentos; só o número de tokens e de passos muda.
- **Falhas são registradas** (status "falhou") e não são repetidas automaticamente.

## Pendências conhecidas

- Nada rodou na GPU. O `causal-conv1d` compilado e os kernels Triton só são testados de fato pelo
  `verificar.py --gpu` e pelos smoke tests.
- O trio de 1B da HazyResearch (atenção, Mamba e Based) não está integrado: usa o tokenizador do GPT-2
  e depende do pacote `based` com `flash-attn` compilado.
- O RULER-PT e o OneRULER em português ainda não estão integrados; a avaliação própria de agulhas cobre o caso
  com comprimento em bytes, limitada ao contexto de treino (2048 tokens).
- **Disco no Nível 2:** o treino completo pede cerca de 42 GB de JSONL mais 85 GB de tokens pré-tokenizados
  (24, 19, 17 e 25 GB para 4K, 16K, 64K e NeoX), uns 127 GB no total. Em 24/11/2026 havia 128 GB livres.
  Apagar o `treino.jsonl` depois de pré-tokenizar, ou deixar o NeoX de fora, resolve.
- **Faixa de fertilidade do Nível 2 é estreita:** de 1,36 (64K) a 1,94 (4K) tokens por palavra, 1,4 vez, contra
  k de 1 a 6 no Nível 1. Um vocabulário menor (1K, ou bytes) ampliaria a faixa.
- O GigaVerbo-v2 não tem licença única (vale a de cada fonte); isso precisa constar no artigo.
- O Mamba-3 constrói e tem caminho rápido, mas não está nas grades (é opcional no desenho).
