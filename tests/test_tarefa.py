import pytest
import torch

from tokfert.nivel1.tarefa import IGNORAR, Tarefa, acertos_por_consulta, alfabeto_exato

KS = [1, 2, 3, 4, 6]


def test_alfabetos_exatos_para_4096():
    assert [alfabeto_exato(4096, k) for k in KS] == [4096, 64, 16, 8, 4]
    with pytest.raises(ValueError):
        alfabeto_exato(4096, 5)


@pytest.mark.parametrize("k", KS)
def test_codificacao_bijetora_e_sem_atalho(k):
    t = Tarefa(W=4096, k=k)
    cod = t.codificar(torch.arange(4096))
    assert cod.shape == (4096, k)
    assert len({tuple(c) for c in cod.tolist()}) == 4096
    if k > 1:
        # Cada valor do primeiro token é compartilhado por W / A palavras: ele sozinho não identifica a palavra
        _, contagem = cod[:, 0].unique(return_counts=True)
        assert (contagem == 4096 // t.A).all()


@pytest.mark.parametrize("k", KS)
@pytest.mark.parametrize("controle", [False, True])
def test_lote_formato_e_alvos(k, controle):
    if controle and k == 1:
        pytest.skip("controle só existe para k > 1")
    t = Tarefa(W=4096, k=k, controle=controle)
    n, B = 16, 3
    g = torch.Generator().manual_seed(0)
    lote = t.lote(B, n, gen=g)
    L = 2 * k * (n + n) - 1
    assert lote["input_ids"].shape == (B, L)
    assert lote["alvos"].shape == (B, L)
    m = lote["alvos"] != IGNORAR
    assert (m.sum(1) == n * t.k_palavra).all()
    alvos = lote["alvos"][m]
    assert ((alvos >= t.inicio_valores) & (alvos < t.inicio_distratores)).all()
    assert (lote["input_ids"] < t.vocab).all()
    if controle:
        assert (lote["input_ids"] >= t.inicio_distratores).any()


def _valores_consultados(t: Tarefa, lote) -> torch.Tensor:
    """Reconstrói o inteiro de cada valor consultado a partir dos tokens-alvo."""
    m = lote["alvos"] != IGNORAR
    B = lote["alvos"].shape[0]
    dig = (lote["alvos"][m].reshape(B, -1, t.k_palavra) - t.inicio_valores)
    pot = t.A ** torch.arange(t.k_palavra - 1, -1, -1)
    return (dig * pot).sum(-1)


def test_conteudo_igual_entre_k_e_controle():
    ref = None
    for k, controle in [(1, False), (2, False), (4, False), (6, False), (3, True), (6, True)]:
        t = Tarefa(W=4096, k=k, controle=controle)
        lote = t.lote(4, 12, gen=torch.Generator().manual_seed(7))
        v = _valores_consultados(t, lote)
        if ref is None:
            ref = (v, lote["dist_unidades"])
        assert torch.equal(v, ref[0])
        assert torch.equal(lote["dist_unidades"], ref[1])


def test_acerto_exato_exige_todos_os_tokens():
    t = Tarefa(W=4096, k=3)
    lote = t.lote(2, 5, gen=torch.Generator().manual_seed(1))
    pred = lote["alvos"].clone()
    certo, ok, tot = acertos_por_consulta(pred, lote["alvos"], lote["id_consulta"], lote["n_consultas"])
    assert certo.all() and ok == tot
    pos = (lote["id_consulta"][0] == 2).nonzero()[1].item()  # segundo token da consulta 2
    pred[0, pos] = 0
    certo, ok, tot = acertos_por_consulta(pred, lote["alvos"], lote["id_consulta"], lote["n_consultas"])
    assert not certo[0, 2] and certo.sum() == certo.numel() - 1 and ok == tot - 1
