from finetune_atendimento import classico
from finetune_atendimento.dados import Exemplo

TREINO = [
    Exemplo("perdi meu cartao", "cartao"),
    Exemplo("bloquear o cartao de credito", "cartao"),
    Exemplo("cartao foi roubado", "cartao"),
    Exemplo("quero ver meu saldo", "saldo"),
    Exemplo("qual o saldo da conta", "saldo"),
    Exemplo("saldo da minha conta corrente", "saldo"),
]


def test_rodar_preve_e_devolve_extras():
    previsoes, extras = classico.rodar(TREINO, [Exemplo("cartao perdido", "cartao")])
    assert previsoes == ["cartao"]
    assert extras["custo_por_1000"] == 0.0 and extras["ms_por_exemplo"] >= 0


def test_rodar_com_teste_vazio_nao_divide_por_zero():
    previsoes, extras = classico.rodar(TREINO, [])
    assert previsoes == [] and extras["ms_por_exemplo"] == 0.0


def test_zeroshot_sem_indices_nao_divide_por_zero():
    from finetune_atendimento import zeroshot

    previsoes, extras = zeroshot.rodar(TREINO, ["cartao", "saldo"], [])
    assert previsoes == [] and extras["ms_por_exemplo"] == 0.0
