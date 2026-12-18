import io
import json

from finetune_atendimento import zeroshot
from finetune_atendimento.dados import Exemplo

ROTULOS = ["cartao_perdido", "saldo_errado", "taxa_extra"]


def test_normalizar_aceita_nome_exato_com_enfeites():
    assert zeroshot.normalizar_resposta("`Cartao perdido`.\nporque sim", ROTULOS) == ("cartao_perdido", True)


def test_normalizar_aproxima_nome_parecido_e_marca_fora_da_lista():
    assert zeroshot.normalizar_resposta("cartao_perdida", ROTULOS) == ("cartao_perdido", False)


def test_normalizar_devolve_none_quando_nada_se_parece():
    assert zeroshot.normalizar_resposta("quero falar com o gerente", ROTULOS) == (None, False)


def test_amostra_pega_no_maximo_o_que_a_classe_tem_e_repete_com_a_mesma_semente():
    teste = [Exemplo("a", "x"), Exemplo("b", "x"), Exemplo("c", "y")]
    primeira = zeroshot.amostra_estratificada(teste, por_classe=5)
    assert primeira == [0, 1, 2]
    assert zeroshot.amostra_estratificada(teste, por_classe=1, semente=7) == zeroshot.amostra_estratificada(
        teste, por_classe=1, semente=7)


def test_classificar_le_a_resposta_do_ollama(monkeypatch):
    pedidos = []

    class Resposta(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def falso_urlopen(req, timeout):
        pedidos.append((req.full_url, json.loads(req.data), timeout))
        return Resposta(json.dumps({"message": {"content": "saldo_errado"}}).encode())

    monkeypatch.setattr(zeroshot.urllib.request, "urlopen", falso_urlopen)
    assert zeroshot.classificar("meu saldo está errado", ROTULOS, "modelo-x", "http://ollama") == "saldo_errado"
    url, corpo, _ = pedidos[0]
    assert url == "http://ollama/api/chat"
    assert corpo["model"] == "modelo-x"
    assert "taxa_extra" in corpo["messages"][0]["content"]
    assert corpo["messages"][1]["content"] == "meu saldo está errado"


def test_rodar_conta_respostas_fora_da_lista_e_chama_o_progresso(monkeypatch):
    respostas = iter(["cartao_perdido", "cartao_perdida", "nao sei"])
    monkeypatch.setattr(zeroshot, "classificar", lambda *a: next(respostas))
    teste = [Exemplo("f1", "cartao_perdido"), Exemplo("f2", "cartao_perdido"), Exemplo("f3", "taxa_extra")]
    vistos = []
    prev, extras = zeroshot.rodar(teste, ROTULOS, [0, 1, 2], progresso=lambda n, t: vistos.append((n, t)))
    assert prev == ["cartao_perdido", "cartao_perdido", None]
    assert extras["respostas_fora_da_lista"] == 2
    assert vistos == [(1, 3), (2, 3), (3, 3)]
