import json

from finetune_atendimento import classico, cli, embeddings, zeroshot
from finetune_atendimento.dados import Exemplo

TREINO = [Exemplo("oi", "a"), Exemplo("tchau", "b")]
TESTE = [Exemplo("olá", "a"), Exemplo("adeus", "b"), Exemplo("até", "b")]


def _sem_download(monkeypatch):
    monkeypatch.setattr(cli, "_teste_e_rotulos", lambda: (TREINO, TESTE, ["a", "b"]))


def test_classico_grava_o_resultado_com_o_onde(tmp_path, capsys, monkeypatch):
    _sem_download(monkeypatch)
    monkeypatch.setattr(classico, "rodar", lambda treino, teste: (["a", "b", "a"], {"ms_por_exemplo": 1.0}))
    assert cli.main(["--pasta", str(tmp_path), "classico"]) == 0
    salvo = json.loads((tmp_path / "classico.json").read_text(encoding="utf-8"))
    assert salvo["onde"] == "CPU" and salvo["previsoes"] == ["a", "b", "a"]
    assert salvo["acuracia"] == 0.6667
    assert "clássico: acurácia 0.6667" in capsys.readouterr().out


def test_embeddings_grava_o_resultado_com_o_onde_dado(tmp_path, monkeypatch):
    _sem_download(monkeypatch)
    monkeypatch.setattr(embeddings, "rodar", lambda treino, teste: (["a", "b", "b"], {"ms_por_exemplo": 2.0}))
    assert cli.main(["--pasta", str(tmp_path), "embeddings", "--onde", "GPU"]) == 0
    salvo = json.loads((tmp_path / "embeddings.json").read_text(encoding="utf-8"))
    assert salvo["onde"] == "GPU" and salvo["acuracia"] == 1.0


def test_zeroshot_avalia_so_a_amostra_e_nomeia_o_arquivo_pelo_modelo(tmp_path, capsys, monkeypatch):
    _sem_download(monkeypatch)
    chamadas = []

    def falso_rodar(teste, rotulos, indices, modelo, url, progresso):
        chamadas.append((indices, modelo, url))
        return ["a", None], {"respostas_fora_da_lista": 1, "ms_por_exemplo": 5.0}

    monkeypatch.setattr(zeroshot, "rodar", falso_rodar)
    assert cli.main(["--pasta", str(tmp_path), "zeroshot", "--por-classe", "1", "--modelo", "m:1b"]) == 0
    indices, modelo, url = chamadas[0]
    assert len(indices) == 2 and modelo == "m:1b" and url == "http://localhost:11434"
    salvo = json.loads((tmp_path / "zeroshot-m-1b.json").read_text(encoding="utf-8"))
    assert salvo["indices_amostra"] == indices and salvo["custo_por_1000"] == 0.0
    assert salvo["sem_resposta"] == 1
    assert "1 fora da lista" in capsys.readouterr().out
