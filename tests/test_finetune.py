import base64
import gzip
import json

import pytest

from finetune_atendimento import dados, metricas, relatorio, zeroshot
from finetune_atendimento.cli import main
from finetune_atendimento.dados import Exemplo

TESTE = [Exemplo(f"frase {i}", r) for i, r in enumerate(["a", "a", "b", "b", "c", "c"])]


def test_metricas_acuracia_f1_e_confusoes():
    m = metricas.avaliar(["a", "a", "b", "c"], ["a", "b", "b", None])
    assert m["acuracia"] == 0.5 and m["sem_resposta"] == 1
    assert m["f1_por_classe"]["c"] == 0.0
    assert {"verdade": "a", "previsto": "b", "vezes": 1} in m["confusoes"]


def test_metricas_tamanhos_diferentes_levanta_erro():
    with pytest.raises(ValueError, match="tamanhos diferentes"):
        metricas.avaliar(["a", "b"], ["a"])


def test_metricas_salvar_grava_json_legivel(tmp_path):
    caminho = tmp_path / "novo" / "x.json"  # a pasta ainda não existe
    m = metricas.avaliar(["a", "b"], ["a", "b"])
    dados = metricas.salvar(caminho, "teste", m, {"ms_por_exemplo": 2}, ["a", "b"])
    lido = json.loads(caminho.read_text(encoding="utf-8"))
    assert lido == dados
    assert lido["abordagem"] == "teste" and lido["acuracia"] == 1.0 and lido["previsoes"] == ["a", "b"]


def test_carregar_ignora_linhas_em_branco_e_tira_espacos(tmp_path):
    (tmp_path / "train.csv").write_text("frase,rotulo\n oi ,a\n,\nsem rotulo,\ntchau,b\n", encoding="utf-8")
    (tmp_path / "test.csv").write_text("frase,rotulo\nx,c\n", encoding="utf-8")
    treino = dados.carregar("train", tmp_path)  # arquivos já existem: não baixa nada
    assert treino == [Exemplo("oi", "a"), Exemplo("tchau", "b")]
    assert dados.rotulos(treino + dados.carregar("test", tmp_path)) == ["a", "b", "c"]


def test_amostra_estratificada_e_deterministica():
    a = zeroshot.amostra_estratificada(TESTE, por_classe=1)
    assert a == zeroshot.amostra_estratificada(TESTE, por_classe=1)
    assert sorted(TESTE[i].rotulo for i in a) == ["a", "b", "c"]


def test_normalizar_resposta_do_llm():
    rotulos = ["chegada_do_cartão", "cancelar_transferência"]
    assert zeroshot.normalizar_resposta("chegada_do_cartão", rotulos) == ("chegada_do_cartão", True)
    assert zeroshot.normalizar_resposta("`Cancelar transferência`.", rotulos) == ("cancelar_transferência", True)
    assert zeroshot.normalizar_resposta("chegada do cartao", rotulos) == ("chegada_do_cartão", False)
    assert zeroshot.normalizar_resposta("não sei", rotulos) == (None, False)


def test_relatorio_compara_na_mesma_amostra():
    completa = {"abordagem": "ML clássico (x)", **metricas.avaliar([e.rotulo for e in TESTE], ["a"] * 6),
                "previsoes": ["a"] * 6, "ms_por_exemplo": 0.1, "segundos_treino": 1, "tamanho_mb": 1200}
    amostra = [0, 2, 4]
    llm = {"abordagem": "LLM sem treino (y)", **metricas.avaliar(["a", "b", "c"], ["a", "b", "c"]),
           "previsoes": ["a", "b", "c"], "indices_amostra": amostra, "ms_por_exemplo": 900, "respostas_fora_da_lista": 2}
    pagina = relatorio.gerar([llm, completa], TESTE)
    assert "mesma amostra (3 frases" in pagina and "1.200 MB" in pagina and "2 respostas fora" in pagina


def test_importar_resultado_do_colab(tmp_path, monkeypatch):
    from finetune_atendimento import cli

    monkeypatch.setattr(cli, "_teste_e_rotulos", lambda: (TESTE, TESTE, ["a", "b", "c"]))
    carga = {"bertimbau": {"abordagem": "BERTimbau ajustado", "previsoes": ["a", "a", "b", "b", "c", "a"],
                           "ms_por_exemplo": 0.4, "acuracia": 0}}
    linha = "INICIO" + base64.b64encode(gzip.compress(json.dumps(carga).encode())).decode() + "FIM"
    (tmp_path / "saida.txt").write_text(f"lixo antes\n{linha}\nlixo depois", encoding="utf-8")
    assert main(["--pasta", str(tmp_path), "importar-colab", str(tmp_path / "saida.txt")]) == 0
    salvo = json.loads((tmp_path / "bertimbau.json").read_text(encoding="utf-8"))
    assert round(salvo["acuracia"], 4) == round(5 / 6, 4)  # recalculado aqui, não confiando no número do Colab


def test_importar_colab_cria_a_pasta_de_resultados_ausente(tmp_path, monkeypatch):
    from finetune_atendimento import cli

    monkeypatch.setattr(cli, "_teste_e_rotulos", lambda: (TESTE, TESTE, ["a", "b", "c"]))
    carga = {"bertimbau": {"abordagem": "BERTimbau ajustado", "previsoes": ["a", "a", "b", "b", "c", "c"]}}
    linha = "INICIO" + base64.b64encode(gzip.compress(json.dumps(carga).encode())).decode() + "FIM"
    (tmp_path / "saida.txt").write_text(linha, encoding="utf-8")
    nova = tmp_path / "ainda" / "nao" / "existe"
    assert main(["--pasta", str(nova), "importar-colab", str(tmp_path / "saida.txt")]) == 0
    assert (nova / "bertimbau.json").is_file()


def test_importar_colab_com_carga_de_formato_errado_da_erro_claro(tmp_path, capsys, monkeypatch):
    from finetune_atendimento import cli

    monkeypatch.setattr(cli, "_teste_e_rotulos", lambda: (TESTE, TESTE, ["a", "b", "c"]))
    for carga in ([1, 2], {"x": 5}, {"x": {"abordagem": "sem previsões"}}, {"x": {"previsoes": ["a"]}}):
        linha = "INICIO" + base64.b64encode(gzip.compress(json.dumps(carga).encode())).decode() + "FIM"
        (tmp_path / "saida.txt").write_text(linha, encoding="utf-8")
        assert main(["--pasta", str(tmp_path), "importar-colab", str(tmp_path / "saida.txt")]) == 2
        assert "`previsoes` de 6 itens" in capsys.readouterr().err


def test_importar_colab_recusa_nome_com_caminho_e_previsoes_que_nao_sao_texto(tmp_path, capsys, monkeypatch):
    from finetune_atendimento import cli

    monkeypatch.setattr(cli, "_teste_e_rotulos", lambda: (TESTE, TESTE, ["a", "b", "c"]))
    pasta = tmp_path / "res"
    for chave, previsoes, trecho in (("../fora", ["a"] * 6, "Nome de abordagem inválido"),
                                     ("ok", [1, 2, 3, 4, 5, 6], "devem ser textos")):
        carga = {chave: {"abordagem": "x", "previsoes": previsoes}}
        linha = "INICIO" + base64.b64encode(gzip.compress(json.dumps(carga).encode())).decode() + "FIM"
        (tmp_path / "saida.txt").write_text(linha, encoding="utf-8")
        assert main(["--pasta", str(pasta), "importar-colab", str(tmp_path / "saida.txt")]) == 2
        assert trecho in capsys.readouterr().err
    assert not (tmp_path / "fora.json").exists() and not pasta.exists()


def test_importar_colab_com_entrada_ruim_da_erro_claro(tmp_path, capsys):
    pasta = ["--pasta", str(tmp_path), "importar-colab"]
    assert main([*pasta, str(tmp_path / "nao-existe.txt")]) == 2
    assert "Arquivo não encontrado" in capsys.readouterr().err
    sem_marca = tmp_path / "sem.txt"
    sem_marca.write_text("só lixo do notebook", encoding="utf-8")
    assert main([*pasta, str(sem_marca)]) == 2
    assert "INICIO...FIM" in capsys.readouterr().err
    sem_fim = tmp_path / "semfim.txt"
    sem_fim.write_text("INICIOabc", encoding="utf-8")
    assert main([*pasta, str(sem_fim)]) == 2
    assert "INICIO...FIM" in capsys.readouterr().err
    for carga in ("###", base64.b64encode(b"nao e gzip").decode(), base64.b64encode(gzip.compress(b"{x")).decode()):
        arq = tmp_path / "ruim.txt"
        arq.write_text(f"INICIO{carga}FIM", encoding="utf-8")
        assert main([*pasta, str(arq)]) == 2
        assert "truncado ou corrompido" in capsys.readouterr().err
    latin = tmp_path / "latin.txt"
    latin.write_bytes("INICIO café FIM".encode("latin-1"))
    assert main([*pasta, str(latin)]) == 2
    assert "UTF-8" in capsys.readouterr().err


def test_relatorio_le_resultado_salvo_com_bom(tmp_path, capsys, monkeypatch):
    from finetune_atendimento import cli

    monkeypatch.setattr(cli, "_teste_e_rotulos", lambda: (TESTE, TESTE, ["a", "b", "c"]))
    (tmp_path / "bom.json").write_bytes(b"\xef\xbb\xbf{}")  # Bloco de Notas grava assim
    assert main(["--pasta", str(tmp_path), "relatorio", "--html", str(tmp_path / "r.html")]) == 2
    erro = capsys.readouterr().err
    assert "não é um JSON válido" not in erro and "falta `abordagem`" in erro


def test_relatorio_com_pasta_ausente_html_em_pasta_ou_json_ruim_da_erro_claro(tmp_path, capsys, monkeypatch):
    from finetune_atendimento import cli

    monkeypatch.setattr(cli, "_teste_e_rotulos", lambda: (TESTE, TESTE, ["a", "b", "c"]))
    assert main(["--pasta", str(tmp_path / "nada"), "relatorio", "--html", str(tmp_path / "r.html")]) == 2
    assert "Pasta de resultados não encontrada" in capsys.readouterr().err
    assert main(["--pasta", str(tmp_path), "relatorio", "--html", str(tmp_path)]) == 2
    assert "é uma pasta" in capsys.readouterr().err
    (tmp_path / "quebrado.json").write_text("{nao eh json", encoding="utf-8")
    assert main(["--pasta", str(tmp_path), "relatorio", "--html", str(tmp_path / "r.html")]) == 2
    assert "quebrado.json não é um JSON válido" in capsys.readouterr().err
    (tmp_path / "quebrado.json").write_text("[" * 5000, encoding="utf-8")
    assert main(["--pasta", str(tmp_path), "relatorio", "--html", str(tmp_path / "r.html")]) == 2
    assert "quebrado.json não é um JSON válido" in capsys.readouterr().err
    for conteudo in ("{}", "[1]"):  # JSON válido, mas não é um resultado salvo: antes dava KeyError/TypeError
        (tmp_path / "quebrado.json").write_text(conteudo, encoding="utf-8")
        assert main(["--pasta", str(tmp_path), "relatorio", "--html", str(tmp_path / "r.html")]) == 2
        assert "falta `abordagem`" in capsys.readouterr().err
    (tmp_path / "quebrado.json").unlink()
    (tmp_path / "x.json").write_text(json.dumps({"abordagem": "x"}), encoding="utf-8")  # só o nome, sem métricas
    assert main(["--pasta", str(tmp_path), "relatorio", "--html", str(tmp_path / "r.html")]) == 2
    assert "`f1_macro`, `ms_por_exemplo`, `previsoes`" in capsys.readouterr().err
    assert not (tmp_path / "r.html").exists()


@pytest.mark.parametrize("valor", ["0", "-3"])
def test_zeroshot_por_classe_menor_que_um_da_erro_claro(valor, tmp_path, capsys):
    assert main(["--pasta", str(tmp_path), "zeroshot", "--por-classe", valor]) == 2
    assert "--por-classe precisa ser 1 ou mais" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_metricas_sem_exemplos_levanta_valueerror():
    with pytest.raises(ValueError, match="sem exemplos"):
        metricas.avaliar([], [])


def test_relatorio_com_html_dentro_de_arquivo_da_erro_claro(tmp_path, capsys, monkeypatch):
    from finetune_atendimento import cli

    monkeypatch.setattr(cli, "_teste_e_rotulos", lambda: (TESTE, TESTE, ["a", "b", "c"]))
    arquivo = tmp_path / "r.html"
    arquivo.write_text("x", encoding="utf-8")
    assert main(["--pasta", str(tmp_path), "relatorio", "--html", str(arquivo / "sub.html")]) == 2
    assert "dentro de um arquivo" in capsys.readouterr().err
