from finetune_atendimento import dados, relatorio


def test_baixar_so_baixa_o_que_falta(tmp_path, monkeypatch):
    baixados = []
    monkeypatch.setattr(dados.urllib.request, "urlretrieve", lambda url, destino: baixados.append((url, destino)))
    (tmp_path / "train.csv").write_text("ja existe", encoding="utf-8")
    dados.baixar(tmp_path)
    assert [d.name for _, d in baixados] == ["test.csv"]  # train.csv já estava lá: não baixa de novo
    assert baixados[0][0] == dados.URL.format(parte="test")


def test_baixar_cria_a_pasta_que_nao_existe(tmp_path, monkeypatch):
    monkeypatch.setattr(dados.urllib.request, "urlretrieve", lambda url, destino: None)
    destino = tmp_path / "a" / "b"
    dados.baixar(destino)
    assert destino.is_dir()


def test_ms_mostra_a_cpu_so_quando_existe():
    assert relatorio._ms({"ms_por_exemplo": 0.126}) == "0.13 ms"
    assert relatorio._ms({"ms_por_exemplo": 42.4}) == "42 ms"
    texto = relatorio._ms({"ms_por_exemplo": 3.0, "ms_por_exemplo_cpu": 180.0})
    assert "3.00 ms" in texto and "180 ms na CPU" in texto
