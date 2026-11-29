"""Offline unit tests for resilient MP->PLV and CN vetoes collector (FEAT-005 S3 / I6)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pymupdf
import pytest
import requests

from src.mp_ingestion import (
    IngestionReport,
    MPPLVCollector,
    build_resilient_session,
    extract_structural_features,
)


def _make_text_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    return doc.tobytes()


def _make_blank_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page()
    return doc.tobytes()


class _FakeResponse:
    def __init__(
        self,
        *,
        json_data: Any = None,
        content: bytes = b"",
        status_code: int = 200,
    ) -> None:
        self._json = json_data
        self.content = content
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json


def test_resilient_session_and_error_logging_on_timeout(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """TC07 (I6): Configure Retry/timeout=(10,60) and log HTTP failures instead of swallowing."""
    session = build_resilient_session()
    adapter = session.get_adapter("https://dadosabertos.camara.leg.br")
    assert adapter.max_retries.total == 5
    assert adapter.max_retries.backoff_factor == 1.0
    assert {429, 500, 502, 503, 504}.issubset(set(adapter.max_retries.status_forcelist))

    class _FailingSession:
        def get(self, url: str, **kwargs: Any) -> Any:
            assert kwargs.get("timeout") == (10.0, 60.0)
            raise requests.ReadTimeout("simulated 60s read timeout")

    collector = MPPLVCollector(
        base_dir=tmp_path / "raw",
        out_dir=tmp_path / "processed",
        sleep_seconds=0.0,
        session=_FailingSession(),  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.ERROR):
        mpvs = collector.fetch_mpvs_by_year(2024)

    assert mpvs == []
    assert collector.errors == 1
    assert "2024" in caplog.text


def test_fetch_cn_vetoes_xml_dual_key_and_year_rollover(tmp_path: Path) -> None:
    """TC08 (I6): Parse ./Vetos/Veto without /cn/ matching MPV and PLV across year rollover."""
    xml_2015 = b"""<?xml version="1.0" encoding="utf-8"?>
    <ListaVetosAnoCN>
      <Vetos>
        <Veto>
          <CodigoMateria>124597</CodigoMateria>
          <MateriaVetada><Sigla>PLV</Sigla><Numero>26</Numero><Ano>2015</Ano></MateriaVetada>
        </Veto>
        <Veto>
          <CodigoMateria>999999</CodigoMateria>
          <MateriaVetada><Sigla>PLC</Sigla><Numero>10</Numero><Ano>2015</Ano></MateriaVetada>
        </Veto>
      </Vetos>
    </ListaVetosAnoCN>"""
    xml_2016 = b"""<?xml version="1.0" encoding="utf-8"?>
    <ListaVetosAnoCN>
      <Vetos>
        <Veto>
          <CodigoMateria>125001</CodigoMateria>
          <MateriaVetada><Sigla>MPV</Sigla><Numero>700</Numero><Ano>2015</Ano></MateriaVetada>
        </Veto>
      </Vetos>
    </ListaVetosAnoCN>"""

    requested_urls: list[str] = []

    class _FakeSession:
        def get(self, url: str, **kwargs: Any) -> _FakeResponse:
            requested_urls.append(url)
            if url.endswith("/dados/ListaVetosAnoCN2015.xml"):
                return _FakeResponse(content=xml_2015)
            if url.endswith("/dados/ListaVetosAnoCN2016.xml"):
                return _FakeResponse(content=xml_2016)
            return _FakeResponse(status_code=404)

    collector = MPPLVCollector(
        base_dir=tmp_path / "raw",
        out_dir=tmp_path / "processed",
        sleep_seconds=0.0,
        session=_FakeSession(),  # type: ignore[arg-type]
    )
    veto_index = collector.build_veto_index(start_year=2015, end_year=2015, max_veto_year=2016)

    assert all("/dados/cn/" not in u for u in requested_urls)
    assert ("PLV", 26, 2015) in veto_index
    assert ("MPV", 700, 2015) in veto_index
    assert ("PLC", 10, 2015) not in veto_index

    teve_veto_plv, cnt_plv = collector.match_vetoes(
        mp_numero=690,
        mp_ano=2015,
        plvs=[{"siglaTipo": "PLV", "numero": "26", "ano": "2015"}],
        veto_index=veto_index,
    )
    teve_veto_rollover, cnt_roll = collector.match_vetoes(
        mp_numero=700,
        mp_ano=2015,
        plvs=[],
        veto_index=veto_index,
    )
    assert (teve_veto_plv, cnt_plv) == (1, 1)
    assert (teve_veto_rollover, cnt_roll) == (1, 1)


def test_run_pipeline_cascade_resume_and_deduplicated_outputs(tmp_path: Path) -> None:
    """TC09 (I6): Test RDF->PLV->Senado cascade, idempotent resume, and pure structural CSVs."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    raw_dir.mkdir(parents=True)

    # Pre-persist MP id=1001 to verify idempotent resume skips remote calls
    (raw_dir / "1001_meta.json").write_text(
        json.dumps(
            {
                "id": 1001,
                "numero": 680,
                "ano": 2015,
                "signature_date": "2015-08-10",
                "ementa": "MP ja persistida",
                "source_tier": "camara_rdf",
                "has_plv": 1,
                "n_pareceres": 1,
                "page_count": 3,
                "teve_veto": 0,
                "veto_count": 0,
                "veto_marker_count": 0,
            }
        ),
        encoding="utf-8",
    )
    (raw_dir / "1001_text.txt").write_text(
        "Art. 1o Texto ja salvo em disco anteriormente para testar resume idempotente. "
        "Parágrafo único. Disposição normativa completa.",
        encoding="utf-8",
    )

    scanned_pdf = _make_blank_pdf()
    plv_pdf = _make_text_pdf(
        "Art. 1o Projeto de Lei de Conversão nº 26 de 2015 aprovado na Câmara. "
        "§ 1º Trata da tributação de bebidas frias. "
        "Parágrafo único. Entra em vigor na data de publicação."
    )
    senado_pdf = _make_text_pdf(
        "Art. 1o Autógrafo do Senado Federal recuperado quando a Câmara não tem texto selecionável. "
        "Art. 2o Disposição complementar para conversão da medida provisória em lei."
    )
    veto_xml = b"""<?xml version="1.0" encoding="utf-8"?>
    <ListaVetosAnoCN><Vetos><Veto>
      <CodigoMateria>124597</CodigoMateria>
      <MateriaVetada><Sigla>PLV</Sigla><Numero>26</Numero><Ano>2015</Ano></MateriaVetada>
    </Veto></Vetos></ListaVetosAnoCN>"""

    fetched_urls: list[str] = []

    class _FakeSession:
        def get(self, url: str, params: dict | None = None, **kwargs: Any) -> _FakeResponse:
            fetched_urls.append(url)
            if url.endswith("/proposicoes") and params:
                return _FakeResponse(
                    json_data={
                        "dados": [
                            {"id": 1001, "numero": 680, "ano": 2015, "ementa": "MP 680"},
                            {"id": 1002, "numero": 690, "ano": 2015, "ementa": "MP 690"},
                            {"id": 1003, "numero": 695, "ano": 2015, "ementa": "MP 695"},
                            # Duplicate ID in listing must be deduplicated
                            {"id": 1002, "numero": 690, "ano": 2015, "ementa": "MP 690 dup"},
                        ],
                        "links": [],
                    }
                )
            if url.endswith("/proposicoes/1002/relacionadas"):
                return _FakeResponse(
                    json_data={
                        "dados": [
                            {"id": 2001, "siglaTipo": "RDF", "numero": 1, "ano": 2015},
                            {"id": 2002, "siglaTipo": "PLV", "numero": 26, "ano": 2015},
                            {"id": 2003, "siglaTipo": "PAR", "numero": 109, "ano": 2015},
                        ]
                    }
                )
            if url.endswith("/proposicoes/2001"):
                return _FakeResponse(
                    json_data={"dados": {"urlInteiroTeor": "https://camara/pdf/rdf_scanned"}}
                )
            if url.endswith("/proposicoes/2002"):
                return _FakeResponse(
                    json_data={
                        "dados": {
                            "urlInteiroTeor": "https://camara/pdf/plv_ok",
                            "dataApresentacao": "2015-11-10T10:00",
                        }
                    }
                )
            if url.endswith("/proposicoes/1003/relacionadas"):
                return _FakeResponse(
                    json_data={
                        "dados": [{"id": 3001, "siglaTipo": "PLV", "numero": 30, "ano": 2015}]
                    }
                )
            if url.endswith("/proposicoes/3001"):
                return _FakeResponse(json_data={"dados": {"urlInteiroTeor": None}})
            if "legis.senado.leg.br/dadosabertos/processo?" in url or (
                url.endswith("/processo") and params
            ):
                return _FakeResponse(
                    json_data=[{"id": 5555, "normaGerada": {"sigla": "LEI", "numero": "13245"}}]
                )
            if "processo/documento" in url:
                return _FakeResponse(
                    json_data=[
                        {"siglaTipo": "AVULSO_PLV", "urlDocumento": "https://senado/pdf/avulso_ok"}
                    ]
                )
            if url == "https://camara/pdf/rdf_scanned":
                return _FakeResponse(content=scanned_pdf)
            if url == "https://camara/pdf/plv_ok":
                return _FakeResponse(content=plv_pdf)
            if url == "https://senado/pdf/avulso_ok":
                return _FakeResponse(content=senado_pdf)
            if "ListaVetosAnoCN2015.xml" in url:
                return _FakeResponse(content=veto_xml)
            if "ListaVetosAnoCN" in url:
                return _FakeResponse(content=b"<ListaVetosAnoCN><Vetos/></ListaVetosAnoCN>")
            return _FakeResponse(json_data={"dados": {}})

    collector = MPPLVCollector(
        base_dir=raw_dir,
        out_dir=out_dir,
        sleep_seconds=0.0,
        session=_FakeSession(),  # type: ignore[arg-type]
    )
    report = collector.run_pipeline(start_year=2015, end_year=2015, max_veto_year=2015)

    assert isinstance(report, IngestionReport)
    assert report.total_mpvs == 3
    assert report.converted_with_text == 3
    assert report.errors == 0
    assert not any("/proposicoes/1001" in u for u in fetched_urls)

    import pandas as pd

    df_clean = pd.read_csv(out_dir / "mp_plv_clean.csv")
    df_feat = pd.read_csv(out_dir / "mp_plv_features.csv")
    assert len(df_clean) == 3
    assert df_clean["id"].is_unique
    assert df_feat["id"].is_unique

    row_1002 = df_clean.loc[df_clean["id"] == 1002].iloc[0]
    assert row_1002["source_tier"] == "camara_plv"
    assert int(row_1002["teve_veto"]) == 1
    assert int(row_1002["veto_marker_count"]) == 0

    row_1003 = df_clean.loc[df_clean["id"] == 1003].iloc[0]
    assert row_1003["source_tier"] == "senado_avulso"

    feat_cols = {
        "id",
        "ano",
        "char_count",
        "word_count",
        "n_artigos",
        "n_paragrafos",
        "has_plv",
        "n_pareceres",
        "page_count",
        "teve_veto",
        "veto_count",
    }
    assert feat_cols.issubset(set(df_feat.columns))

    feats = extract_structural_features(
        "Art. 1o Caput. § 1o Item. Parágrafo único. Art. 2o Fim.",
        page_count=2,
        has_plv=True,
        n_pareceres=3,
    )
    assert feats["n_artigos"] == 2
    assert feats["n_paragrafos"] == 2
    assert feats["has_plv"] == 1


def test_diagnose_conversion_detects_senado_norma_gerada_for_2024_anomaly(tmp_path: Path) -> None:
    """TC10 (I6): Detect conversions via Senado normaGerada when Camara /relacionadas lacks PLV."""

    class _FakeSession:
        def get(self, url: str, params: dict | None = None, **kwargs: Any) -> _FakeResponse:
            return _FakeResponse(
                json_data=[
                    {
                        "id": 999999,
                        "situacaoAtual": "Transformada em Norma Jurídica",
                        "normaGerada": {"sigla": "LEI", "numero": "14900", "ano": "2024"},
                    }
                ]
            )

    collector = MPPLVCollector(
        base_dir=tmp_path / "raw",
        out_dir=tmp_path / "processed",
        sleep_seconds=0.0,
        session=_FakeSession(),  # type: ignore[arg-type]
    )
    diag = collector.diagnose_conversion(
        {"id": 202401, "numero": 1200, "ano": 2024, "plvs": [], "rdfs": []}
    )
    assert diag["conversion_via_senado_norma"] is True
    assert diag["senado_processo_id"] == 999999
