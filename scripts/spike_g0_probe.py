"""
Spike G0 probe script for MP -> PLV and CN vetoes data availability.

Adjusted after manual sentinel check (2026-11-28):
- Fixed Senado vetoes URL (/dados/ListaVetosAnoCN{ano}.xml, without /cn/).
- Parsed XML strictly via ./Vetos/Veto and MateriaVetada/Sigla == "MPV".
- Enriched PLV/RDF inteiro teor and PAR/PRLP/PRLE links from /relacionadas.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CAMARA_BASE = "https://dadosabertos.camara.leg.br/api/v2"
SENADO_VETOS_URL = "https://legis.senado.leg.br/dadosabertos/dados/ListaVetosAnoCN{ano}.xml"
TIMEOUT = (10, 60)
SLEEP_SECONDS = 0.5

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("spike_g0")


def build_session() -> requests.Session:
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "LegislaML-SpikeG0/0.2"})
    return session


def get_json(
    session: requests.Session, url: str, params: dict[str, Any] | None = None
) -> dict[str, Any]:
    time.sleep(SLEEP_SECONDS)
    resp = session.get(url, params=params, timeout=TIMEOUT, headers={"Accept": "application/json"})
    resp.raise_for_status()
    return resp.json()


def fetch_camara_mpvs(session: requests.Session, ano: int) -> tuple[list[dict[str, Any]], int]:
    errors = 0
    items: list[dict[str, Any]] = []
    next_url: str | None = f"{CAMARA_BASE}/proposicoes"
    params: dict[str, Any] | None = {"siglaTipo": "MPV", "ano": ano, "itens": 100}

    while next_url:
        try:
            payload = get_json(session, next_url, params=params)
        except Exception as exc:
            logger.error("Camara list error year=%s url=%s err=%s", ano, next_url, exc)
            errors += 1
            break
        params = None  # pagination links already include query parameters
        items.extend(payload.get("dados", []))
        links = payload.get("links", [])
        next_url = next((lk.get("href") for lk in links if lk.get("rel") == "next"), None)

    enriched: list[dict[str, Any]] = []
    for prop in items:
        pid = prop.get("id")
        record: dict[str, Any] = {
            "id": pid,
            "numero": prop.get("numero"),
            "ano": prop.get("ano"),
            "has_inteiro_teor": False,
            "plvs": [],
            "rdfs": [],
            "pareceres": [],
            "plv_ou_rdf_com_texto": False,
        }
        try:
            det = get_json(session, f"{CAMARA_BASE}/proposicoes/{pid}").get("dados", {})
            record["urlInteiroTeor"] = det.get("urlInteiroTeor")
            record["has_inteiro_teor"] = bool(det.get("urlInteiroTeor"))
            record["situacao"] = (det.get("statusProposicao") or {}).get("descricaoSituacao")

            rel = get_json(session, f"{CAMARA_BASE}/proposicoes/{pid}/relacionadas").get(
                "dados", []
            )
            for r in rel:
                sigla = r.get("siglaTipo")
                rid = r.get("id")
                if sigla in {"PLV", "RDF"} and rid is not None:
                    r_det = get_json(session, f"{CAMARA_BASE}/proposicoes/{rid}").get("dados", {})
                    entry = {
                        "id": rid,
                        "siglaTipo": sigla,
                        "numero": r.get("numero"),
                        "ano": r.get("ano"),
                        "urlInteiroTeor": r_det.get("urlInteiroTeor"),
                    }
                    if sigla == "PLV":
                        record["plvs"].append(entry)
                    else:
                        record["rdfs"].append(entry)
                    if entry["urlInteiroTeor"]:
                        record["plv_ou_rdf_com_texto"] = True
                elif sigla in {"PAR", "PRLP", "PRLE"}:
                    record["pareceres"].append(
                        {"id": rid, "siglaTipo": sigla, "ementa": r.get("ementa")}
                    )
        except Exception as exc:
            logger.error("Camara detail error year=%s id=%s err=%s", ano, pid, exc)
            errors += 1
        enriched.append(record)

    return enriched, errors


def fetch_senado_vetos(session: requests.Session, ano: int, out_dir: Path) -> tuple[int, int, int]:
    url = SENADO_VETOS_URL.format(ano=ano)
    try:
        time.sleep(SLEEP_SECONDS)
        resp = session.get(url, timeout=TIMEOUT)
        resp.raise_for_status()
        xml_path = out_dir / f"senado_vetos_{ano}.xml"
        xml_path.write_bytes(resp.content)
        root = ET.fromstring(resp.content)
        vetos = root.findall("./Vetos/Veto") or root.findall(".//Veto")
        mpv_vetos = sum(
            1
            for v in vetos
            if (v.findtext("./MateriaVetada/Sigla") or "").strip() in {"MPV", "PLV"}
        )
        return len(vetos), mpv_vetos, 0
    except Exception as exc:
        logger.error("Senado vetos error year=%s url=%s err=%s", ano, url, exc)
        return 0, 0, 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Spike G0 probe for LegislaML (MP -> PLV + Vetos)")
    parser.add_argument("--anos", nargs="+", type=int, default=[2010, 2015, 2019, 2021, 2024])
    parser.add_argument("--out-dir", type=Path, default=Path("reports/spike-g0"))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = build_session()

    print("ano | mps | mp_texto | com_plv | plv_ou_rdf_texto | vetos_cn | vetos_mpv | erros")
    print("-" * 82)
    for ano in args.anos:
        mpvs, err_cam = fetch_camara_mpvs(session, ano)
        veto_count, mpv_vetos, err_sen = fetch_senado_vetos(session, ano, args.out_dir)

        out_json = args.out_dir / f"camara_{ano}.json"
        out_json.write_text(json.dumps(mpvs, ensure_ascii=False, indent=2), encoding="utf-8")

        com_teor = sum(1 for m in mpvs if m["has_inteiro_teor"])
        com_plv = sum(1 for m in mpvs if m["plvs"])
        plv_texto = sum(1 for m in mpvs if m["plv_ou_rdf_com_texto"])
        total_err = err_cam + err_sen
        print(
            f"{ano} | {len(mpvs):3d} | {com_teor:8d} | {com_plv:7d} | "
            f"{plv_texto:16d} | {veto_count:8d} | {mpv_vetos:9d} | {total_err:5d}"
        )


if __name__ == "__main__":
    main()
