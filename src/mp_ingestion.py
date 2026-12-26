"""Resilient MP->PLV/RDF and CN vetoes collector with cascading PDF extraction (FEAT-005 S3)."""

from __future__ import annotations

import argparse
import json
import logging
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.pdf_extraction import CascadeResult, extract_with_cascade

logger = logging.getLogger(__name__)

CAMARA_BASE = "https://dadosabertos.camara.leg.br/api/v2"
SENADO_BASE = "https://legis.senado.leg.br/dadosabertos"
SENADO_VETOS_URL = "https://legis.senado.leg.br/dadosabertos/dados/ListaVetosAnoCN{ano}.xml"

_ARTICLE_RE = re.compile(r"\bArt\.\s*\d+", re.IGNORECASE)
_PARAGRAPH_RE = re.compile(r"§\s*\d+|Par[aá]grafo\s+[uú]nico", re.IGNORECASE)
_IDENT_RE = re.compile(r"\bMPV\s+(\d+)\s*/\s*(\d{4})\b", re.IGNORECASE)


@dataclass(frozen=True)
class ExtractionOutcome:
    """Structured result returned by cascading MP text extraction."""

    cascade: CascadeResult | None
    plvs: list[dict[str, Any]]
    n_pareceres: int
    signature_date: str | None
    conversion_status: str


@dataclass(frozen=True)
class IngestionReport:
    """Summary telemetry returned by a completed MP->PLV ingestion run."""

    start_year: int
    end_year: int
    total_mpvs: int
    converted_with_text: int
    scanned_only_skipped: int
    errors: int
    counts_by_year: dict[int, int]
    senado_fallback_recovered: int = 0
    conversion_diagnostics_by_year: dict[int, dict[str, int]] = field(default_factory=dict)


def build_resilient_session() -> requests.Session:
    """Build a requests.Session configured with exponential backoff on 429/5xx."""
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "LegislaML-MPPLVCollector/0.1"})
    return session


def extract_structural_features(
    text: str,
    page_count: int,
    has_plv: bool,
    n_pareceres: int,
) -> dict[str, int]:
    """Compute pure structural and legislative-process features without scaling leakage."""
    return {
        "char_count": len(text),
        "word_count": len(text.split()),
        "n_artigos": len(_ARTICLE_RE.findall(text)),
        "n_paragrafos": len(_PARAGRAPH_RE.findall(text)),
        "has_plv": int(bool(has_plv)),
        "n_pareceres": int(n_pareceres),
        "page_count": int(page_count),
    }


def _safe_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None and str(value).strip() != "" else None
    except (TypeError, ValueError):
        return None


class MPPLVCollector:
    """Collect pre-sanction MP->PLV/RDF texts and CN presidential veto labels."""

    def __init__(
        self,
        base_dir: Path | str = "data/raw/mpv",
        out_dir: Path | str = "data/processed",
        timeout: tuple[float, float] = (10.0, 60.0),
        sleep_seconds: float = 0.5,
        session: requests.Session | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.out_dir = Path(out_dir)
        self.timeout = timeout
        self.sleep_seconds = sleep_seconds
        self.session = session or build_resilient_session()
        self.errors = 0

    def _sleep_if_needed(self) -> None:
        if self.sleep_seconds > 0:
            time.sleep(self.sleep_seconds)

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> Any:
        self._sleep_if_needed()
        resp = self.session.get(
            url,
            params=params,
            timeout=self.timeout,
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        return resp.json()

    def _get_bytes(self, url: str) -> bytes:
        self._sleep_if_needed()
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        return resp.content

    def fetch_mpvs_by_year(self, year: int) -> list[dict[str, Any]]:
        """Fetch paginated MPV propositions for a given year from Camara API v2."""
        items: list[dict[str, Any]] = []
        seen_ids: set[int] = set()
        next_url: str | None = f"{CAMARA_BASE}/proposicoes"
        params: dict[str, Any] | None = {"siglaTipo": "MPV", "ano": year, "itens": 100}

        while next_url:
            try:
                payload = self._get_json(next_url, params=params)
            except Exception as exc:
                logger.error("Failed to list MPVs for year=%s url=%s: %s", year, next_url, exc)
                self.errors += 1
                break
            params = None
            for item in payload.get("dados", []):
                pid = _safe_int(item.get("id"))
                if pid is not None and pid not in seen_ids:
                    seen_ids.add(pid)
                    items.append(item)
            links = payload.get("links", [])
            next_url = next((lk.get("href") for lk in links if lk.get("rel") == "next"), None)

        return items

    def fetch_cn_vetoes_by_year(
        self, year: int
    ) -> dict[tuple[str, int, int], list[dict[str, Any]]]:
        """Fetch CN vetoes XML (without /cn/) filtering MateriaVetada/Sigla in {MPV, PLV}."""
        url = SENADO_VETOS_URL.format(ano=year)
        try:
            xml_bytes = self._get_bytes(url)
            root = ET.fromstring(xml_bytes)
        except Exception as exc:
            logger.error("Failed to fetch CN vetoes for year=%s url=%s: %s", year, url, exc)
            self.errors += 1
            return {}

        vetoes_by_key: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
        for veto_el in root.findall("./Vetos/Veto") or root.findall(".//Veto"):
            sigla = (veto_el.findtext("./MateriaVetada/Sigla") or "").strip().upper()
            if sigla not in {"MPV", "PLV"}:
                continue
            numero = _safe_int(veto_el.findtext("./MateriaVetada/Numero"))
            ano = _safe_int(veto_el.findtext("./MateriaVetada/Ano"))
            if numero is None or ano is None:
                continue
            entry = {
                "codigo_materia": veto_el.findtext("./CodigoMateria"),
                "url_dispositivos": veto_el.findtext("./UrlDispositivos"),
                "veto_year": year,
            }
            vetoes_by_key.setdefault((sigla, numero, ano), []).append(entry)
        return vetoes_by_key

    def build_veto_index(
        self,
        start_year: int,
        end_year: int,
        max_veto_year: int = 2026,
    ) -> dict[tuple[str, int, int], list[dict[str, Any]]]:
        """Build multi-year CN veto index covering end_year + 1 for year-end rollovers."""
        upper = min(end_year + 1, max_veto_year)
        combined: dict[tuple[str, int, int], list[dict[str, Any]]] = {}
        for year in range(start_year, upper + 1):
            yearly = self.fetch_cn_vetoes_by_year(year)
            for key, entries in yearly.items():
                combined.setdefault(key, []).extend(entries)
        return combined

    @staticmethod
    def match_vetoes(
        mp_numero: int | None,
        mp_ano: int | None,
        plvs: list[dict[str, Any]],
        veto_index: dict[tuple[str, int, int], list[dict[str, Any]]],
    ) -> tuple[int, int]:
        """Match vetoes by dual key: (MPV, num, year) OR any linked (PLV, num, year)."""
        keys: list[tuple[str, int, int]] = []
        if mp_numero is not None and mp_ano is not None:
            keys.append(("MPV", int(mp_numero), int(mp_ano)))
        for plv in plvs:
            p_num = _safe_int(plv.get("numero"))
            p_ano = _safe_int(plv.get("ano"))
            if p_num is not None and p_ano is not None:
                keys.append(("PLV", p_num, p_ano))

        matched_codes: set[str] = set()
        fallback_count = 0
        for key in keys:
            for entry in veto_index.get(key, []):
                code = entry.get("codigo_materia")
                if code:
                    matched_codes.add(str(code))
                else:
                    fallback_count += 1

        veto_count = len(matched_codes) + fallback_count
        return (1 if veto_count > 0 else 0), veto_count

    def diagnose_conversion(self, mp_record: dict[str, Any]) -> dict[str, Any]:
        """Inspect Senado /processo for normaGerada when Camara /relacionadas lacks PLV."""
        numero = mp_record.get("numero")
        ano = mp_record.get("ano")
        try:
            procs = self._get_json(
                f"{SENADO_BASE}/processo",
                params={"sigla": "MPV", "numero": numero, "ano": ano},
            )
        except Exception as exc:
            logger.error("Failed Senado processo lookup for MPV %s/%s: %s", numero, ano, exc)
            self.errors += 1
            return {
                "conversion_via_senado_norma": False,
                "senado_processo_id": None,
                "norma_gerada": None,
            }

        proc = procs[0] if isinstance(procs, list) and procs else None
        norma = proc.get("normaGerada") if isinstance(proc, dict) else None
        return {
            "conversion_via_senado_norma": bool(norma),
            "senado_processo_id": proc.get("id") if isinstance(proc, dict) else None,
            "norma_gerada": norma,
        }

    def fetch_senado_processos_by_year(self, year: int) -> dict[tuple[int, int], dict[str, Any]]:
        """Pre-index Senado /processo MPV entries for a year in a single request."""
        try:
            procs = self._get_json(
                f"{SENADO_BASE}/processo",
                params={"sigla": "MPV", "ano": year},
            )
        except Exception as exc:
            logger.error("Failed Senado yearly processo index for year=%s: %s", year, exc)
            self.errors += 1
            return {}

        index: dict[tuple[int, int], dict[str, Any]] = {}
        if not isinstance(procs, list):
            return index

        for item in procs:
            if not isinstance(item, dict):
                continue
            numero = _safe_int(item.get("numero"))
            ano = _safe_int(item.get("ano")) or year
            if numero is None:
                ident = str(item.get("identificacao") or "")
                match = _IDENT_RE.search(ident)
                if match:
                    numero = _safe_int(match.group(1))
                    ano = _safe_int(match.group(2)) or year
            if numero is None:
                continue
            index[(numero, ano)] = {
                "senado_processo_id": item.get("id"),
                "norma_gerada": item.get("normaGerada"),
                "raw": item,
            }
        return index

    def _fetch_senado_fallback_docs(
        self,
        mp_numero: int | None,
        mp_ano: int | None,
        senado_proc: dict[str, Any] | None = None,
    ) -> list[tuple[str, str]]:
        if mp_numero is None or mp_ano is None:
            return []
        if senado_proc is not None and senado_proc.get("senado_processo_id"):
            proc_id = senado_proc.get("senado_processo_id")
        else:
            diag = self.diagnose_conversion({"numero": mp_numero, "ano": mp_ano})
            proc_id = diag.get("senado_processo_id")
        if not proc_id:
            return []
        try:
            docs = self._get_json(
                f"{SENADO_BASE}/processo/documento",
                params={"idProcesso": proc_id},
            )
        except Exception as exc:
            logger.error("Failed Senado documents lookup proc_id=%s: %s", proc_id, exc)
            self.errors += 1
            return []

        tier_map = {
            "AVULSO_PLV": "senado_avulso",
            "PROJETO_LEI_CONVERSAO": "senado_plv",
            "AUTOGRAFO": "senado_autografo",
        }
        ordered: list[tuple[str, str]] = []
        if isinstance(docs, list):
            for target_sigla, tier in tier_map.items():
                for doc in docs:
                    if doc.get("siglaTipo") == target_sigla and doc.get("urlDocumento"):
                        ordered.append((tier, str(doc["urlDocumento"])))
        return ordered

    def _extract_mp_text_cascade(
        self,
        mp_id: int,
        mp_numero: int | None,
        mp_ano: int | None,
        senado_proc: dict[str, Any] | None = None,
    ) -> ExtractionOutcome:
        """Extract pre-sanction text via cascade and classify yearly conversion status."""
        try:
            rel = self._get_json(f"{CAMARA_BASE}/proposicoes/{mp_id}/relacionadas").get("dados", [])
        except Exception as exc:
            logger.error("Failed Camara relacionadas for mp_id=%s: %s", mp_id, exc)
            self.errors += 1
            return ExtractionOutcome(None, [], 0, None, "unconverted_or_expired")

        rdfs = [r for r in rel if r.get("siglaTipo") == "RDF" and r.get("id") is not None]
        plvs = [r for r in rel if r.get("siglaTipo") == "PLV" and r.get("id") is not None]
        pareceres = [r for r in rel if r.get("siglaTipo") in {"PAR", "PRLP", "PRLE"}]

        has_camara_link = bool(rdfs or plvs)
        has_senado_norma = bool(senado_proc and senado_proc.get("norma_gerada"))

        if not has_camara_link and not has_senado_norma:
            return ExtractionOutcome(None, [], len(pareceres), None, "unconverted_or_expired")

        conv_status = "camara_linked" if has_camara_link else "senado_norma_only"

        # Order: latest Camara RDF -> Camara PLV -> Senado Avulso/Autografo
        url_candidates: list[tuple[str, str]] = []
        signature_date: str | None = None

        if has_camara_link:
            for tier, group in (("camara_rdf", reversed(rdfs)), ("camara_plv", reversed(plvs))):
                for item in group:
                    try:
                        det = self._get_json(f"{CAMARA_BASE}/proposicoes/{item['id']}").get(
                            "dados", {}
                        )
                    except Exception as exc:
                        logger.error("Failed Camara detail id=%s: %s", item["id"], exc)
                        self.errors += 1
                        continue
                    if signature_date is None and det.get("dataApresentacao"):
                        signature_date = str(det["dataApresentacao"])[:10]
                    if det.get("urlInteiroTeor"):
                        url_candidates.append((tier, str(det["urlInteiroTeor"])))

            # Try Camara candidates first without downloading Senado unless needed
            for tier, url in url_candidates:
                try:
                    raw_bytes = self._get_bytes(url)
                except Exception as exc:
                    logger.warning("Failed PDF download tier=%s url=%s: %s", tier, url, exc)
                    self.errors += 1
                    continue
                result = extract_with_cascade([(tier, raw_bytes)])
                if result is not None:
                    return ExtractionOutcome(
                        result, plvs, len(pareceres), signature_date, conv_status
                    )

        if signature_date is None and senado_proc:
            raw_proc = senado_proc.get("raw") or {}
            raw_date = raw_proc.get("dataApresentacao") or raw_proc.get("dataUltimaAtualizacao")
            if raw_date:
                signature_date = str(raw_date)[:10]

        # Fallback to Senado /processo/documento
        for tier, url in self._fetch_senado_fallback_docs(
            mp_numero, mp_ano, senado_proc=senado_proc
        ):
            try:
                raw_bytes = self._get_bytes(url)
            except Exception as exc:
                logger.warning("Failed Senado PDF download tier=%s url=%s: %s", tier, url, exc)
                self.errors += 1
                continue
            result = extract_with_cascade([(tier, raw_bytes)])
            if result is not None:
                return ExtractionOutcome(result, plvs, len(pareceres), signature_date, conv_status)

        return ExtractionOutcome(None, plvs, len(pareceres), signature_date, conv_status)

    def run_pipeline(
        self,
        start_year: int = 2015,
        end_year: int = 2026,
        max_veto_year: int = 2026,
    ) -> IngestionReport:
        """Execute resumable MP->PLV ingestion and persist deduplicated clean + feature CSVs."""
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        veto_index = self.build_veto_index(start_year, end_year, max_veto_year=max_veto_year)
        seen_ids: set[int] = set()
        clean_rows: list[dict[str, Any]] = []
        feat_rows: list[dict[str, Any]] = []
        counts_by_year: dict[int, int] = {}
        diagnostics_by_year: dict[int, dict[str, int]] = {}
        total_mpvs = 0
        scanned_only_skipped = 0
        total_senado_recovered = 0

        for year in range(start_year, end_year + 1):
            mpvs = self.fetch_mpvs_by_year(year)
            senado_index = self.fetch_senado_processos_by_year(year)
            year_converted = 0
            year_diag = {
                "camara_linked": 0,
                "senado_norma_only": 0,
                "unconverted_or_expired": 0,
                "senado_fallback_recovered": 0,
            }
            for mp in mpvs:
                mp_id = _safe_int(mp.get("id"))
                if mp_id is None or mp_id in seen_ids:
                    continue
                seen_ids.add(mp_id)
                total_mpvs += 1

                meta_path = self.base_dir / f"{mp_id}_meta.json"
                text_path = self.base_dir / f"{mp_id}_text.txt"

                if meta_path.is_file() and text_path.is_file() and text_path.stat().st_size > 0:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    text = text_path.read_text(encoding="utf-8")
                    cached_status = str(meta.get("conversion_status") or "camara_linked")
                    year_diag[cached_status] = year_diag.get(cached_status, 0) + 1
                    if cached_status == "senado_norma_only":
                        year_diag["senado_fallback_recovered"] += 1
                        total_senado_recovered += 1
                    plv_refs = meta.get("plv_refs") or []
                    if plv_refs or meta.get("numero") is not None:
                        teve_veto, veto_count = self.match_vetoes(
                            _safe_int(meta.get("numero")),
                            _safe_int(meta.get("ano")) or year,
                            plv_refs,
                            veto_index,
                        )
                        meta["teve_veto"] = teve_veto
                        meta["veto_count"] = veto_count
                else:
                    mp_numero = _safe_int(mp.get("numero"))
                    mp_ano = _safe_int(mp.get("ano")) or year
                    senado_proc = (
                        senado_index.get((mp_numero, mp_ano)) if mp_numero is not None else None
                    )
                    outcome = self._extract_mp_text_cascade(
                        mp_id, mp_numero, mp_ano, senado_proc=senado_proc
                    )
                    year_diag[outcome.conversion_status] = (
                        year_diag.get(outcome.conversion_status, 0) + 1
                    )
                    if outcome.cascade is None:
                        if outcome.plvs:
                            scanned_only_skipped += 1
                        continue
                    if outcome.conversion_status == "senado_norma_only":
                        year_diag["senado_fallback_recovered"] += 1
                        total_senado_recovered += 1
                    plv_refs = [
                        {"numero": _safe_int(p.get("numero")), "ano": _safe_int(p.get("ano"))}
                        for p in outcome.plvs
                    ]
                    teve_veto, veto_count = self.match_vetoes(
                        mp_numero, mp_ano, plv_refs, veto_index
                    )
                    text = outcome.cascade.text
                    meta = {
                        "id": mp_id,
                        "numero": mp_numero,
                        "ano": mp_ano,
                        "signature_date": outcome.signature_date or f"{mp_ano}-12-31",
                        "ementa": mp.get("ementa", ""),
                        "source_tier": outcome.cascade.source_tier,
                        "conversion_status": outcome.conversion_status,
                        "has_plv": int(bool(outcome.plvs)),
                        "plv_refs": plv_refs,
                        "n_pareceres": outcome.n_pareceres,
                        "page_count": outcome.cascade.page_count,
                        "teve_veto": teve_veto,
                        "veto_count": veto_count,
                        "veto_marker_count": outcome.cascade.veto_marker_count,
                    }
                    meta_path.write_text(
                        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    text_path.write_text(text, encoding="utf-8")

                year_converted += 1
                clean_rows.append({**meta, "texto_original": text})
                feats = extract_structural_features(
                    text=text,
                    page_count=int(meta["page_count"]),
                    has_plv=bool(meta["has_plv"]),
                    n_pareceres=int(meta["n_pareceres"]),
                )
                feat_rows.append(
                    {
                        "id": meta["id"],
                        "ano": meta["ano"],
                        **feats,
                        "teve_veto": int(meta["teve_veto"]),
                        "veto_count": int(meta["veto_count"]),
                    }
                )

            counts_by_year[year] = year_converted
            diagnostics_by_year[year] = year_diag

        df_clean = pd.DataFrame(clean_rows)
        df_feat = pd.DataFrame(feat_rows)
        if not df_clean.empty:
            df_clean = df_clean.drop_duplicates(subset=["id"])
            df_feat = df_feat.drop_duplicates(subset=["id"])

        df_clean.to_csv(self.out_dir / "mp_plv_clean.csv", index=False)
        df_feat.to_csv(self.out_dir / "mp_plv_features.csv", index=False)

        return IngestionReport(
            start_year=start_year,
            end_year=end_year,
            total_mpvs=total_mpvs,
            converted_with_text=len(df_clean),
            scanned_only_skipped=scanned_only_skipped,
            errors=self.errors,
            counts_by_year=counts_by_year,
            senado_fallback_recovered=total_senado_recovered,
            conversion_diagnostics_by_year=diagnostics_by_year,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Collect pre-sanction MP->PLV corpus and vetoes")
    parser.add_argument("--start-year", type=int, default=2015)
    parser.add_argument("--end-year", type=int, default=2026)
    parser.add_argument("--sleep-seconds", type=float, default=0.5)
    parser.add_argument("--base-dir", default="data/raw/mpv")
    parser.add_argument("--out-dir", default="data/processed")
    args = parser.parse_args(argv)
    if args.sleep_seconds < 0.5:
        parser.error("--sleep-seconds must be >= 0.5 for ethical rate limiting.")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    collector = MPPLVCollector(
        base_dir=args.base_dir,
        out_dir=args.out_dir,
        sleep_seconds=args.sleep_seconds,
    )
    report = collector.run_pipeline(start_year=args.start_year, end_year=args.end_year)
    print(json.dumps(report.__dict__, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
