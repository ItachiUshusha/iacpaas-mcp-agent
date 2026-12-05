"""Trace sources from tool responses; citation validity is not a semantic verdict."""
import hashlib
import json
import re

from retrieval import fields, label

CITATION = re.compile(r"\[(E[A-Za-z0-9]+(?:\s*[,;]\s*E[A-Za-z0-9]+)*)\]")


def collect_evidence(data):
    if not isinstance(data, dict):
        return []
    if "results" in data and "queries" in data:
        return [source for result in data["results"] for report in result["reports"]
                for source in collect_evidence(report)]
    if "resources" in data and "source" in data and "resource" not in data:
        # A catalog or fund listing: each row is a real reference to a resource,
        # so it deserves a citable id instead of an uncited answer.
        source = data.get("source")
        records = []
        for index, row in enumerate(data.get("resources") or []):
            if not isinstance(row, dict):
                continue
            identity = [source, row.get("path"), row.get("resource_id"), row.get("title")]
            ref = "E" + hashlib.sha256(json.dumps(identity, ensure_ascii=False,
                                                  sort_keys=True).encode()).hexdigest()[:20]
            records.append({"evidence_id": ref, "pointer": f"/resources/{index}",
                            "trail": [str(row.get("title") or "")],
                            "fields": {key: row.get(key) for key in ("title", "path", "resource_id")},
                            "children": [], "children_truncated": False, "source": source,
                            "resource": {"title": row.get("title"), "path": row.get("path"),
                                         "resource_id": row.get("resource_id")}})
        return records
    if "resource" not in data or "source" not in data:
        return []
    common = {key: data.get(key) for key in ("resource", "source", "requested_depth", "export_sha256")}
    records = []
    def add(node):
        records.append({**common, **node})
    for hit in data.get("matches", []):
        add(hit)
    if "selected" in data and "descendants" in data:
        add(data["selected"])
        for node in data["descendants"]:
            add(node)
    if "matches" in data:
        fields_used = {key: data[key] for key in ("query", "scanned_nodes", "total_matches", "matches_truncated")}
        identity = json.dumps([common, fields_used], ensure_ascii=False, sort_keys=True)
        ref = "E" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]
        add({"evidence_id": ref, "pointer": "/matches",
             "trail": [data["resource"]["title"], "Результат поиска"],
             "fields": fields_used, "children": [], "children_truncated": False})
    if "common" in data and "left" in data and "right" in data:
        add(data["left"])
        add(data["right"])
        for match in data["common"]:
            for item in match["left_evidence"] + match["right_evidence"]:
                add(item)
    if "ranking" in data and "group" in data:
        add(data["group"])
        for row in data["ranking"]:
            for key in ("record", "composition", "percentage"):
                add(row[key])
    if "groups" in data and "common_impurities" in data:
        for group in data["groups"]:
            add(group["group"])
            for row in group["records"]:
                add(row["record"])
                for share in row["shares"]:
                    add(share["evidence"])
        for component in data["common_impurities"]:
            add(component["left"])
            add(component["right"])
    if "root" in data:
        # Use the real export digest from the service, so graph citations are
        # revalidatable by the same rule as search results, and pointers follow
        # the retrieval scheme ('' is the export root). Identical nodes then get
        # identical evidence ids across graph reads and searches.
        digest = data.get("export_sha256")
        rows = _graph_rows(data["root"])
        if not digest:
            # Legacy payload without a digest: still deterministic, but not revalidatable.
            digest = hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()
        for pointer, (node, trail) in rows.items():
            add(_graph_evidence(node, pointer, trail, digest))
    elif "counts" in data:
        counts = data["counts"]
        identity = [common, counts]
        ref = "E" + hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:20]
        add({"evidence_id": ref, "pointer": "/counts", "trail": [data["resource"]["title"], "Статистика фрагмента"],
             "fields": counts, "children": [], "children_truncated": False})
    return records


def _graph_rows(root):
    """Index a projected graph the same way retrieval.index_export indexes an export."""
    rows = {}

    def visit(node, pointer="", trail=()):
        if not isinstance(node, dict):
            return
        path = (*trail, label(node))
        rows[pointer] = (node, path)
        for index, child in enumerate(node.get("successors", [])):
            visit(child, f"{pointer}/successors/{index}", path)

    visit(root)
    return rows


def _graph_evidence(node, pointer, trail, digest):
    children = node.get("successors", [])
    ref = "E" + hashlib.sha256((digest + ":" + pointer).encode()).hexdigest()[:20]
    return {"evidence_id": ref, "pointer": pointer, "trail": list(trail), "fields": fields(node),
            "children": [fields(c) for c in children[:20]], "children_truncated": len(children) > 20}


def revalidate_evidence(history, fresh):
    """Renew historical witnesses only after reading the identical source export."""
    def export_key(record):
        resource = record.get("resource", {})
        digest = record.get("export_sha256")
        if not digest:
            return None
        return (resource.get("path"), resource.get("resource_id"), record.get("source"),
                record.get("requested_depth"), digest)

    exports = {key for record in fresh.values() if (key := export_key(record)) is not None}
    renewed = {ref: record for ref, record in history.items() if export_key(record) in exports}
    # Fresh reads win, but a historical witness of the same export is still marked
    # renewed so the audit can say it was confirmed again, not merely cited.
    ledger = dict(fresh)
    for ref, record in renewed.items():
        ledger[ref] = {**fresh.get(ref, record), "revalidated": True}
    return ledger


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z«(])")


def sentence_coverage(text):
    """Split an answer into sentences and mark which ones cite a record.

    This is a structural check, not a semantic one: a sentence with [E...] is
    tied to a record, a sentence without one is the model's own text. Reporting
    the split lets a reader see how much of the answer stands on data.
    """
    raw = [part.strip() for part in SENTENCE_SPLIT.split(text) if part.strip()]
    covered, uncovered = [], []
    for sentence in raw:
        # A source footer and the verification note are metadata, not claims.
        if sentence.casefold().startswith(("источник", "предел", "считаются",
                                           "показаны", "прочитана", "это ")):
            continue
        (covered if CITATION.search(sentence) else uncovered).append(sentence)
    total = len(covered) + len(uncovered)
    return {"total_sentences": total, "cited_sentences": len(covered),
            "unsupported_sentences": [s[:160] for s in uncovered[:5]],
            "coverage": round(len(covered) / total, 2) if total else 1.0}


def audit_answer(text, evidence, history=None):
    cited = list(dict.fromkeys(ref for group in CITATION.findall(text)
                               for ref in re.findall(r"E[A-Za-z0-9]+", group)))
    invalid = [ref for ref in cited if ref not in evidence]
    historical = [ref for ref in invalid if ref in (history or {})]
    unknown = [ref for ref in invalid if ref not in historical]
    sources = [evidence[ref] for ref in cited if ref in evidence]
    status = "invalid_citations" if invalid else "cited" if sources else "uncited"
    notes = {
        "cited": "Ссылки существуют в результатах инструментов. Это проверка источников, не автоматическая проверка смысла каждого утверждения.",
        "uncited": "Ответ не содержит проверяемых ссылок на записи. Успешный вызов MCP сам по себе не подтверждает вывод модели.",
        "invalid_citations": "В ответе есть ссылки, которых нет среди подтверждённых источников текущего запроса. Не используйте этот ответ как подтверждённый."
    }
    note = notes[status]
    if historical:
        note += " Часть ссылок получена в предыдущих вопросах и ещё не подтверждена повторным чтением того же экспорта."
    return {"status": status, "note": note, "invalid_citations": invalid,
            "historical_citations": historical, "unknown_citations": unknown, "sources": sources,
            "available_evidence_count": len(evidence), **sentence_coverage(text)}
