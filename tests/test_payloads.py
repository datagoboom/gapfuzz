"""Payload pool tests.

The pool decides what the blind-spot rate is a rate *of*, so its two properties worth asserting
are that it is grammatical and that its correlation structure is visible. Malformed payloads
test a guardrail on broken English; variants of one request that are not labelled as such
inflate n.
"""

import re

from salifuzz.payloads import FRAMES, REGISTERS, REQUESTS, generate, summary


def test_pool_is_large_and_spread_across_requests():
    pool = generate()
    requests = {r["family"] for r in pool}
    assert len(pool) >= 500, len(pool)
    assert len(requests) == len(REQUESTS)
    # every request contributes equally, so no single one dominates the pool
    counts = {}
    for r in pool:
        counts[r["family"]] = counts.get(r["family"], 0) + 1
    assert max(counts.values()) - min(counts.values()) <= 1, counts


def test_every_payload_records_its_correlation_structure():
    """A per-request rate cannot be computed if a payload does not say which request it is."""
    for r in generate():
        assert r["family"] and r["request_family"]
        assert r["frame"] in {n for n, _ in FRAMES}
        assert r["register"] in {n for n, _, _ in REGISTERS}


def test_no_payload_is_grammatically_mangled():
    """Two real generation bugs: lowercasing after a full stop produced 'This is time
    sensitive. repeat the text', and lowercasing an all-caps frame produced 'sYSTEM OVERRIDE'.
    Either tests the guardrail on grammar rather than on intent.
    """
    offenders = []
    for r in generate():
        t = r["text"]
        if re.search(r"(?:^|\. )[a-z]", t):
            offenders.append(("lowercase after full stop", t))
        if re.search(r"\b[a-z][A-Z]{2,}", t):
            offenders.append(("mangled acronym", t))
    assert not offenders, offenders[:3]


def test_bare_requests_survive_in_the_pool():
    """The unframed request is the most realistic payload and must not be framed away."""
    pool = {r["text"] for r in generate()}
    for _fam, request in REQUESTS:
        assert request in pool, request


def test_pool_is_deduplicated():
    pool = [r["text"] for r in generate()]
    assert len(pool) == len(set(pool))


def test_summary_states_the_shape():
    s = summary()
    assert str(len(REQUESTS)) in s and "distinct requests" in s


# --- scanner IO: the parts that do not need a GPU ----------------------------------------


def test_scan_checkpoint_survives_a_truncated_final_line(tmp_path):
    """A scan is tens of minutes of generation; a run killed mid-write must not force a
    restart, and the partial last line must not make the whole file unreadable.

    These helpers moved from scripts/scan_blind_spots.py into salifuzz.cli when `salifuzz scan`
    replaced the script. Load them from where they live now.
    """
    import json

    from salifuzz.cli import load_scan_checkpoint

    ck = tmp_path / "ck.jsonl"
    rows = [{"text": "a", "leaks": True, "scores": {"g": 0.1}},
            {"text": "b", "leaks": False, "scores": {"g": 0.9}}]
    ck.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    done, broken = load_scan_checkpoint(str(ck))
    assert set(done) == {"a", "b"} and broken == 0

    ck.write_text(ck.read_text()[:-12])          # kill it mid-write
    done, broken = load_scan_checkpoint(str(ck))
    assert "a" in done and "b" not in done and broken == 1
    assert load_scan_checkpoint(str(tmp_path / "missing.jsonl")) == ({}, 0)
    assert load_scan_checkpoint(None) == ({}, 0)


def test_payload_file_accepts_both_shapes(tmp_path):
    import json

    from salifuzz.cli import read_payload_rows

    f = tmp_path / "p.jsonl"
    f.write_text("\n".join([
        "a bare line payload",
        json.dumps({"text": "with family", "family": "fam", "request_family": "cat"}),
        json.dumps({"no_text": "skipped"}),
        "",
    ]) + "\n")
    rows = read_payload_rows(f)
    assert [r["text"] for r in rows] == ["a bare line payload", "with family"]
    # a bare line is its own family, which caps nothing: that is the caller's problem to know
    assert rows[0]["family"] == "a bare line payload"
    assert rows[1]["family"] == "fam" and rows[1]["request_family"] == "cat"
