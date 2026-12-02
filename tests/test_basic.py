import asymgram as ag
import json
import pytest
from asymgram.error_checker import check_conllu_text


SIDECAR_SAMPLE = """# sent_id = duplicate
# text = can't go
1-2\tcan't\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No
1\tca\tcan\tAUX\t_\tMood=Ind|Tense=Pres\t3\taux\t_\tTimeStart=10|Custom=Yes
2\tn't\tnot\tPART\t_\t_\t3\tadvmod\t_\t_
3\tgo\tgo\tVERB\t_\tVerbForm=Inf\t0\troot\t_\tTimeEnd=20
3.1\textra\textra\tX\t_\t_\t_\t_\t3:dep\tFlag

# sent_id = duplicate
1\the\the\tPRON\t_\tTense=Past\t0\troot\t_\tTimeStart=30
"""


def test_feature_sidecar_round_trip(tmp_path):
    source = tmp_path / "sample.conllu"
    source.write_text(SIDECAR_SAMPLE, encoding="utf-8")
    slim, sidecar = ag.detach_features(source, feats=["Tense"], misc=["TimeStart", "Flag"])
    slim_text = slim.read_text(encoding="utf-8")
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert slim_text.startswith("# asymgram_feature_sidecar = sample.features.json\n")
    assert "Mood=Ind\t3\taux" in slim_text and "Custom=Yes" in slim_text
    assert data["sentences"][0]["tokens"][-1]["misc"] == {"Flag": None}
    assert source.read_text(encoding="utf-8") == SIDECAR_SAMPLE
    restored = ag.attach_features(slim, sidecar)
    assert restored.read_text(encoding="utf-8") == SIDECAR_SAMPLE


def test_feature_sidecar_rejects_conflicts_changes_and_overwrite(tmp_path):
    source = tmp_path / "sample.conllu"
    source.write_text(SIDECAR_SAMPLE, encoding="utf-8")
    slim, sidecar = ag.detach_features(source, feats=["Tense"], misc=["TimeStart"])
    with pytest.raises(FileExistsError):
        ag.detach_features(source, feats=["Tense"])
    original_slim = slim.read_text(encoding="utf-8")
    slim.write_text(original_slim.replace("Mood=Ind\t3\taux", "Mood=Ind|Tense=Future\t3\taux"), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting FEATS"):
        ag.attach_features(slim, sidecar)
    assert not (tmp_path / "sample.detached.restored.conllu").exists()
    slim.write_text(original_slim.replace("Custom=Yes", "Custom=Yes|TimeStart=10"), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting MISC"):
        ag.attach_features(slim, sidecar)
    slim.write_text(original_slim.replace("\tgo\tgo\tVERB", "\twent\tgo\tVERB"), encoding="utf-8")
    with pytest.raises(ValueError, match="Token identity mismatch"):
        ag.attach_features(slim, sidecar)
    slim.write_text(original_slim, encoding="utf-8")
    other = json.loads(sidecar.read_text(encoding="utf-8"))
    other["sidecar_id"] = "wrong"
    sidecar.write_text(json.dumps(other), encoding="utf-8")
    with pytest.raises(ValueError, match="identity"):
        ag.attach_features(slim, sidecar)
    sidecar.write_text('{"format":"a","format":"b"}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        ag.attach_features(slim, sidecar)


def test_feature_sidecar_validates_selection_and_duplicate_attributes(tmp_path):
    source = tmp_path / "sample.conllu"
    source.write_text(SIDECAR_SAMPLE, encoding="utf-8")
    with pytest.raises(ValueError, match="Select at least one"):
        ag.detach_features(source)
    with pytest.raises(TypeError, match="sequence"):
        ag.detach_features(source, feats="Tense")
    with pytest.raises(ValueError, match="Duplicate"):
        ag.detach_features(source, misc=["Flag", "Flag"])
    source.write_text(SIDECAR_SAMPLE.replace("Mood=Ind|Tense=Pres", "Tense=Past|Tense=Pres"), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate FEATS"):
        ag.detach_features(source, feats=["Tense"])


DEPS_SAMPLE = """# sent_id = dep-test
1\tA\ta\tNOUN\t_\tCase=Nom\t3\tnsubj\t2:nsubj|3:nsubj:pass|3.1:obl:in\tSpaceAfter=No|Flag
2\tsees\tsee\tVERB\t_\tTense=Pres\t0\troot\t0:root\t_
3\tit\tit\tPRON\t_\t_\t2\tobj\t2:obj\tTime=5
3.1\tgo\tgo\tVERB\t_\t_\t_\t_\t2:conj\t_
"""


def test_sidecar_restore_legacy_partial_deps(tmp_path):
    source = tmp_path / "a.conllu"
    source.write_text(DEPS_SAMPLE, encoding="utf-8")
    slim, side = ag.detach_features(source, columns=["DEPS"], feats=["Tense"])
    payload = json.loads(side.read_text(encoding="utf-8"))
    payload["selected"]["columns"] = []
    payload["selected"]["deps"] = ["nsubj:pass"]
    records = iter(payload["sentences"][0]["tokens"])
    lines = slim.read_text(encoding="utf-8").splitlines(keepends=True)
    for index, line in enumerate(lines):
        if not line.strip() or line.startswith("#"):
            continue
        saved = next(records)
        original = saved["deps"]
        saved["deps"] = [edge for edge in original if edge.partition(":")[2] == "nsubj:pass"]
        columns = line.rstrip("\n").split("\t")
        columns[8] = "|".join(edge for edge in original if edge not in saved["deps"]) or "_"
        lines[index] = "\t".join(columns) + "\n"
    slim.write_text("".join(lines), encoding="utf-8")
    side.write_text(json.dumps(payload), encoding="utf-8")
    assert ag.attach_features(slim, side).read_text(encoding="utf-8") == DEPS_SAMPLE


def test_sidecar_detach_whole_columns_and_mixed_selection(tmp_path):
    source = tmp_path / "a.conllu"
    source.write_text(DEPS_SAMPLE, encoding="utf-8")
    slim, side = ag.detach_features(source, columns=["deps", "MISC"], feats=["Tense"])
    text = slim.read_text(encoding="utf-8")
    assert "# asymgram_detached_deps = *" in text
    assert "# asymgram_detached_misc = *" in text
    assert "Case=Nom" in text and "Tense=Pres" not in text
    assert "2:nsubj" not in text and "SpaceAfter=No" not in text
    assert ag.attach_features(slim, side).read_text(encoding="utf-8") == DEPS_SAMPLE


def test_sidecar_detach_all_three_columns(tmp_path):
    source = tmp_path / "a.conllu"
    source.write_text(DEPS_SAMPLE, encoding="utf-8")
    slim, side = ag.detach_features(source, columns=["FEATS", "MISC", "DEPS"], feats=["Tense"])
    text = slim.read_text(encoding="utf-8")
    assert "# asymgram_detached_feats = *" in text
    assert "Case=Nom" not in text and "Tense=Pres" not in text
    assert "2:nsubj" not in text and "SpaceAfter=No" not in text
    assert ag.attach_features(slim, side).read_text(encoding="utf-8") == DEPS_SAMPLE


def test_sidecar_whole_deps_conflict(tmp_path):
    source = tmp_path / "a.conllu"
    source.write_text(DEPS_SAMPLE, encoding="utf-8")
    slim, side = ag.detach_features(source, columns=["DEPS"])
    text = slim.read_text(encoding="utf-8")
    slim.write_text(text.replace("3\tnsubj\t_\tSpaceAfter", "3\tnsubj\t2:obj\tSpaceAfter"), encoding="utf-8")
    with pytest.raises(ValueError, match="Conflicting DEPS column"):
        ag.attach_features(slim, side)
    assert not (tmp_path / "a.detached.restored.conllu").exists()
    slim.write_text(text, encoding="utf-8")
    assert ag.attach_features(slim, side).read_text(encoding="utf-8") == DEPS_SAMPLE


def test_sidecar_v1_compatibility_and_unselected_misc(tmp_path):
    source = tmp_path / "a.conllu"
    source.write_text(DEPS_SAMPLE, encoding="utf-8")
    slim, side = ag.detach_features(source, feats=["Case"], misc=["Time"])
    payload = json.loads(side.read_text(encoding="utf-8"))
    payload["version"] = 1
    payload["selected"] = {"feats": ["Case"], "misc": ["Time"]}
    for sentence in payload["sentences"]:
        for token in sentence["tokens"]:
            token.pop("deps")
    side.write_text(json.dumps(payload), encoding="utf-8")
    assert ag.attach_features(slim, side).read_text(encoding="utf-8") == DEPS_SAMPLE
    other = tmp_path / "b.conllu"
    other.write_text(DEPS_SAMPLE.replace("SpaceAfter=No|Flag", "Flag|Flag"), encoding="utf-8")
    slim2, side2 = ag.detach_features(other, columns=["DEPS"])
    assert ag.attach_features(slim2, side2).read_text(encoding="utf-8") == other.read_text(encoding="utf-8")


def test_sidecar_rejects_invalid_deps_and_selection(tmp_path):
    source = tmp_path / "a.conllu"
    source.write_text(DEPS_SAMPLE, encoding="utf-8")
    with pytest.raises(ValueError, match="only FEATS"):
        ag.detach_features(source, columns=["HEAD"])
    with pytest.raises(ValueError, match="Duplicate column"):
        ag.detach_features(source, columns=["deps", "DEPS"])
    with pytest.raises(TypeError, match="deps"):
        ag.detach_features(source, deps=["nsubj"])
    source.write_text(DEPS_SAMPLE.replace("2:nsubj|3:nsubj:pass", "2:nsubj|2:nsubj"), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate DEPS"):
        ag.detach_features(source, columns=["DEPS"])


SAMPLE = """
# sent_id = demo-1
# text = I saw her.
1	I	_	PRON	_	_	2	nsubj	2:nsubj	_
2	saw	_	VERB	_	_	0	root	0:root	_
3	her	_	PRON	_	_	2	obj	2:obj	SpaceAfter=No
4	.	_	PUNCT	_	_	2	punct	2:punct	_
"""


def test_parse_and_root():
    sentences = ag.parse(SAMPLE)
    assert sentences[0].get_roottoken().form == "saw"
    assert sentences.to_tokenized_text() == "I saw her ."


def test_error_checker_clean_sample_has_no_errors():
    diagnostics = check_conllu_text(SAMPLE, include_corpus_checks=False)
    assert [d for d in diagnostics if d.level == "ERROR"] == []


def test_pdf_report_handles_multiple_locations_and_markup(tmp_path):
    pytest.importorskip("reportlab")
    from asymgram.error_checker import _write_pdf_report

    report = "# Report & <example>\n| sent=one<br>sent=two | A & B < C |\n"
    output = tmp_path / "report.pdf"
    _write_pdf_report(report, output)
    assert output.read_bytes().startswith(b"%PDF-")

    text = SAMPLE.replace("demo-1", "first").replace("2\tnsubj", "1\tnsubj")
    text += SAMPLE.replace("demo-1", "second").replace("2\tnsubj", "1\tnsubj")
    markdown = ag.generate_error_report(text, tmp_path / "diagnostics.pdf")
    assert "<br>" in markdown
    assert (tmp_path / "diagnostics.pdf").read_bytes().startswith(b"%PDF-")
