import asymgram as ag


SAMPLE = """
# sent_id = phrase-1
# text = The student has eaten the apple in the garden .
1\tThe\tthe\tDET\t_\t_\t2\tdet\t_\t_
2\tstudent\tstudent\tNOUN\t_\t_\t4\tnsubj\t_\t_
3\thas\thave\tAUX\t_\t_\t4\taux\t_\t_
4\teaten\teat\tVERB\t_\t_\t0\troot\t_\t_
5\tthe\tthe\tDET\t_\t_\t6\tdet\t_\t_
6\tapple\tapple\tNOUN\t_\t_\t4\tobj\t_\t_
7\tin\tin\tADP\t_\t_\t9\tcase\t_\t_
8\tthe\tthe\tDET\t_\t_\t9\tdet\t_\t_
9\tgarden\tgarden\tNOUN\t_\t_\t4\tobl\t_\t_
10\t.\t.\tPUNCT\t_\t_\t4\tpunct\t_\t_
"""


def test_ud_noun_phrase_excludes_case_marker():
    sentence = ag.parse(SAMPLE)[0]
    unit = ag.extract_ud_phrase(sentence, 9, "np")
    prepositional = ag.extract_ud_phrase(sentence, 9, "pp")

    assert unit.token_ids == (8, 9)
    assert [token["form"] for token in unit.tokens] == ["the", "garden"]
    assert 7 not in unit.token_ids
    assert [token["form"] for token in prepositional.tokens] == ["in", "the", "garden"]


def test_verb_group_excludes_object_but_vp_includes_it():
    sentence = ag.parse(SAMPLE)[0]
    group = ag.extract_verb_group(sentence, "eaten")
    phrase = ag.extract_ud_phrase(sentence, "eaten", "vp")

    assert [token["form"] for token in group.tokens] == ["has", "eaten"]
    assert [token["form"] for token in phrase.tokens] == ["has", "eaten", "the", "apple", "the", "garden"]
    assert "apple" not in [token["form"] for token in group.tokens]


def test_phrase_unit_statistics_reports_unit_sizes():
    sentence = ag.parse(SAMPLE)[0]
    stats = ag.phrase_unit_statistics(sentence)

    assert stats["profile"] == "ud_basic"
    assert stats["unit_types"]["verb_group"]["units"] == 1
    assert stats["unit_types"]["verb_group"]["mean_size"] == 2


CLAUSE_SAMPLE = """
# sent_id = clause-1
1\tI\tI\tPRON\t_\t_\t2\tnsubj\t_\t_
2\tknow\tknow\tVERB\t_\t_\t0\troot\t_\t_
3\tthat\tthat\tSCONJ\t_\t_\t5\tmark\t_\t_
4\tshe\tshe\tPRON\t_\t_\t5\tnsubj\t_\t_
5\tleft\tleave\tVERB\t_\t_\t2\tccomp\t_\t_
6\tbecause\tbecause\tSCONJ\t_\t_\t8\tmark\t_\t_
7\tit\tit\tPRON\t_\t_\t8\tnsubj\t_\t_
8\trained\train\tVERB\t_\t_\t5\tadvcl\t_\t_
9\t.\t.\tPUNCT\t_\t_\t2\tpunct\t_\t_
"""


def test_ud_clause_units_are_typed_by_deprel():
    sentence = ag.parse(CLAUSE_SAMPLE)[0]
    complement = ag.extract_ud_clause(sentence, 5, "complement")
    adverbial = ag.extract_ud_clause(sentence, 8, "advcl")

    assert complement.clause_type == "complement_clause"
    assert [token["form"] for token in complement.tokens] == ["that", "she", "left", "because", "it", "rained"]
    assert adverbial.clause_type == "adverbial_clause"
    assert [token["form"] for token in adverbial.tokens] == ["because", "it", "rained"]


COORDINATION_SAMPLE = """
# sent_id = coordination-1
1\tJohn\tJohn\tPROPN\t_\t_\t4\tnsubj\t_\t_
2\tand\tand\tCCONJ\t_\t_\t3\tcc\t_\t_
3\tMary\tMary\tPROPN\t_\t_\t1\tconj\t_\t_
4\tbought\tbuy\tVERB\t_\t_\t0\troot\t_\t_
5\tapples\tapple\tNOUN\t_\t_\t4\tobj\t_\t_
6\tand\tand\tCCONJ\t_\t_\t7\tcc\t_\t_
7\toranges\torange\tNOUN\t_\t_\t5\tconj\t_\t_
8\t.\t.\tPUNCT\t_\t_\t4\tpunct\t_\t_
"""


def test_ud_coordination_returns_branches_and_markers():
    sentence = ag.parse(COORDINATION_SAMPLE)[0]
    coordination = ag.extract_coordination(sentence, 5)

    assert coordination.member_ids == (5, 7)
    assert coordination.marker_ids == (6,)
    assert [branch.text for branch in coordination.conjuncts] == ["apples", "oranges"]
    assert [token["form"] for token in coordination.markers] == ["and"]
