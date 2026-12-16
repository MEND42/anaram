from anaram.stats_lexicon import classify, MIN_ARTICLES


def test_classify_thresholds():
    assert classify(0.9, 500) == "afghan_dominant"
    assert classify(0.5, 500) == "mixed"
    assert classify(0.04, 7000) == "iranian_dominant"
    assert classify(0.9, MIN_ARTICLES - 1) == "insufficient_evidence"


def test_critic_uses_evidence_markers_not_common_outlet_words():
    from anaram.graph import check_afghan_dari_dialect

    assert check_afghan_dari_dialect("رئیس دانشگاه و دادگاه") == []        # words Afghan outlets use constantly
    assert check_afghan_dari_dialect("استان کابل") != []                    # corpus-confirmed Iranian marker (ولایت)
