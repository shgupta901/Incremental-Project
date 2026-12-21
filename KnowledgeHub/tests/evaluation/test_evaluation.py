from knowledgehub.services.evaluation import evaluate, retrieval_scores


def test_retrieval_scores_metrics():
    scores = retrieval_scores(["POL-001", "SOP-001", "POL-002"], {"POL-001", "POL-003"}, k=2)
    assert scores["precision@2"] == 0.5
    assert scores["recall@2"] == 0.5
    assert scores["MRR"] == 1.0


def test_bm25_golden_retrieval_evaluation():
    report = evaluate("bm25", k=5, answers=False)
    assert report["mode"] == "bm25"
    assert report["answers_evaluated"] is False
    assert report["scores"]["recall@5"] > 0.5
    assert report["scores"]["MRR"] > 0.5
