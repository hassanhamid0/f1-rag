"""The eval grader and the answer-cache key normalisation."""

from evals.run_evals import check_answer
from f1rag import service


def test_grader_handles_unicode_hyphens():
    # The model wrote "safety‑car" with U+2011 (non-breaking hyphen): a real bug we hit.
    assert check_answer("finished second after a late safety‑car restart",
                        [["second"], ["safety car"]])


def test_grader_needs_every_group():
    assert not check_answer("Verstappen won", [["Verstappen"], ["19"]])


def test_grader_any_keyword_in_a_group_is_enough():
    assert check_answer("It was a wet race", [["rain", "wet"]])


def test_question_normalisation():
    normalised = service.normalise_question("  How many WINS did Max get?? ")
    assert normalised == "how many wins did max get"


def test_equivalent_questions_share_a_cache_key():
    assert service.cache_key("Who won Monza 2024?") == service.cache_key("who won monza 2024")


def test_cache_key_depends_on_model(monkeypatch):
    before = service.cache_key("Who won Monza 2024?")
    monkeypatch.setattr(service, "model_name", lambda: "another-model")
    assert service.cache_key("Who won Monza 2024?") != before


def test_different_seasons_never_share_a_cache_key():
    # The reason we use exact-match, not semantic, caching.
    key_2023 = service.cache_key("Verstappen wins in 2023?")
    assert key_2023 != service.cache_key("Verstappen wins in 2024?")


def test_judge_quote_verification():
    from evals.judge import quote_found
    evidence = ("Lewis Hamilton, who led the race until this point, was given a penalty for "
                "entering the pit lane when it was closed, passing the lead to Gasly.\n"
                "position=9, points=3.00, status=Finished")
    assert quote_found("Lewis Hamilton... was given a penalty for entering the pit lane", evidence)
    assert quote_found("points=3.00", evidence)
    assert not quote_found("Hamilton was disqualified", evidence)        # invented support
    assert not quote_found("Lewis Hamilton... was disqualified", evidence)  # one fragment invented
    assert not quote_found("", evidence)
