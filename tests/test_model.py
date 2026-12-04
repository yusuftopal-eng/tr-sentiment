import math

import pytest

from trsent.model import Model


@pytest.fixture(scope="module")
def model() -> Model:
    return Model.load()


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Hiç beğenmedim, param çöpe gitti", "negative"),
        ("berbat bir ürün asla almayın", "negative"),
        ("Tadı iyi değil, bir daha almam", "negative"),
        ("cok iyi tavsiye ederim 👍", "positive"),
        ("Orijinal ürün, hızlı teslimat, teşekkürler!", "positive"),
    ],
)
def test_clear_cases(model, text, label):
    assert model.predict(text).label == label


def test_negation_flips_the_decision(model):
    assert model.predict("iyi").label == "positive"
    assert model.predict("iyi değil").label == "negative"


def test_token_scores_add_up_to_the_logit(model):
    z, tokens, scores = model.logit("Ürün güzel ama kargo çok geç geldi, kargo berbat")
    assert len(tokens) == len(scores)
    assert math.isclose(model.intercept + sum(scores), z, abs_tol=1e-9)


def test_unknown_or_empty_text_falls_back_to_the_prior(model):
    for text in ("", "xqzvw", "!!!"[:0]):
        p = model.predict(text)
        assert math.isclose(p.positive_probability, 1 / (1 + math.exp(-model.intercept)))


def test_top_tokens_explain_the_decision(model):
    top = dict(model.predict("Hiç beğenmedim, param çöpe gitti").top_tokens(2))
    assert "begenmedim" in top
    assert all(score < 0 for score in top.values())


def test_rejects_unknown_format():
    with pytest.raises(ValueError):
        Model({"format": "other"})
