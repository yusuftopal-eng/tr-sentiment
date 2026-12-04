from trsent.text import analyze, normalize, token_features, tokenize


def test_turkish_lowercase_and_folding():
    assert normalize("İSTANBUL ILIK Çiçek Ağaç Öğün Şişe Üzüm") == "istanbul ilik cicek agac ogun sise uzum"


def test_typed_without_turkish_letters_is_the_same_text():
    assert tokenize("Çok güzel, teşekkürler") == tokenize("cok guzel, tesekkurler")


def test_elongations_urls_and_digits():
    assert tokenize("ÇOOOOK iyiiii!!!! https://ornek.com/x 250 ml") == ["cok", "iyi", "!", "0", "ml"]
    assert normalize("saat dikkat") == "saat dikkat"  # real double letters survive


def test_emoji_and_punctuation_tokens():
    assert tokenize("harika👍👍 ama?") == ["harika", "👍", "👍", "ama", "?"]


def test_features_keep_word_positions():
    feats = token_features(["iyi", "degil"])
    assert ("w:iyi", 0, 0) in feats
    assert ("b:iyi degil", 0, 1) in feats
    assert ("c: iyi ", 0, 0) in feats
    assert not any(name.startswith("c:") for name, _, _ in token_features(["👍"]))


def test_analyze_is_names_only():
    assert analyze("iyi değil")[:2] == ["w:iyi", "b:iyi degil"]
