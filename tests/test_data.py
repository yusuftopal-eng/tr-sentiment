from trsent.data import examples, split_of, star_to_label


def product(pid, *reviews):
    return {"id": pid, "reviews": [{"review_id": i, "star": s, "review": t} for i, (s, t) in enumerate(reviews)]}


def test_star_mapping_drops_three_stars():
    assert [star_to_label(s) for s in range(1, 6)] == [0, 0, None, 1, 1]


def test_duplicates_after_normalisation_are_kept_once():
    rows = examples([product(1, (5, "Harika!"), (5, "HARİKA!!!"), (4, "harika!")), product(2, (5, "harika!"))])
    assert [(r.text, r.label) for r in rows] == [("Harika!", 1)]


def test_conflicting_labels_are_dropped_and_empty_texts_skipped():
    rows = examples([product(1, (5, "idare eder"), (1, "İdare eder"), (2, "   "), (3, "fena değil"), (1, "kötü"))])
    assert [(r.text, r.label) for r in rows] == [("kötü", 0)]


def test_split_is_by_product_and_deterministic():
    assert {split_of(7) for _ in range(3)} == {split_of(7)}
    splits = [split_of(i) for i in range(5000)]
    share = {s: splits.count(s) / len(splits) for s in ("train", "val", "test")}
    assert abs(share["train"] - 0.7) < 0.03 and abs(share["val"] - 0.1) < 0.03 and abs(share["test"] - 0.2) < 0.03
    rows = examples([product(42, (5, "güzel"), (1, "kötü"))])
    assert {r.split for r in rows} == {split_of(42)}
