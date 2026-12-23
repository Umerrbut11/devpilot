from cart import most_expensive, total


def test_total_counts_quantities():
    assert total([(10.0, 2), (5.0, 1)]) == 25.0


def test_total_with_discount():
    assert total([(100.0, 1)], discount_percent=10) == 90.0


def test_most_expensive_empty_cart():
    assert most_expensive([]) is None
