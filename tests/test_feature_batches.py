import pytest

from compute_features import batch_ranges


@pytest.mark.parametrize("last_id,max_id,bs", [
    (0, 100, 10), (0, 95, 10), (0, 5, 10), (40, 100, 7), (99, 100, 10), (0, 1, 1), (0, 10, 10),
])
def test_ranges_cover_each_id_exactly_once(last_id, max_id, bs):
    ranges = batch_ranges(last_id, max_id, bs)
    ids = [i for _, lo, hi in ranges for i in range(lo, hi + 1)]
    assert ids == list(range(last_id + 1, max_id + 1))


@pytest.mark.parametrize("last_id,max_id,bs", [(0, 100, 10), (0, 95, 10), (40, 100, 7)])
def test_ranges_contiguous_and_window_is_previous_row(last_id, max_id, bs):
    ranges = batch_ranges(last_id, max_id, bs)
    for window_from, insert_from, to_id in ranges:
        assert window_from == insert_from - 1
        assert insert_from <= to_id
        assert to_id - insert_from + 1 <= bs
    for (_, _, prev_to), (_, nxt_from, _) in zip(ranges, ranges[1:]):
        assert nxt_from == prev_to + 1
    assert ranges[0][1] == last_id + 1
    assert ranges[-1][2] == max_id


def test_every_later_batch_has_a_previous_row_in_its_window():
    for window_from, insert_from, _ in batch_ranges(0, 95, 10)[1:]:
        assert window_from >= 1


def test_fewer_ids_than_batch_size():
    assert batch_ranges(10, 14, 100) == [(10, 11, 14)]


def test_nothing_to_do():
    assert batch_ranges(50, 50, 10) == []
    assert batch_ranges(60, 50, 10) == []
