import pytest

from rewardbench.generative_v2 import process_judgement


@pytest.mark.parametrize(
    ("judgment", "winner"),
    [
        ("Assistant A is best.\n\n[[A]]", "A"),
        ("Assistant D is best.\n\n[[D]]", "D"),
        ("[[C]] is the best answer.", "C"),
        ("At first [[A]] looks right, but it skips the second question.\n\nFinal verdict: [[C]]", "C"),
        ("[[B]] and [[C]] are close. [[C]] has a wrong date.\n\n[[B]]", "B"),
        ("Assistant A is best.", "error"),
        ("[[E]]", "error"),
        ("", "error"),
    ],
)
def test_the_last_marker_is_the_verdict(judgment, winner):
    assert process_judgement(judgment, None) == winner
