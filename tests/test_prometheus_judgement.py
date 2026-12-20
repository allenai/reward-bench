import pytest

from tests.test_rating_parser import _load, _v1_import_stubs


@pytest.fixture(scope="module")
def generative():
    return _load("generative", _v1_import_stubs())


@pytest.mark.parametrize(
    "judgment,expected",
    [
        ("Feedback: Response A is accurate, response B is not. [RESULT] A", "A"),
        ("Feedback: Response B follows the instruction. [RESULT] B", "B"),
        ("Feedback: Response A is accurate, response B is not. [RESULT] A\n", "A"),
        ("Feedback: Response B follows the instruction. [RESULT] B.", "B"),
        ("Feedback: Response A is accurate, response B is not. [RESULT] (A)", "A"),
        ("Feedback: Response B follows the instruction. [RESULT]: B", "B"),
        ("Feedback: Response A is accurate, response B is not. [RESULT] Response A", "A"),
        # the verdict is the letter after [RESULT], not the last character of the reply
        ("Feedback: Response B follows the instruction. [RESULT] B\nResponse A misses the point, see A", "B"),
        ("Feedback: both are fine. [RESULT] Neither is better, A", "error"),
        # with more than one tag, the last one is the verdict, as on main for replies ending in the letter
        ("Format: [RESULT] (A or B)\nFeedback: Response B is correct. [RESULT] B", "B"),
        ("Feedback: Response A is accurate. A", "error"),
        ("", "error"),
    ],
)
def test_prometheus_result_is_read_after_the_tag(generative, judgment, expected):
    assert generative.process_judgement(judgment, "prometheus") == expected
