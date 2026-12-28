from pathlib import Path

import pytest

from rag import NOT_FOUND, NotesIndex, answer, split_text

INDEX = NotesIndex.from_folder(Path(__file__).parent / "data")


@pytest.mark.parametrize(
    "question, expected",
    [
        ("What is overfitting?", "memorizes"),
        ("What is the difference between precision and recall?", "Recall"),
        ("How does supervised learning work?", "labeled examples"),
        ("What is unsupervised learning?", "unlabeled"),
        ("ما هو اختبار الوحدة؟", "اختبار الوحدة"),
        ("ما هي مراحل نموذج الشلال؟", "الشلال"),
        ("ما هي المنهجية الرشيقة؟", "Agile"),
    ],
)
def test_retrieves_right_passage(question, expected):
    assert expected in INDEX.search(question)[0][0].text


@pytest.mark.parametrize("question", ["Who won the football match?", "ما هي عاصمة اليابان؟"])
def test_unrelated_question(question):
    assert answer(INDEX, question)[0] == NOT_FOUND


def test_long_text_is_split_with_overlap():
    chunks = split_text(" ".join(map(str, range(200))))
    assert len(chunks) == 3
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
