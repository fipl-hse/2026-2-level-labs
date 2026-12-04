"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code

import string

from lab_4_summarization_textrank.main import (
    SentencePreprocessor,
    SentenceEncoder,
    TextGraph,
    NaiveSummarizer,
)


def main() -> None:
    """
    Launches an implementation.

    In any case returns, None is returned
    """
    with open(
        "lab_4_summarization_textrank/assets/article_701.txt", "r", encoding="utf-8"
    ) as text_file:
        text = text_file.read()
    with open(
        "lab_4_summarization_textrank/assets/stop_words.txt", "r", encoding="utf-8"
    ) as text_file:
        stop_words = tuple(text_file.read().split("\n"))
    # result = None
    # assert result

    preprocessor = SentencePreprocessor(
        stop_words, tuple(string.punctuation)
    )
    sentences = preprocessor.get_sentences(text)
    for sentence in sentences:
        print(f"Предобработанное предложение: {sentence.get_preprocessed()}")

    encoder = SentenceEncoder()
    encoder.encode_sentences(sentences)
    for sentence in sentences:
        print(f"Закодированное предложение: {sentence.get_encoded()}")

    graph = TextGraph()
    graph.build(sentences)

    summarizer = NaiveSummarizer(graph)
    n_sentences = min(5, len(graph))
    summary = summarizer.summarize(n_sentences)
    print(f"Краткое содержание: {summary}")

    result = sentences
    assert result


if __name__ == "__main__":
    main()
