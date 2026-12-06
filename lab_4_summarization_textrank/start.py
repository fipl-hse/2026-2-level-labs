"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code

import string

from lab_4_summarization_textrank.main import (
    NaiveSummarizer,
    SentenceEncoder,
    SentencePreprocessor,
    TextGraph,
    TextRankSummarizer,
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

    naive_summarizer = NaiveSummarizer(graph)

    text_rank_summarizer = TextRankSummarizer(graph)
    text_rank_summarizer.train()

    summarizers = (naive_summarizer, text_rank_summarizer)

    n_sentences = min(5, len(graph))

    for summarizer in summarizers:
        summary = summarizer.summarize(n_sentences)
        print(f"Краткое содержание для {summarizer.__class__.__name__}: {summary}")
        print()

    result = sentences
    assert result


if __name__ == "__main__":
    main()
