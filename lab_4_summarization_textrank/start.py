"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code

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

    punctuation = (
        ".", ",", "!", "?", ";", ":", "-", "—", "–", '"', "'",
        "«", "»", "(", ")", "[", "]", "…",
    )

    preprocessor = SentencePreprocessor(stop_words, punctuation)
    sentences = preprocessor.get_sentences(text)

    encoder = SentenceEncoder()
    encoder.encode_sentences(sentences)

    for sentence in sentences[:3]:
        print(sentence)
        print(f"  Предобработанные токены: {sentence.get_preprocessed()}")
        print(f"  Закодированные ID:       {sentence.get_encoded()}")
        print()

    graph = TextGraph()
    graph.build(sentences)

    print(f"Граф построен: {graph}")

    naive_summarizer = NaiveSummarizer(graph)

    summary = naive_summarizer.summarize(5)

    print("\nКРАТКОЕ СОДЕРЖАНИЕ (NaiveSummarizer)")
    print(summary)

    result = summary
    assert result


if __name__ == "__main__":
    main()
