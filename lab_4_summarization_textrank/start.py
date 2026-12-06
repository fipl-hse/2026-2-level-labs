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

    graph = TextGraph()
    graph.build(sentences)
    print(f"Граф построен: {graph}\n")

    naive_summarizer = NaiveSummarizer(graph)

    text_rank_summarizer = TextRankSummarizer(graph)
    text_rank_summarizer.train()  # Обязательно обучаем!

    summarizers = (naive_summarizer, text_rank_summarizer)

    result = ""

    for summarizer in summarizers:
        print(f"=== РАБОТАЕТ {summarizer.__class__.__name__} ===")

        summary = summarizer.summarize(5)
        print(summary)
        print("-" * 50 + "\n")

        result = summary
    assert result


if __name__ == "__main__":
    main()
