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
    Launches the summarization implementation.
    """
    with open(
        "lab_4_summarization_textrank/assets/article_701.txt",
        "r",
        encoding="utf-8",
    ) as text_file:
        text = text_file.read()

    print("Original text:")
    print(text)
    print("\n" + "=" * 60)

    with open(
        "lab_4_summarization_textrank/assets/stop_words.txt",
        "r",
        encoding="utf-8",
    ) as text_file:
        stop_words = tuple(text_file.read().split("\n"))

    punctuation = (".", ",", "!", "?", ":", ";")

    sentence_preprocessor = SentencePreprocessor(
        stop_words,
        punctuation,
    )
    sentences = sentence_preprocessor.get_sentences(text)

    sentence_encoder = SentenceEncoder()
    sentence_encoder.encode_sentences(sentences)

    graph = TextGraph()
    graph.build(sentences)

    naive_summarizer = NaiveSummarizer(graph)

    text_rank_summarizer = TextRankSummarizer(graph)
    text_rank_summarizer.train()

    summarizers = (
        ("NaiveSummarizer", naive_summarizer),
        ("TextRankSummarizer", text_rank_summarizer),
    )

    for name, summarizer in summarizers:
        print(f"\n{name}:")
        summary = summarizer.summarize(min(5, len(graph)))
        print(summary)
        assert summary


if __name__ == "__main__":
    main()
