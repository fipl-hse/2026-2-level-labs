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
    punctuation = (".", ",", "!", "?")
    sentence_preprocessor = SentencePreprocessor(stop_words, punctuation)
    sentences = sentence_preprocessor.get_sentences(text)
    sentence_encoder = SentenceEncoder()
    sentence_encoder.encode_sentences(sentences)

    graph = TextGraph()
    graph.build(sentences)

    naive_summarizer = NaiveSummarizer(graph)
    text_rank_summarizer = TextRankSummarizer(graph)
    text_rank_summarizer.train()
    summarizers = (naive_summarizer, text_rank_summarizer)

    result = []
    for summarizer in summarizers:
        summary = summarizer.summarize(5)
        result.append(summary)
        print(f"\nThe result of {summarizer.__class__.__name__}:")
        print(summary)
        print(" " * 50)

    assert result

if __name__ == "__main__":
    main()
