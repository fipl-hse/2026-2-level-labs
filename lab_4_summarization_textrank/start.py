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

    punctuation = tuple("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")
    preprocessor = SentencePreprocessor(stop_words=stop_words, punctuation=punctuation)
    sentences = preprocessor.get_sentences(text)

    encoder = SentenceEncoder()
    encoder.encode_sentences(sentences)

    graph = TextGraph()
    graph.build(sentences)

    naive_summarizer = NaiveSummarizer(graph)
    naive_n = min(5, len(graph)) if len(graph) > 0 else 0
    if naive_n > 0:
        print(naive_summarizer.summarize(naive_n))

    text_rank = TextRankSummarizer(graph)
    text_rank.train()
    rank_n = min(10, len(graph)) if len(graph) > 0 else 0
    result = text_rank.summarize(rank_n) if rank_n > 0 else None
    assert result


if __name__ == "__main__":
    main()
