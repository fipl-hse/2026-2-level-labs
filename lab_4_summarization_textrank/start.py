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

    n_sentences = min(5, len(graph))

    text_rank = TextRankSummarizer(graph)
    text_rank.train()

    summarizers = (NaiveSummarizer(graph), text_rank)
    result = ""
    for summarizer in summarizers:
        print(summarizer)
        result = summarizer.summarize(n_sentences)
        print(result)
        print()


    assert result


if __name__ == "__main__":
    main()
