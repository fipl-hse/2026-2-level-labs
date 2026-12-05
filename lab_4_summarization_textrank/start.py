"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code
from lab_4_summarization_textrank.main import (
    NaiveSummarizer,
    SentenceEncoder,
    SentencePreprocessor,
    TextGraph,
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

    punctuation = tuple(".,!?;:—-()«»\"")

    preprocessor = SentencePreprocessor(stop_words, punctuation)
    sentences = preprocessor.get_sentences(text)

    encoder = SentenceEncoder()
    encoder.encode_sentences(sentences)

    graph = TextGraph()
    graph.build(sentences)

    summarizer = NaiveSummarizer(graph)
    result = summarizer.summarize(min(5, len(graph)))

    print(result)
    assert result


if __name__ == "__main__":
    main()
