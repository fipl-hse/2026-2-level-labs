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

    preprocessor = SentencePreprocessor(
        stop_words,
        (".", ",", "!", "?", ":", ";"),
    )
    result = preprocessor.get_sentences(text)

    encoder = SentenceEncoder()
    encoder.encode_sentences(result)

    for index, sentence in enumerate(result, 1):
        print(f"{index}. Sentence: {sentence.get_text()}")
        print(f"Encoded sentence: {sentence.get_encoded()}")
        print()

    graph = TextGraph()
    graph.build(result)

    summariser_naive = NaiveSummarizer(graph)
    summariser_text_rank = TextRankSummarizer(graph)

    summariser_text_rank.train()

    for index, algorithm in enumerate(
        (summariser_naive, summariser_text_rank),
        1,
    ):
        result = algorithm.summarize(5)
        print(f"{index}. Summary:")
        print(result)
        assert result


if __name__ == "__main__":
    main()
