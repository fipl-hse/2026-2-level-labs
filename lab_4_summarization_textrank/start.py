"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code
from lab_4_summarization_textrank.main import (
    SentencePreprocessor,
    SentenceEncoder,
    TextGraph,
    NaiveSummarizer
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

    punctuation = ('.', ',', '!', '?', ';', ':', '-', '—', '"', "'", '(', ')', '«', '»')
    preprocessor = SentencePreprocessor(stop_words, punctuation)
    sentences = preprocessor.get_sentences(text)
    encoder = SentenceEncoder()
    encoder.encode_sentences(sentences)

    print('демонстрация id первых предложений:')
    for i in range(min(5, len(sentences))):
        print(f"предложение {i+1}: {sentences[i].get_encoded()}")

    graph = TextGraph()
    graph.build(sentences)

    print(f"\nграф: {graph}")

    summarizer = NaiveSummarizer(graph)

    n = min(5, len(graph))
    summary = summarizer.summarize(n)

    print("\nкраткое содержание текста:")
    print(summary)


    result = summary
    assert result


if __name__ == "__main__":
    main()
