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
    preprocessor = SentencePreprocessor(stop_words, tuple(string.punctuation))
    sentences = preprocessor.get_sentences(text)
    encoder = SentenceEncoder()
    encoder.encode_sentences(sentences)

    if sentences:
            print(f"Первое предложение: {sentences[0]}")
            print(f"Его коды: {sentences[0].get_encoded()}")
            print(f"Его токены: {sentences[0].get_preprocessed()}")
    graph = TextGraph()
    graph.build(sentences)

    n_sentences = min(5, len(graph))
    summarizer = NaiveSummarizer(graph)
    summary = summarizer.summarize(n_sentences)

    print(graph)
    print(summarizer)
    print(summary)

    result = sentences
    assert result


    result = sentences
    assert result


if __name__ == "__main__":
    main()
