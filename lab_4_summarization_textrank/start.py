"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code

from lab_4_summarization_textrank.main import NaiveSummarizer, SentencePreprocessor, TextGraph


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

    preproc = SentencePreprocessor(stop_words, (".", "!", "?"))
    sentences = preproc.get_sentences(text)

    graph = TextGraph()
    graph.build(sentences)

    naive_summarizer = NaiveSummarizer(graph)
    result = naive_summarizer.summarize(min(5, len(graph)))

    print(result)
    assert result


if __name__ == "__main__":
    main()
