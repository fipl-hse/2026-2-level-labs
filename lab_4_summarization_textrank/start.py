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

    punctuation = ("!", "?", ".", ",")
    sentence_preprocessor = SentencePreprocessor(stop_words, punctuation)
    preprocessed_sentences = sentence_preprocessor.get_sentences(text)
    print(f"Preprocessed sentences: {preprocessed_sentences}")
    sentence_encoder = SentenceEncoder()
    sentence_encoder.encode_sentences(preprocessed_sentences)
    graph = TextGraph()
    graph.build(preprocessed_sentences)
    naive_summarizer = NaiveSummarizer(graph)
    text_rank_summarizer = TextRankSummarizer(graph)
    text_rank_summarizer.train()
    summarizers = (naive_summarizer, text_rank_summarizer)
    n_sentences = min(5, len(graph))
    for summarizer in summarizers:
        summary = summarizer.summarize(n_sentences)
        print(f"Text summary: {summary}")
        print()
    result = preprocessed_sentences
    assert result

if __name__ == "__main__":
    main()
