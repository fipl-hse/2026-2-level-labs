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

PUNCTUATION = (
    '.', ',', '!', '?', ';', ':', '-', '—', '–', '(', ')',
    '"', "'", '«', '»', '*', '/'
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

    # Шаг 5. Выделение и кодирование предложений
    sentence_preprocessor = SentencePreprocessor(stop_words, PUNCTUATION)
    sentences = sentence_preprocessor.get_sentences(text)

    sentence_encoder = SentenceEncoder()
    sentence_encoder.encode_sentences(sentences)

    print(f"Preprocessor: {sentence_preprocessor}")
    print(f"Encoder: {sentence_encoder}")
    print(f"Sentences extracted: {len(sentences)}")
    for sentence in sentences[:3]:
        print(sentence)
        print(f"  preprocessed: {sentence.get_preprocessed()}")
        print(f"  encoded: {sentence.get_encoded()}")

    # Шаги 7-8. Построение графа смежности
    text_graph = TextGraph()
    text_graph.build(sentences)
    print(f"\nGraph: {text_graph}, len={len(text_graph)}")

    # Шаг 9. Наивная суммаризация
    # Шаг 10-11. TextRank
    naive_summarizer = NaiveSummarizer(text_graph)
    text_rank_summarizer = TextRankSummarizer(text_graph)
    text_rank_summarizer.train()

    print(f"\nNaive summarizer: {naive_summarizer}")
    print(f"TextRank summarizer:\n{text_rank_summarizer}")

    summaries = []
    for summarizer in (naive_summarizer, text_rank_summarizer):
        n_sentences = min(5, len(text_graph))
        summary = summarizer.summarize(n_sentences)
        summaries.append(summary)
        print(f"\n=== Summary ({type(summarizer).__name__}) ===")
        print(summary)


    result = tuple(summaries)
    assert result


if __name__ == "__main__":
    main()
