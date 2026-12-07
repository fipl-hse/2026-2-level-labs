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

    sentence_processor = SentencePreprocessor(stop_words, (".", "!", "?"))
    extracted_sentences = sentence_processor.get_sentences(text)

    sentence_encoder = SentenceEncoder()
    sentence_encoder.encode_sentences(extracted_sentences)

    num_of_senteces = 0

    for sentence in extracted_sentences:
        num_of_senteces += 1

    print(
        f"Number of sentences in text = {num_of_senteces}\n"
        f"Number of deifferent words in text: {str(sentence_encoder)}"
        )

    text_graph = TextGraph()
    text_graph.build(extracted_sentences)

    naive_summarizer = NaiveSummarizer(text_graph)

    text_rank_summaraizer = TextRankSummarizer(text_graph)
    text_rank_summaraizer.train()

    methods = (naive_summarizer, text_rank_summaraizer)

    for i, method in enumerate(methods):
        if len(text_graph) < 5:
            print(method.summarize(len(text_graph)))

        else:
            print(f"Method {method}: {method.summarize(5)}")
            print(" ")

    result = True
    assert result

if __name__ == "__main__":
    main()
