"""
TextRank summarizer starter
"""

# pylint:disable=unused-variable, unused-import, duplicate-code


def main() -> None:
    """
    Launches an implementation.

    In any case returns, None is returned
    """
    from lab_4_summarization_textrank.main import (
        SentencePreprocessor,
        SentenceEncoder,
    )


    with open(
        "lab_4_summarization_textrank/assets/article_701.txt", "r", encoding="utf-8"
    ) as text_file:
        text = text_file.read()
    with open(
        "lab_4_summarization_textrank/assets/stop_words.txt", "r", encoding="utf-8"
    ) as text_file:
        stop_words = tuple(text_file.read().split("\n"))

    punctuation = (".", ",", "!", "?", ":", ";", "(", ")", '"', "«", "»", "—", "-")

    preprocessor = SentencePreprocessor(stop_words, punctuation)
    sentences = preprocessor.get_sentences(text)

    print("РЕЗУЛЬТАТЫ ОБРАБОТКИ ТЕКСТА")
    print()

    for sentence in sentences:
        print("Исходное предложение:")
        print(sentence.get_text())

        print("После обработки:")
        print(sentence.get_preprocessed())
        print("-" * 50)

    encoder = SentenceEncoder()
    encoder.encode_sentences(sentences)

    print("РЕЗУЛЬТАТЫ КОДИРОВАНИЯ")
    for sentence in sentences:
        print("Обработанное предложение:")
        print(sentence.get_preprocessed())

        print("Закодированное предложение:")
        print(sentence.get_encoded())
        print("-" * 50)

    print()
    print("Размер словаря:", len(encoder._word2id))

    result = sentences
    assert result


if __name__ == "__main__":
    main()
