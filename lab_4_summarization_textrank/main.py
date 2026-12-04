"""
Lab 4
Summarize text using TextRank algorithm

.. py:class:: EncodedSentence

   Type alias representing an encoded sentence as a tuple of integers.

.. py:class:: PreprocessedSentence

   Type alias representing a preprocessed sentence as a tuple of strings.
"""

# pylint:disable=too-few-public-methods, unused-argument, super-init-not-called
import re
from itertools import product
from typing import Sequence

PreprocessedSentence = tuple[str, ...]
EncodedSentence = tuple[int, ...]


class IncorrectArgumentError(ValueError):
    """Raised when a provided input has an invalid type or value."""


class TextGraphError(IncorrectArgumentError):
    """Raised when an invalid graph operation or vertex lookup occurs."""

class Sentence:
    """
    An abstraction over a real-world sentence.

    Attributes:
        _text (str): The text of the sentence.
        _position (int): The position of the sentence in the text.
        _preprocessed (PreprocessedSentence): Preprocessed representation of the sentence.
        _encoded (EncodedSentence): Encoded representation of the sentence.
    """

    def __init__(self, text: str, position: int) -> None:
        """
        Initializes a sentence with its text and position.

        Args:
            text (str): Text of the sentence.
            position (int): Position of the sentence in the text.
        """
        if (not isinstance(text, str) or
            not isinstance(position, int) or
            isinstance(position, bool)):
            raise IncorrectArgumentError('Incorrect input value')

        self._text = text
        self._position = position
        self._preprocessed = tuple()
        self._encoded = tuple()

    def __eq__(self, other: object) -> bool:
        """
        Checks equality between two Sentence instances.

        Args:
            other (object): Another object to compare.

        Returns:
            bool: True if both are Sentence instances with the same text and position,
              otherwise False.
        """
        if not isinstance(other, Sentence):
            raise IncorrectArgumentError('Incorrect input value')

        return (self._text, self._position) == (other._text, other._position)

    def __hash__(self) -> int:
        """
        Returns a hash value for the Sentence instance.

        Returns:
            int: Hash value based on the text and position.
        """
        return hash((self._text, self._position))

    def __str__(self) -> str:
        """
        Returns a string representation of the sentence.

        Returns:
            str: String representation of the sentence.
        """
        return f"Sentence(text='{self._text}', position={self._position})"

    def get_encoded(self) -> EncodedSentence:
        """
        Returns the encoded representation of the sentence.

        Returns:
            EncodedSentence: Encoded sequence of integers.
        """
        return self._encoded

    def get_position(self) -> int:
        """
        Returns the position of the sentence in the text.

        Returns:
            int: Position of the sentence.
        """
        return self._position

    def get_preprocessed(self) -> PreprocessedSentence:
        """
        Returns the preprocessed representation of the sentence.

        Returns:
            PreprocessedSentence: Preprocessed sequence of tokens.
        """
        return self._preprocessed

    def get_text(self) -> str:
        """
        Returns the text of the sentence.

        Returns:
            str: Text of the sentence.
        """
        return self._text

    def set_encoded(self, encoded_sentence: EncodedSentence) -> None:
        """
        Sets the encoded representation of the sentence.

        Args:
            encoded_sentence (EncodedSentence): Encoded sequence of integers.
        """
        if not isinstance(encoded_sentence, tuple):
            raise IncorrectArgumentError('Incorrect input value')
        if any(not isinstance(i, int) for i in encoded_sentence):
            raise IncorrectArgumentError('Incorrect input value')

        self._encoded = tuple(encoded_sentence)

    def set_preprocessed(self, preprocessed_sentence: PreprocessedSentence) -> None:
        """
        Sets the preprocessed representation of the sentence.

        Args:
            preprocessed_sentence (PreprocessedSentence): Preprocessed sequence of tokens.
        """
        if not isinstance(preprocessed_sentence, tuple):
            raise IncorrectArgumentError('Incorrect input value')
        if any(not isinstance(s, str) for s in preprocessed_sentence):
            raise IncorrectArgumentError('Incorrect input value')

        self._preprocessed = tuple(preprocessed_sentence)

def check_sequence_with_sentence(value: Sequence[Sentence]) -> None:
    """
    Checks whether the value is a sequence and all elements are Sentence.

    Args:
        value (Sequence[Sentence]): Sequence of Sentence.
    """
    if (not isinstance(value, (list, tuple)) or
        not all(isinstance(s, Sentence) for s in value)):
        raise IncorrectArgumentError('Incorrect input value')

def check_sequence_with_str(value: Sequence[str]) -> None:
    """
    Checks whether the value is a sequence and all elements are str.

    Args:
        value (Sequence[str]): Sequence of str.
    """
    if (not isinstance(value, (list, tuple)) or
        not all(isinstance(s, str) for s in value)):
        raise IncorrectArgumentError('Incorrect input value')

class SentencePreprocessor:
    """
    Class for sentence preprocessing.

    Attributes:
        _stop_words (Sequence[str]): Insignificant words to remove from tokens.
        _punctuation (Sequence[str]): Punctuation symbols to remove during text cleaning.
    """

    def __init__(self, stop_words: Sequence[str], punctuation: Sequence[str]) -> None:
        """
        Initializes the text preprocessor.

        Args:
            stop_words (Sequence[str]): Insignificant words to remove from tokens.
            punctuation (Sequence[str]): Punctuation symbols to remove during text cleaning.
        """
        check_sequence_with_str(stop_words)
        check_sequence_with_str(punctuation)

        self._stop_words = stop_words
        self._punctuation = punctuation

    def __str__(self) -> str:
        """
        Returns a string representation of the preprocessor.

        Returns:
            str: String representation of the preprocessor.
        """
        return (
            f'SentencePreprocessor(stop_words={len(self._stop_words)}, '
            f'punctuation={len(self._punctuation)})'
        )

    def _clean_and_tokenize(self, text: str) -> tuple[str, ...]:
        """
        Removes punctuation, converts text to lowercase, and splits it into tokens.

        Args:
            text (str): Raw text.

        Returns:
            tuple[str, ...]: Clean lowercase tokens.
        """
        if not isinstance(text, str):
            raise IncorrectArgumentError('Incorrect input value')

        cleaned = []
        for word in text.split():
            current_word = []
            for symbol in word.lower():
                if symbol not in self._punctuation:
                    current_word.append(symbol)
            cleaned.append(''.join(current_word))

        return tuple(cleaned)

    def _preprocess_sentences(self, sentences: Sequence[Sentence]) -> None:
        """
        Preprocesses a sequence of sentences and stores their token representations.

        Args:
            sentences (Sequence[Sentence]): Sequence of sentences to preprocess.
        """
        check_sequence_with_sentence(sentences)

        for sentence in sentences:
            text = sentence.get_text()
            preprocessed = self.preprocess_text(text)
            sentence.set_preprocessed(preprocessed)

    def _remove_stop_words(self, tokens: Sequence[str]) -> tuple[str, ...]:
        """
        Removes stop words from a sequence of tokens.

        Args:
            tokens (Sequence[str]): Sequence of tokens containing stop words.

        Returns:
            tuple[str, ...]: Sequence of tokens without stop words.
        """
        check_sequence_with_str(tokens)

        without_stop_words = []
        for token in tokens:
            if token not in self._stop_words:
                without_stop_words.append(token)

        return tuple(without_stop_words)

    def _split_by_sentence(self, text: str) -> tuple[Sentence, ...]:
        """
        Splits the provided text into sentences.

        Args:
            text (str): Raw text to split.

        Returns:
            tuple[Sentence, ...]: Sequence of sentences extracted from the text.
        """
        if not isinstance(text, str):
            raise IncorrectArgumentError('Incorrect input value')

        prepared = text.replace('\n', ' ').replace('  ', ' ')
        sentences = re.split(r'(?<=[.?!])\s+(?=[A-ZА-ЯЁ])', prepared)

        return tuple(
            Sentence (sentence, position)
            for position, sentence in enumerate(sentences)
        )

    def get_sentences(self, text: str) -> tuple[Sentence, ...]:
        """
        Splits the provided text into sentences and preprocesses them.

        Args:
            text (str): Raw text to split and preprocess.

        Returns:
            tuple[Sentence, ...]: Sequence of preprocessed sentences extracted from the text.
        """
        if not isinstance(text, str):
            raise IncorrectArgumentError('Incorrect input value')

        split_text = self._split_by_sentence(text)
        self._preprocess_sentences(split_text)

        return split_text


    def preprocess_text(self, text: str) -> tuple[str, ...]:
        """
        Produces filtered, clean, lowercase tokens from raw text.

        Args:
            text (str): Raw text.

        Returns:
            tuple[str, ...]: Clean lowercase tokens without stop words.
        """
        if not isinstance(text, str):
            raise IncorrectArgumentError('Incorrect input value')

        tokenized = self._clean_and_tokenize(text)

        return self._remove_stop_words(tokenized)


class SentenceEncoder:
    """
    A class to encode string sequences into matching integer sequences.

    Attributes:
        _word2id (dict[str, int]): Maps words to integers.
        _id2word (dict[int, str]): Maps integers to words.
        last (int): Counter for the last assigned identifier.
    """

    def __init__(self) -> None:
        """
        Initializes the sentence encoder.
        """
        self._word2id = {}
        self._id2word = {}
        self.last = 999

    def __str__(self) -> str:
        """
        Returns a string representation of the encoder.

        Returns:
            str: String representation of the encoder.
        """
        return f'SentenceEncoder(vocabulary_size={len(self._word2id)})'

    def _learn_indices(self, tokens: Sequence[str]) -> None:
        """
        Creates mappings between words and their integer equivalents.

        Args:
            tokens (Sequence[str]): Sequence of string tokens.
        """
        check_sequence_with_str(tokens)

        for token in tokens:
            if token not in self._word2id:
                self.last += 1
                self._word2id[token] = self.last
                self._id2word[self.last] = token

    def encode_sentences(self, sentences: Sequence[Sentence]) -> None:
        """
        Encodes the preprocessed tokens of each sentence.

        Args:
            sentences (Sequence[Sentence]): Sequence of sentences to encode.
        """
        check_sequence_with_sentence(sentences)

        for sentence in sentences:
            actual = sentence.get_preprocessed()
            self._learn_indices(actual)
            sentence.set_encoded(tuple(self._word2id[token] for token in actual))


def calculate_similarity(sequence: Sequence, other_sequence: Sequence) -> float:
    """
    Calculates the similarity between two sequences using the Jaccard index.

    Args:
        sequence (Sequence): First sequence of items.
        other_sequence (Sequence): Second sequence of items.

    Returns:
        float: Jaccard similarity score between the two sequences.
    """
    if not all((
        isinstance(sequence, (list, tuple)),
        isinstance(other_sequence, (list, tuple)),
    )):
        raise IncorrectArgumentError('Incorrect input argument')
    if not sequence or not other_sequence:
        return 0.0

    set_sequence = set(sequence)
    set_other_sequence = set(other_sequence)

    return (len(set_sequence & set_other_sequence) /
            len(set_sequence | set_other_sequence))


class TextGraph:
    """
    A class to represent relations between sentences.

    Attributes:
        _vertices (list[Sentence]): List of sentence vertices in the graph.
        _matrix (list[list[float]]): Similarity matrix representing edges between vertices.
    """

    def __init__(self) -> None:
        """
        Initializes an empty similarity graph.
        """
        self._vertices = []
        self._matrix = []

    def __len__(self) -> int:
        """
        Returns the number of sentence vertices in the graph.

        Returns:
            int: Number of vertices.
        """
        return len(self._vertices)

    def __str__(self) -> str:
        """
        Returns a short description of the graph.

        Returns:
            str: Description of the graph.
        """
        return f'TextGraph(vertices={len(self._vertices)})'

    def _add_edge(self, vertex1: Sentence, vertex2: Sentence) -> None:
        """
        Adds an edge between two vertices in the graph.

        Args:
            vertex1 (Sentence): First vertex.
            vertex2 (Sentence): Second vertex.
        """
        if not all((
            isinstance(vertex1, Sentence),
            isinstance(vertex2, Sentence)
        )):
            raise IncorrectArgumentError('Incorrect input argument')
        if vertex1 == vertex2:
            raise TextGraphError

        for v in (vertex1, vertex2):
            if v not in self._vertices:
                self._add_vertex(v)

        sentence1 = vertex1.get_encoded()
        sentence2 = vertex2.get_encoded()
        value = calculate_similarity(sentence1, sentence2)

        index1 = self._vertices.index(vertex1)
        index2 = self._vertices.index(vertex2)
        self._matrix[index1][index2] = value
        self._matrix[index2][index1] = value

    def _add_vertex(self, vertex: Sentence) -> None:
        """
        Adds a vertex and extends the matrix without computing similarity scores.

        Args:
            vertex (Sentence): Vertex to add to the graph.
        """
        if not isinstance(vertex, Sentence):
            raise IncorrectArgumentError('Incorrect input argument')

        if vertex not in self._vertices:
            self._vertices.append(vertex)
            self._matrix.append([0.0] * len(self._vertices))
            for row in self._matrix[:-1]:
                row.append(0.0)

    def build(self, sentences: Sequence[Sentence]) -> None:
        """
        Builds the graph from preprocessed and encoded sentences.

        Args:
            sentences (Sequence[Sentence]): Sequence of sentences to add.
        """
        check_sequence_with_sentence(sentences)

        for sentence in sentences:
            self._add_vertex(sentence)

        for sentence1, sentence2 in product(sentences, repeat=2):
            if sentence1 != sentence2:
                self._add_edge(sentence1, sentence2)

    def calculate_inout_score(self, vertex: Sentence) -> int:
        """
        Calculates the number of vertices similar to the specified vertex.

        Args:
            vertex (Sentence): Vertex whose similar vertices should be counted.

        Returns:
            int: Number of similar vertices.
        """
        if not isinstance(vertex, Sentence):
            raise IncorrectArgumentError('Incorrect input argument')
        if vertex not in self._vertices:
            raise TextGraphError

        graph_index = self._vertices.index(vertex)
        count = 0
        for i, value in enumerate(self._matrix):
            if i != graph_index and value[graph_index] > 0:
                count += 1

        return count

    def get_vertices(self) -> tuple[Sentence, ...]:
        """
        Returns all vertices present in the graph.

        Returns:
            tuple[Sentence, ...]: Sequence of vertices in the graph.
        """
        return tuple(self._vertices)

    def get_similarity_score(self, vertex1: Sentence, vertex2: Sentence) -> float:
        """
        Returns the similarity score between two vertices.

        Args:
            vertex1 (Sentence): First vertex.
            vertex2 (Sentence): Second vertex.

        Returns:
            float: Similarity score between the two vertices.
        """
        if not all((
            isinstance(vertex1, Sentence),
            isinstance(vertex2, Sentence)
        )):
            raise IncorrectArgumentError('Incorrect input argument')
        if (vertex1 not in self._vertices or
            vertex2 not in self._vertices):
            raise TextGraphError

        index1 = self._vertices.index(vertex1)
        index2 = self._vertices.index(vertex2)

        return float(self._matrix[index1][index2])

    def get_top_n_sentences(self, n: int) -> tuple[Sentence, ...]:
        """
        Returns the top n sentences with the highest sum of similarity scores.

        Args:
            n (int): Number of top sentences to return.

        Returns:
            tuple[Sentence, ...]: Top n sentences with the highest similarity score sum.
        """
        if (not isinstance(n, int) or
            isinstance(n, bool) or
            n <= 0):
            raise IncorrectArgumentError('Incorrect input argument')
        if not self._vertices:
            raise TextGraphError

        summarized_values = {
            sentence: sum(self._matrix[i])
            for i, sentence in enumerate(self._vertices)
        }

        top_sentences = sorted(
            summarized_values.items(),
            key=lambda x: x[1],
            reverse=True
        )[:n]

        return tuple(sentence for sentence, _ in top_sentences)


class NaiveSummarizer:
    """
    Naive graph summarizer and shared interface for graph-based algorithms.

    Attributes:
        _graph (TextGraph): Graph of sentence vertices and their relations.
    """

    def __init__(self, graph: TextGraph) -> None:
        """
        Initializes a graph summarizer with a similarity graph.

        Args:
            graph (TextGraph): Built graph of encoded sentences.
        """
        if not isinstance(graph, TextGraph):
            raise IncorrectArgumentError('Incorrect input argument')
        self._graph = graph

    def __str__(self) -> str:
        """
        Returns a string representation of the summarizer.

        Returns:
            str: String representation of the summarizer.
        """
        return f'NaiveSummarizer(graph={str(self._graph)})'

    def _get_top_n_sentences(self, n: int) -> tuple[Sentence, ...]:
        """
        Returns the top n sentences with the highest significance scores.

        Args:
            n (int): Number of top sentences to return.

        Returns:
            tuple[Sentence, ...]: Top n sentences with the highest significance scores.
        """
        return self._graph.get_top_n_sentences(n)

    def summarize(self, n_sentences: int) -> str:
        """
        Returns a summary from the current sentence scores.

        Args:
            n_sentences (int): Number of sentences to include.

        Returns:
            str: Selected sentences in source order.
        """
        if (not isinstance(n_sentences, int) or
            isinstance(n_sentences, bool) or
            n_sentences <= 0):
            raise IncorrectArgumentError('Incorrect input argument')

        top_n = self._get_top_n_sentences(n_sentences)

        sorted_sentences = sorted(top_n, key=lambda x: x.get_position())

        return '\n'.join(sentence.get_text() for sentence in sorted_sentences)


class TextRankSummarizer(NaiveSummarizer):
    """
    TextRank algorithm for text summarization.

    Attributes:
        _damping_factor (float): Damping factor for score calculation.
        _convergence_threshold (float): Threshold for convergence of scores.
        _max_iter (int): Maximum number of iterations for score calculation.
        _scores (dict[Sentence, float]): Significance scores for each vertex.
    """

    def __init__(self, graph: TextGraph) -> None:
        """
        Initializes a TextRank summarizer with a similarity graph.

        Args:
            graph (TextGraph): Built graph of encoded sentences.
        """
        super().__init__(graph)
        self._damping_factor = 0.85
        self._convergence_threshold = 0.0001
        self._max_iter = 50
        self._scores = {}

    def __len__(self) -> int:
        """
        Returns the number of vertices in the graph.

        Returns:
            int: Number of vertices in the graph.
        """
        return len(self._scores)

    def __str__(self) -> str:
        """
        Returns a string representation of the TextRank summarizer.

        Returns:
            str: String representation of the TextRank summarizer.
        """
        return (
            f"TextRankSummarizer("
            f"graph=TextGraph(vertices={len(self._scores)}), "
            f"damping_factor={self._damping_factor}, "
            f"convergence_threshold={self._convergence_threshold}, "
            f"max_iter={self._max_iter})"
        )

    def _get_top_n_sentences(self, n: int) -> tuple[Sentence, ...]:
        """
        Returns the top n sentences with the highest significance scores.

        Args:
            n (int): Number of top sentences to return.

        Returns:
            tuple[Sentence, ...]: Top n sentences with the highest significance scores.
        """
        if (not isinstance(n, int) or
            isinstance(n, bool) or
            n <= 0):
            raise IncorrectArgumentError('Incorrect input argument')

        sorted_scores = sorted(
            self._scores.items(),
            key=lambda x: x[1],
            reverse=True
        )

        return tuple(sentence for sentence, _ in sorted_scores[:n])

    def _update_vertex_score(
        self,
        vertex: Sentence,
        incidental_vertices: Sequence[Sentence],
        current_scores: dict[Sentence, float],
    ) -> None:
        """
        Updates a vertex significance score using the TextRank formula.

        Args:
            vertex (Sentence): Sentence whose score should be updated.
            incidental_vertices (Sequence[Sentence]): Vertices related to the sentence.
            current_scores (dict[Sentence, float]): Current scores of all vertices.
        """
        if (not isinstance(vertex, Sentence) or
            not isinstance(incidental_vertices, (list, tuple)) or
            not isinstance(current_scores, dict) or
            not current_scores):
            raise IncorrectArgumentError('Incorrect input argument')

        score = 0.0
        for v in incidental_vertices:
            inout_score = self._graph.calculate_inout_score(v)
            score += current_scores[v] / inout_score

        new_weight = (1 - self._damping_factor) + self._damping_factor * score
        self._scores[vertex] = new_weight

    def train(self) -> None:
        """
        Iteratively calculates significance scores for all vertices until convergence.
        """
        vertices = self._graph.get_vertices()
        for vertex in vertices:
            self._scores[vertex] = 1.0

        vertices = self._graph.get_vertices()
        for _ in range(self._max_iter):
            prev_scores = self._scores.copy()
            for vertex in vertices:
                similar_vertices = [
                    v for v in vertices
                    if v != vertex and
                    self._graph.get_similarity_score(v, vertex) > 0
                ]
                self._update_vertex_score(vertex, similar_vertices, prev_scores)

            difference = sum(
                abs(self._scores[vertex] - prev_scores[vertex])
                for vertex in vertices
            )
            if difference <= self._convergence_threshold:
                break
