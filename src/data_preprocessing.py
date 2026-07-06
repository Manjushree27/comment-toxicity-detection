"""Data loading and text preprocessing utilities.

This module handles Step 1 of the project approach: data exploration
and preparation. It loads the Jigsaw comment-toxicity dataset, cleans
the raw comment text, tokenizes it, removes stopwords, and vectorizes
it (via a Keras ``Tokenizer`` + padded sequences) so it can be fed to
the deep learning model defined in ``model.py``.
"""

import pickle
import re
import string

import numpy as np
import pandas as pd
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

LABEL_COLUMNS = [
    'toxic',
    'severe_toxic',
    'obscene',
    'threat',
    'insult',
    'identity_hate',
]

try:
    STOPWORDS = set(stopwords.words('english'))
except LookupError:
    import nltk
    nltk.download('stopwords', quiet=True)
    STOPWORDS = set(stopwords.words('english'))
_URL_PATTERN = re.compile(r'https?://\S+|www\.\S+')
_NON_ALPHA_PATTERN = re.compile(r'[^a-z\s]')
_MULTI_SPACE_PATTERN = re.compile(r'\s+')


def load_dataset(path):
    """Load a CSV dataset from ``path`` into a pandas DataFrame.

    Args:
        path: Path to a CSV file (train.csv or test.csv).

    Returns:
        A pandas DataFrame with the file's contents.
    """
    return pd.read_csv(path)


def clean_text(text):
    """Clean a single raw comment string.

    Cleaning steps:
        1. Lowercase the text.
        2. Remove URLs.
        3. Remove punctuation, digits, and other non-alphabetic
           characters.
        4. Collapse repeated whitespace.
        5. Remove English stopwords.

    Args:
        text: Raw comment text.

    Returns:
        The cleaned, whitespace-normalized string.
    """
    if not isinstance(text, str):
        return ''

    text = text.lower()
    text = _URL_PATTERN.sub(' ', text)
    text = text.translate(str.maketrans('', '', string.digits))
    text = _NON_ALPHA_PATTERN.sub(' ', text)
    tokens = text.split()
    tokens = [word for word in tokens if word not in STOPWORDS]
    text = ' '.join(tokens)
    text = _MULTI_SPACE_PATTERN.sub(' ', text).strip()
    return text


def clean_dataframe(df, text_column='comment_text'):
    """Apply :func:`clean_text` to an entire DataFrame column.

    Args:
        df: DataFrame containing raw comment text.
        text_column: Name of the column holding the comment text.

    Returns:
        The same DataFrame with an added ``clean_text`` column.
    """
    df = df.copy()
    df['clean_text'] = df[text_column].apply(clean_text)
    return df


def build_tokenizer(texts, vocab_size=20000, oov_token='<OOV>'):
    """Fit a Keras ``Tokenizer`` on the given corpus.

    Args:
        texts: Iterable of cleaned text strings.
        vocab_size: Maximum number of words to keep in the vocabulary.
        oov_token: Token used for out-of-vocabulary words.

    Returns:
        A fitted ``Tokenizer`` instance.
    """
    tokenizer = Tokenizer(num_words=vocab_size, oov_token=oov_token)
    tokenizer.fit_on_texts(texts)
    return tokenizer


def texts_to_padded_sequences(tokenizer, texts, max_len=150):
    """Vectorize text into padded integer sequences.

    Args:
        tokenizer: A fitted Keras ``Tokenizer``.
        texts: Iterable of cleaned text strings.
        max_len: Sequence length to pad/truncate to.

    Returns:
        A NumPy array of shape ``(len(texts), max_len)``.
    """
    sequences = tokenizer.texts_to_sequences(texts)
    return pad_sequences(
        sequences, maxlen=max_len, padding='post', truncating='post'
    )


def save_tokenizer(tokenizer, path):
    """Persist a fitted tokenizer to disk with pickle."""
    with open(path, 'wb') as file_handle:
        pickle.dump(tokenizer, file_handle, protocol=pickle.HIGHEST_PROTOCOL)


def load_tokenizer(path):
    """Load a previously saved tokenizer from disk."""
    with open(path, 'rb') as file_handle:
        return pickle.load(file_handle)


def get_labels(df, label_columns=None):
    """Extract the multi-label target matrix from a DataFrame.

    Args:
        df: DataFrame containing the label columns.
        label_columns: Optional override of the default label names.

    Returns:
        A NumPy array of shape ``(n_samples, n_labels)``.
    """
    label_columns = label_columns or LABEL_COLUMNS
    return df[label_columns].values.astype(np.float32)
