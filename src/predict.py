"""Inference utilities shared by the Streamlit application.

Loads the trained model artifacts produced by ``train.py`` and
exposes a simple ``predict_comments`` function used both for
single-comment predictions and bulk CSV predictions.
"""

import os

import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

from data_preprocessing import (
    LABEL_COLUMNS,
    clean_text,
    load_tokenizer,
    texts_to_padded_sequences,
)
from robustness import deobfuscate_text

MAX_LEN = 150
DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(__file__), '..', 'models'
)


def load_artifacts(model_dir=DEFAULT_MODEL_DIR):
    """Load the trained model and fitted tokenizer from disk.

    Args:
        model_dir: Directory containing ``toxicity_model.keras`` and
            ``tokenizer.pickle``.

    Returns:
        A ``(model, tokenizer)`` tuple.
    """
    model_path = os.path.join(model_dir, 'toxicity_model.keras')
    tokenizer_path = os.path.join(model_dir, 'tokenizer.pickle')
    model = load_model(model_path)
    tokenizer = load_tokenizer(tokenizer_path)
    return model, tokenizer


def predict_comments(
    comments, model, tokenizer, threshold=0.5, robust_mode=False
):
    """Predict toxicity probabilities for a list of raw comments.

    Args:
        comments: Iterable of raw comment strings.
        model: Loaded Keras model.
        tokenizer: Loaded/fitted Keras tokenizer.
        threshold: Probability cutoff used to derive binary flags.
        robust_mode: If True, run each comment through
            :func:`robustness.deobfuscate_text` before scoring, which
            decodes common evasion tricks (leetspeak, elongated
            letters, letter-spaced words) that would otherwise let a
            toxic comment slip past the classifier undetected.

    Returns:
        A DataFrame with the original comment plus one probability
        column and one binary flag column per toxicity label.
    """
    comments = list(comments)
    if robust_mode:
        scoring_text = [deobfuscate_text(comment) for comment in comments]
    else:
        scoring_text = comments
    cleaned = [clean_text(comment) for comment in scoring_text]
    padded = texts_to_padded_sequences(tokenizer, cleaned, max_len=MAX_LEN)
    probabilities = model.predict(padded, verbose=0)

    result = pd.DataFrame({'comment_text': list(comments)})
    if robust_mode:
        result['scored_as'] = scoring_text
    for idx, label in enumerate(LABEL_COLUMNS):
        result[f'{label}_probability'] = probabilities[:, idx]
        result[f'{label}_flag'] = (
            probabilities[:, idx] >= threshold
        ).astype(int)
    result['is_toxic'] = (
        result[[f'{label}_flag' for label in LABEL_COLUMNS]].sum(axis=1) > 0
    ).astype(int)
    return result
