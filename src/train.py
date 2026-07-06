"""End-to-end training script for the comment toxicity model.

Runs the full pipeline described in the project approach:
    1. Data exploration and preparation.
    2. Model development and training.
    3. Model evaluation.
    4. Persisting artifacts (model, tokenizer, metrics) for the
       Streamlit application to consume at inference time.

Usage:
    python train.py --sample-size 40000 --epochs 4
"""

import argparse
import json
import os
import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping

from data_preprocessing import (
    LABEL_COLUMNS,
    build_tokenizer,
    clean_dataframe,
    get_labels,
    load_dataset,
    save_tokenizer,
    texts_to_padded_sequences,
)
from model import build_lstm_model

VOCAB_SIZE = 20000
MAX_LEN = 150
RANDOM_STATE = 42


def parse_args():
    """Parse command line arguments for the training run."""
    parser = argparse.ArgumentParser(
        description='Train the comment toxicity detection model.'
    )
    parser.add_argument(
        '--data-path',
        default=os.path.join(os.path.dirname(__file__), '..', 'data',
                              'train.csv'),
        help='Path to the labeled training CSV file.',
    )
    parser.add_argument(
        '--sample-size',
        type=int,
        default=None,
        help='Optional number of rows to sample for faster training.',
    )
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument(
        '--output-dir',
        default=os.path.join(os.path.dirname(__file__), '..', 'models'),
    )
    return parser.parse_args()


def evaluate(model, x_test, y_test):
    """Compute evaluation metrics for the trained model.

    Args:
        model: Trained Keras model.
        x_test: Padded test sequences.
        y_test: True multi-label targets.

    Returns:
        A dictionary of overall and per-label metrics.
    """
    y_prob = model.predict(x_test, verbose=0)
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        'overall': {
            'subset_accuracy': float(accuracy_score(y_test, y_pred)),
            'micro_f1': float(
                f1_score(y_test, y_pred, average='micro', zero_division=0)
            ),
            'macro_f1': float(
                f1_score(y_test, y_pred, average='macro', zero_division=0)
            ),
            'micro_roc_auc': float(
                roc_auc_score(y_test, y_prob, average='micro')
            ),
        },
        'per_label': {},
    }

    for idx, label in enumerate(LABEL_COLUMNS):
        metrics['per_label'][label] = {
            'precision': float(
                precision_score(
                    y_test[:, idx], y_pred[:, idx], zero_division=0
                )
            ),
            'recall': float(
                recall_score(y_test[:, idx], y_pred[:, idx], zero_division=0)
            ),
            'f1': float(
                f1_score(y_test[:, idx], y_pred[:, idx], zero_division=0)
            ),
            'roc_auc': float(
                roc_auc_score(y_test[:, idx], y_prob[:, idx])
            ),
            'support_positive': int(y_test[:, idx].sum()),
        }
    return metrics


def main():
    """Run the full data-to-model training pipeline."""
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    print('[1/6] Loading dataset...')
    df = load_dataset(args.data_path)
    if args.sample_size:
        df = df.sample(
            n=min(args.sample_size, len(df)), random_state=RANDOM_STATE
        ).reset_index(drop=True)
    print(f'  Loaded {len(df)} rows.')

    print('[2/6] Cleaning text (lowercase, de-noise, stopword removal)...')
    df = clean_dataframe(df)

    print('[3/6] Splitting train / test sets...')
    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE
    )

    print('[4/6] Fitting tokenizer and vectorizing text...')
    tokenizer = build_tokenizer(train_df['clean_text'], vocab_size=VOCAB_SIZE)
    x_train = texts_to_padded_sequences(
        tokenizer, train_df['clean_text'], max_len=MAX_LEN
    )
    x_test = texts_to_padded_sequences(
        tokenizer, test_df['clean_text'], max_len=MAX_LEN
    )
    y_train = get_labels(train_df)
    y_test = get_labels(test_df)

    print('[5/6] Building and training the Bidirectional LSTM model...')
    model = build_lstm_model(vocab_size=VOCAB_SIZE, max_len=MAX_LEN)
    model.summary()

    early_stop = EarlyStopping(
        monitor='val_loss', patience=2, restore_best_weights=True
    )

    start_time = time.time()
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=[early_stop],
        verbose=2,
    )
    train_seconds = time.time() - start_time
    print(f'  Training completed in {train_seconds:.1f}s.')

    print('[6/6] Evaluating on the held-out test split...')
    metrics = evaluate(model, x_test, y_test)
    metrics['training'] = {
        'n_train_samples': int(len(train_df)),
        'n_test_samples': int(len(test_df)),
        'epochs_run': len(history.history['loss']),
        'training_seconds': round(train_seconds, 1),
        'vocab_size': VOCAB_SIZE,
        'max_len': MAX_LEN,
    }

    print(json.dumps(metrics['overall'], indent=2))

    model_path = os.path.join(args.output_dir, 'toxicity_model.keras')
    tokenizer_path = os.path.join(args.output_dir, 'tokenizer.pickle')
    metrics_path = os.path.join(args.output_dir, 'metrics.json')

    model.save(model_path)
    save_tokenizer(tokenizer, tokenizer_path)
    with open(metrics_path, 'w', encoding='utf-8') as file_handle:
        json.dump(metrics, file_handle, indent=2)

    print(f'Saved model to {model_path}')
    print(f'Saved tokenizer to {tokenizer_path}')
    print(f'Saved metrics to {metrics_path}')


if __name__ == '__main__':
    main()
