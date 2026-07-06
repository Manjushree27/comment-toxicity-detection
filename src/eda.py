"""Exploratory Data Analysis for the comment toxicity dataset.

Generates the summary statistics and chart assets used by the
Streamlit dashboard's "Data Insights" tab, and prints a text summary
to the console for quick inspection (Step 1 of the project
approach).
"""

import json
import os

import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

from data_preprocessing import LABEL_COLUMNS, load_dataset  # noqa: E402

ASSETS_DIR = os.path.join(os.path.dirname(__file__), '..', 'assets')


def summarize(df):
    """Compute headline dataset statistics.

    Args:
        df: The raw training DataFrame.

    Returns:
        A dictionary of summary statistics.
    """
    label_counts = df[LABEL_COLUMNS].sum().to_dict()
    clean_count = int((df[LABEL_COLUMNS].sum(axis=1) == 0).sum())
    summary = {
        'total_comments': int(len(df)),
        'clean_comments': clean_count,
        'toxic_comments': int(len(df) - clean_count),
        'label_counts': {k: int(v) for k, v in label_counts.items()},
        'avg_comment_length_chars': float(
            df['comment_text'].str.len().mean()
        ),
        'max_comment_length_chars': int(df['comment_text'].str.len().max()),
    }
    return summary


def plot_label_distribution(df, output_path):
    """Save a bar chart of positive counts per toxicity label."""
    counts = df[LABEL_COLUMNS].sum().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(counts.index, counts.values, color='#c0392b')
    ax.set_ylabel('Number of comments')
    ax.set_title('Toxic Label Distribution')
    ax.tick_params(axis='x', rotation=30)
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_clean_vs_toxic(df, output_path):
    """Save a pie chart comparing clean vs. toxic comment counts."""
    clean_count = int((df[LABEL_COLUMNS].sum(axis=1) == 0).sum())
    toxic_count = len(df) - clean_count
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(
        [clean_count, toxic_count],
        labels=['Clean', 'Toxic (any category)'],
        autopct='%1.1f%%',
        colors=['#2ecc71', '#e74c3c'],
    )
    ax.set_title('Clean vs. Toxic Comments')
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def plot_length_distribution(df, output_path):
    """Save a histogram of comment character lengths."""
    lengths = df['comment_text'].str.len().clip(upper=1500)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(lengths, bins=40, color='#2980b9')
    ax.set_xlabel('Comment length (characters, clipped at 1500)')
    ax.set_ylabel('Frequency')
    ax.set_title('Comment Length Distribution')
    fig.tight_layout()
    fig.savefig(output_path, dpi=120)
    plt.close(fig)


def main():
    """Run EDA and persist chart assets + a JSON summary."""
    os.makedirs(ASSETS_DIR, exist_ok=True)
    data_path = os.path.join(
        os.path.dirname(__file__), '..', 'data', 'train.csv'
    )
    df = load_dataset(data_path)

    summary = summarize(df)
    print(json.dumps(summary, indent=2))

    with open(
        os.path.join(ASSETS_DIR, 'eda_summary.json'), 'w', encoding='utf-8'
    ) as file_handle:
        json.dump(summary, file_handle, indent=2)

    plot_label_distribution(
        df, os.path.join(ASSETS_DIR, 'label_distribution.png')
    )
    plot_clean_vs_toxic(
        df, os.path.join(ASSETS_DIR, 'clean_vs_toxic.png')
    )
    plot_length_distribution(
        df, os.path.join(ASSETS_DIR, 'length_distribution.png')
    )
    print(f'Saved EDA assets to {ASSETS_DIR}')


if __name__ == '__main__':
    main()
