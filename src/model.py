"""Deep learning model architecture for comment toxicity detection.

This module defines Step 2 of the project approach: model
development. It implements a Bidirectional LSTM (a Recurrent Neural
Network variant) that performs multi-label classification across the
six toxicity categories present in the Jigsaw dataset.
"""

from tensorflow.keras.layers import (
    Bidirectional,
    Dense,
    Dropout,
    Embedding,
    GlobalMaxPooling1D,
    Input,
    LSTM,
)
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam

from data_preprocessing import LABEL_COLUMNS


def build_lstm_model(
    vocab_size=20000,
    max_len=150,
    embedding_dim=64,
    lstm_units=32,
    dense_units=64,
    dropout_rate=0.3,
    n_labels=None,
    learning_rate=1e-3,
):
    """Build and compile a Bidirectional LSTM toxicity classifier.

    Architecture:
        Input -> Embedding -> Bidirectional(LSTM) -> GlobalMaxPooling1D
        -> Dense(ReLU) -> Dropout -> Dense(sigmoid, one unit per label)

    A sigmoid output layer with binary cross-entropy loss is used
    (rather than softmax) because toxicity labels are not mutually
    exclusive: a single comment can be simultaneously toxic, obscene,
    and an insult.

    Args:
        vocab_size: Vocabulary size used by the tokenizer/embedding.
        max_len: Length of the padded input sequences.
        embedding_dim: Dimensionality of the word embedding vectors.
        lstm_units: Number of units in each LSTM direction.
        dense_units: Number of units in the fully connected layer.
        dropout_rate: Dropout probability applied before the output.
        n_labels: Number of output labels. Defaults to the six
            standard Jigsaw toxicity categories.
        learning_rate: Learning rate for the Adam optimizer.

    Returns:
        A compiled ``tf.keras.Model`` ready for training.
    """
    n_labels = n_labels or len(LABEL_COLUMNS)

    inputs = Input(shape=(max_len,), name='comment_input')
    x = Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        name='word_embedding',
    )(inputs)
    x = Bidirectional(
        LSTM(lstm_units, return_sequences=True), name='bidirectional_lstm'
    )(x)
    x = GlobalMaxPooling1D(name='global_max_pool')(x)
    x = Dense(dense_units, activation='relu', name='dense_relu')(x)
    x = Dropout(dropout_rate, name='dropout')(x)
    outputs = Dense(n_labels, activation='sigmoid', name='toxicity_output')(x)

    model = Model(inputs=inputs, outputs=outputs, name='toxicity_lstm')
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy', 'AUC'],
    )
    return model
