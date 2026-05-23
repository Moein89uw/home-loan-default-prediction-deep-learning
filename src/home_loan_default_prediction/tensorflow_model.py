from __future__ import annotations


def build_keras_model(input_dim: int, learning_rate: float = 5e-4):
    """Build the Keras neural network used for loan-default prediction."""
    try:
        import tensorflow as tf
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for the Keras model. Install it with `pip install tensorflow`."
        ) from exc

    tf.random.set_seed(42)

    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(128, activation="relu"),
        keras.layers.Dropout(0.40),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dropout(0.40),
        keras.layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc"), keras.metrics.Recall(name="recall")],
    )
    return model


def make_early_stopping(patience: int = 10):
    try:
        from tensorflow import keras
    except ImportError as exc:
        raise ImportError("TensorFlow is required for Keras callbacks.") from exc

    return keras.callbacks.EarlyStopping(
        monitor="val_auc",
        patience=patience,
        mode="max",
        restore_best_weights=True,
    )
