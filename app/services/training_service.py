import numpy as np

from app.models.lstm_model import create_lstm_model
from app.models.rls import RLS
from app.utils.metrics import regression_metrics


def train_hybrid_model(X_train, y_train, seq_length, epochs=5, batch_size=32):

    lstm_model = create_lstm_model((seq_length, 1))
    rls_model = RLS(size=seq_length)

    for epoch in range(epochs):
        print(f"Epoch {epoch+1}/{epochs}")

        lstm_model.fit(X_train, y_train, epochs=1, batch_size=batch_size, verbose=1)

        lstm_outputs = lstm_model.predict(X_train, batch_size=batch_size)

        for i in range(len(X_train)):
            X_seq = X_train[i]
            next_return = lstm_outputs[i, 0]

            rls_input = np.concatenate(
                [X_seq[1:].reshape(-1, 1), [[next_return]]],
                axis=0
            )

            rls_model.update(rls_input.flatten(), y_train[i])

    # Final train predictions
    train_predictions = predict_hybrid(lstm_model, rls_model, X_train)

    metrics = regression_metrics(y_train, train_predictions)

    return {
        "lstm_model": lstm_model,
        "rls_model": rls_model,
        "train_metrics": metrics
    }

def predict_hybrid(lstm_model, rls_model, X_test):

    predictions = []
    lstm_outputs = lstm_model.predict(X_test, batch_size=32)

    for i in range(len(X_test)):
        X_seq = X_test[i]
        next_return = lstm_outputs[i, 0]

        rls_input = np.concatenate(
            [X_seq[1:].reshape(-1, 1), [[next_return]]],
            axis=0
        )

        rls_prediction = rls_model.predict(rls_input.flatten())
        predictions.append(float(rls_prediction))

    return np.array(predictions)