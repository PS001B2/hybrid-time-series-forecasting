from keras.models import Sequential
from keras.layers import LSTM, Dense


def create_lstm_model(input_shape, output_dim=1):
    model = Sequential([
        LSTM(320, input_shape=input_shape, return_sequences=True),
        LSTM(320, return_sequences=True),
        LSTM(320, return_sequences=False),
        Dense(320, activation='relu'),
        Dense(80, activation='relu'),
        Dense(output_dim, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='mean_squared_error')
    return model