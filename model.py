from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Input

def build_model(input_shape, forecast_horizon):
    """
    Tworzy model LSTM do przewidywania cen kryptowalut.
    """
    model = Sequential([
        Input(shape=input_shape),
        LSTM(units=50, return_sequences=True),
        LSTM(units=50, return_sequences=False),
        Dense(units=25),
        Dense(units=forecast_horizon)  # Wyjście przewiduje wiele wartości
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model
