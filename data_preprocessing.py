import numpy as np
from sklearn.preprocessing import MinMaxScaler

def generate_lstm_sequences(df, window=60, forecast_horizon=1):
    """
    Tworzy sekwencje danych wejściowych i docelowych do modelu LSTM na podstawie szeregów czasowych.

    Parametry:
    - df: DataFrame z kolumną 'close' (1-godzinny interwał)
    - window: liczba godzin do uwzględnienia jako dane wejściowe
    - forecast_horizon: ile godzin naprzód ma przewidywać model

    Zwraca:
    - x: sekwencje wejściowe o kształcie (n, window, 1)
    - y: sekwencje docelowe (n, forecast_horizon)
    - scaler: obiekt MinMaxScaler do odwrócenia skalowania
    """

    data = df['close'].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    x, y = [], []
    for i in range(window, len(scaled_data) - forecast_horizon):
        x.append(scaled_data[i-window:i, 0])   # Wejście: okno danych z przeszłości
        y.append(scaled_data[i:i+forecast_horizon, 0])  # Wyjście: następne N punktów w przyszłości

    x, y = np.array(x), np.array(y)
    x = np.reshape(x, (x.shape[0], x.shape[1], 1))  # Dopasowanie do LSTM

    return x, y, scaler
