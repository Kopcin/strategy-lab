import numpy as np
from sklearn.preprocessing import MinMaxScaler


def scale_close_prices(df, train_end):
    """
    Normalizuje ceny zamknięcia.

    Skaler jest dopasowywany wyłącznie do danych treningowych,
    a następnie wykorzystywany do transformacji całego zbioru.

    Parametry:
    - df: DataFrame z kolumną 'close'
    - train_end: indeks końca zbioru treningowego (wyłączny)

    Zwraca:
    - scaled_data: znormalizowane dane
    - scaler: dopasowany MinMaxScaler
    """

    data = df["close"].values.reshape(-1, 1)

    if not 0 < train_end < len(data):
        raise ValueError("Nieprawidłowa granica zbioru treningowego.")

    scaler = MinMaxScaler(feature_range=(0, 1))

    # Dopasowanie wyłącznie na danych treningowych
    scaler.fit(data[:train_end])

    # Transformacja wszystkich danych tym samym skalerem
    scaled_data = scaler.transform(data)

    return scaled_data, scaler


def generate_lstm_sequences(
    scaled_data,
    window=60,
    forecast_horizon=1,
    start_index=0,
    end_index=None
):
    """
    Generuje sekwencje wejściowe i docelowe dla modelu LSTM.

    Dane wejściowe mogą wykorzystywać wcześniejszy kontekst
    historyczny, ale wszystkie wartości docelowe muszą należeć
    do wskazanego zbioru.

    Parametry:
    - scaled_data: znormalizowane ceny
    - window: liczba godzin historycznych
    - forecast_horizon: liczba prognozowanych godzin
    - start_index: początek zakresu wartości docelowych
    - end_index: koniec zakresu wartości docelowych (wyłączny)

    Zwraca:
    - x: dane wejściowe (samples, window, 1)
    - y: dane docelowe (samples, forecast_horizon)
    """

    if end_index is None:
        end_index = len(scaled_data)

    if window < 1 or forecast_horizon < 1:
        raise ValueError("Window i forecast_horizon muszą być dodatnie.")

    if not 0 <= start_index < end_index <= len(scaled_data):
        raise ValueError("Nieprawidłowy zakres danych.")

    first_target = max(window, start_index)
    last_target = end_index - forecast_horizon

    if first_target > last_target:
        raise ValueError("Za mało danych do wygenerowania sekwencji.")

    x, y = [], []

    for i in range(first_target, last_target + 1):
        # Dane historyczne dostępne przed momentem prognozy
        x.append(scaled_data[i - window:i])

        # Wartości docelowe należące wyłącznie do danego zbioru
        y.append(scaled_data[i:i + forecast_horizon, 0])

    return np.array(x), np.array(y)


def split_lstm_sequences(
    scaled_data,
    train_end,
    validation_end,
    window=60,
    forecast_horizon=1
):
    """
    Generuje chronologiczne zbiory treningowy, walidacyjny
    i testowy bez nakładania się wartości docelowych.

    Zwraca:
    - (x_train, y_train)
    - (x_validation, y_validation)
    - (x_test, y_test)
    """

    if not 0 < train_end < validation_end < len(scaled_data):
        raise ValueError("Nieprawidłowe granice zbiorów danych.")

    train = generate_lstm_sequences(
        scaled_data,
        window=window,
        forecast_horizon=forecast_horizon,
        start_index=0,
        end_index=train_end
    )

    validation = generate_lstm_sequences(
        scaled_data,
        window=window,
        forecast_horizon=forecast_horizon,
        start_index=train_end,
        end_index=validation_end
    )

    test = generate_lstm_sequences(
        scaled_data,
        window=window,
        forecast_horizon=forecast_horizon,
        start_index=validation_end,
        end_index=len(scaled_data)
    )

    return train, validation, test