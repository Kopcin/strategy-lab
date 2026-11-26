import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import random

from data_fetcher import fetch_data
from data_preprocessing import scale_close_prices, split_lstm_sequences
from model import build_model
from prediction import predict_future
from visualization import plot_predictions
from utils import save_model
from trading_strategy import simple_trading_strategy, improved_trading_strategy


def main():
    # Parametry danych
    symbol = "ETHUSDT"
    interval = "1h"
    data_limit = 1000
    sample_size = 500

    # Parametry modeli
    window = 60
    forecast_horizon_1h = 1
    forecast_horizon_new = 3

    # Parametry podziału danych
    train_ratio = 0.64
    validation_ratio = 0.16

    # Parametry treningu
    batch_size = 32
    epochs = 20

    # Pobranie danych
    df = fetch_data(
        symbol=symbol,
        interval=interval,
        limit=data_limit
    )

    if df is None or len(df) < sample_size:
        print("Brak wystarczających danych do trenowania modelu.")
        return

    # Losowy, chronologiczny fragment danych
    random_start = random.randint(0, len(df) - sample_size)
    random_end = random_start + sample_size

    df_random = df.iloc[random_start:random_end].copy()

    # Wyznaczenie granic zbiorów przed normalizacją
    train_end = int(len(df_random) * train_ratio)

    validation_end = int(
        len(df_random) * (train_ratio + validation_ratio)
    )

    # Normalizacja bez data leakage.
    # Skaler jest dopasowywany wyłącznie do danych treningowych,
    # a następnie wykorzystywany do transformacji wszystkich danych.
    scaled_data, scaler = scale_close_prices(
        df_random,
        train_end
    )

    # Przygotowanie danych do modeli LSTM:
    # x_*_1h, y_*_1h — dane wejściowe i oczekiwane
    # (znane z historii) wyjścia na kolejną godzinę po każdym oknie.
    #
    # x_*_new, y_*_new — dane wejściowe i oczekiwane
    # (znane z historii) wyjścia dla modelu prognozującego
    # na kolejne 3 godziny (co godzinę).

    # UWAGA: model z forecast_horizon=3 nie przewiduje
    # jednej wartości "za 3 godziny",
    # ale całą sekwencję 3 wartości — na kolejne 3 godziny
    # (czyli 1h, 2h, 3h naprzód).

    # Wartości y nie są przewidywaniami, ale rzeczywistymi
    # wartościami z danych historycznych.
    # Są używane jako "prawidłowa odpowiedź"
    # podczas trenowania i oceny modeli.

    # Przygotowanie danych dla modelu 1h
    (
        (x_train_1h, y_train_1h),
        (x_validation_1h, y_validation_1h),
        (x_test_1h, y_test_1h)
    ) = split_lstm_sequences(
        scaled_data,
        train_end=train_end,
        validation_end=validation_end,
        window=window,
        forecast_horizon=forecast_horizon_1h
    )

    # Przygotowanie danych dla modelu 3h
    (
        (x_train_new, y_train_new),
        (x_validation_new, y_validation_new),
        (x_test_new, y_test_new)
    ) = split_lstm_sequences(
        scaled_data,
        train_end=train_end,
        validation_end=validation_end,
        window=window,
        forecast_horizon=forecast_horizon_new
    )

    # Informacje o podziale danych
    print("\nPodział danych historycznych:")
    print(f"Training:   {train_end} godzin")
    print(f"Validation: {validation_end - train_end} godzin")
    print(f"Test:       {len(df_random) - validation_end} godzin")

    print("\nSekwencje modelu 1h:")
    print(f"Training:   {len(x_train_1h)}")
    print(f"Validation: {len(x_validation_1h)}")
    print(f"Test:       {len(x_test_1h)}")

    print("\nSekwencje modelu 3h:")
    print(f"Training:   {len(x_train_new)}")
    print(f"Validation: {len(x_validation_new)}")
    print(f"Test:       {len(x_test_new)}")

    # Tworzenie modeli
    model_lstm_1h = build_model(
        (window, 1),
        forecast_horizon_1h
    )

    model_lstm_new = build_model(
        (window, 1),
        forecast_horizon_new
    )

    # Trenowanie modelu 1h
    print("\nRozpoczynanie treningu modelu LSTM 1h...")

    model_lstm_1h.fit(
        x_train_1h,
        y_train_1h,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(
            x_validation_1h,
            y_validation_1h
        ),
        shuffle=False
    )

    # Trenowanie modelu 3h
    print("\nRozpoczynanie treningu modelu LSTM 3h...")

    model_lstm_new.fit(
        x_train_new,
        y_train_new,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(
            x_validation_new,
            y_validation_new
        ),
        shuffle=False
    )

    # Przewidywanie cen
    predictions_lstm_1h = predict_future(
        model_lstm_1h,
        x_test_1h,
        scaler
    )

    predictions_lstm_new = predict_future(
        model_lstm_new,
        x_test_new,
        scaler
    )

    # --- Strategia handlowa oparta na predykcjach ---
    # Wybierz tylko jeden model do akcji kupno/sprzedaż.

    # Wspólna długość zbiorów testowych obu modeli.
    # Model 3h ma o dwie sekwencje mniej niż model 1h.
    common_length = len(y_test_new)

    # Dopasowanie indeksów czasowych do pierwszej wartości
    # docelowej każdej sekwencji.
    test_end = validation_end + common_length

    test_df = df_random.iloc[
        validation_end:test_end
    ]

    # Prawdziwe ceny dla porównania — model 1h
    # real_prices_1h = scaler.inverse_transform(
    #     y_test_1h[:common_length]
    # )

    # Prawdziwe ceny dla porównania — model 3h
    real_prices_3h_ahead = scaler.inverse_transform(y_test_new)

    # --- Model 1h ---

    # Prosta strategia handlowa
    # buy_sell_points, final_value = simple_trading_strategy(
    #     test_df,
    #     real_prices_1h,
    #     predictions_lstm_1h[:common_length]
    # )

    # Ulepszona strategia handlowa
    # buy_sell_points, final_value = improved_trading_strategy(
    #     test_df,
    #     real_prices_1h,
    #     predictions_lstm_1h[:common_length]
    # )

    # --- Model 3h ---

    # Prosta strategia handlowa
    # buy_sell_points, final_value = simple_trading_strategy(
    #     test_df,
    #     real_prices_3h_ahead,
    #     predictions_lstm_new
    # )

    # Ulepszona strategia handlowa
    buy_sell_points, final_value = improved_trading_strategy(
        test_df,
        real_prices_3h_ahead,
        predictions_lstm_new
    )

    # Wizualizacja wyników
    plot_predictions(
        # Fragment danych historycznych odpowiadający prognozom
        test_df,

        # Rzeczywiste ceny docelowe dla modelu 1h
        # po odwrotnym skalowaniu
        scaler.inverse_transform(y_test_1h[:common_length]),

        # Prognozy modelu dla 1 godziny do przodu
        predictions_lstm_1h[:common_length],

        # Prognozy modelu dla 3 kolejnych godzin
        predictions_lstm_new,

        # Horyzont czasowy drugiego modelu (np. 3h)
        forecast_horizon_new,

        # Lista punktów kupna/sprzedaży wygenerowana przez strategię
        buy_sell_points
    )

    # Ocena modelu na niezależnym zbiorze testowym
    print("\nOcena modelu LSTM 3h:")

    loss = model_lstm_new.evaluate(
        x_test_new,
        y_test_new
    )

    # Zapis modelu
    save_model(model_lstm_new, loss)


if __name__ == "__main__":
    main()