import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import random
import numpy as np
from data_fetcher import fetch_data
from data_preprocessing import generate_lstm_sequences
from model import build_model
from prediction import predict_future
from visualization import plot_predictions
from utils import save_model
from trading_strategy import simple_trading_strategy, improved_trading_strategy
from sklearn.model_selection import train_test_split

def main():
    # Pobranie danych
    df = fetch_data(symbol="ETHUSDT", interval="1h", limit=1000)
    if df is None:
        print("Brak danych do trenowania modelu.")
        return

    # Losowy fragment danych do trenowania
    random_start = random.randint(0, len(df) - 500)
    random_end = random_start + 500
    df_random = df.iloc[random_start:random_end]

    # Parametry modeli
    forecast_horizon_1h = 1
    forecast_horizon_new = 3

    # Przygotowanie danych do modeli LSTM:
    # x_1h, y_1h — dane wejściowe i oczekiwane (znane z historii) wyjścia na kolejną godzinę po każdym oknie
    # x_new, y_new — dane wejściowe i oczekiwane (znane z historii) wyjścia dla modelu prognozującego na kolejne 3 godziny (co godzinę)

    # UWAGA: model z forecast_horizon=3 nie przewiduje jednej wartości "za 3 godziny",
    #        ale całą sekwencję 3 wartości — na kolejne 3 godziny (czyli 1h, 2h, 3h naprzód).

    # y_1h i y_new to nie przewidywania, ale rzeczywiste wartości z danych historycznych.
    # Są używane jako „prawidłowa odpowiedź” podczas trenowania modeli.

    x_1h, y_1h, scaler_1h = generate_lstm_sequences(df_random, window=60, forecast_horizon=forecast_horizon_1h)
    x_new, y_new, scaler_new = generate_lstm_sequences(df_random, window=60, forecast_horizon=forecast_horizon_new)

    # Podział danych na zbiór treningowy i testowy (bez tasowania, bo dane są sekwencyjne)
    x_train_1h, x_test_1h, y_train_1h, y_test_1h = train_test_split(x_1h, y_1h, test_size=0.2, shuffle=False)
    x_train_new, x_test_new, y_train_new, y_test_new = train_test_split(x_new, y_new, test_size=0.2, shuffle=False)

    # Tworzenie modeli
    model_lstm_1h = build_model((x_train_1h.shape[1], 1), forecast_horizon_1h)
    model_lstm_new = build_model((x_train_new.shape[1], 1), forecast_horizon_new)

    # Trenowanie modeli
    model_lstm_1h.fit(x_train_1h, y_train_1h, batch_size=32, epochs=20, validation_split=0.2)
    model_lstm_new.fit(x_train_new, y_train_new, batch_size=32, epochs=20, validation_split=0.2)

    # Przewidywanie cen
    predictions_lstm_1h = predict_future(model_lstm_1h, x_test_1h, scaler_1h)
    predictions_lstm_new = predict_future(model_lstm_new, x_test_new, scaler_new)

    # --- Strategia handlowa oparta na predykcjach ---
    # Wybierz tylko jeden model do akcji kupno sprzedaż

    # Prawdziwe ceny dla porównania
    # test_df = df_random.iloc[-len(y_test_1h):]
    # real_prices_1h = scaler_1h.inverse_transform(y_test_1h)
    test_df = df_random.iloc[-len(y_test_new):]
    real_prices_3h_ahead = scaler_new.inverse_transform(y_test_new)

    # buy_sell_points, final_value = simple_trading_strategy(test_df, real_prices_3h_ahead, predictions_lstm_new)
    buy_sell_points, final_value = improved_trading_strategy(test_df, real_prices_3h_ahead, predictions_lstm_new)

    # Wizualizacja wyników
    plot_predictions(
        df_random,                          # Wybrany fragment danych historycznych
        scaler_1h.inverse_transform(y_1h),  # Rzeczywiste ceny (docelowe) dla modelu 1h po odwrotnym skalowaniu
        predictions_lstm_1h,                # Prognozy modelu dla 1 godziny do przodu
        predictions_lstm_new,               # Prognozy modelu dla 3 godzin do przodu
        forecast_horizon_new,               # Horyzont czasowy drugiego modelu (np. 3h)
        buy_sell_points                     # Lista punktów kupna/sprzedaży wygenerowana przez strategię
    )

    # Ocena modelu i zapis
    loss = model_lstm_new.evaluate(x_test_new, y_test_new)
    save_model(model_lstm_new, loss)

if __name__ == "__main__":
    main()
