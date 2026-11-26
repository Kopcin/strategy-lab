import os

from matplotlib import dates
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Input
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.preprocessing import MinMaxScaler
from datetime import datetime
from scipy.signal import argrelextrema

# Pobierz dane OHLCV z Binance
def fetch_data(symbol="ETHUSDT", interval="1h", limit=1000):
    try:
        url = f'https://api.binance.com/api/v3/klines'
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()

        # Tworzenie DataFrame
        df = pd.DataFrame(data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'close_time',
                                         'quote_asset_volume', 'number_of_trades', 'taker_buy_base_asset_volume',
                                         'taker_buy_quote_asset_volume', 'ignore'])
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        df['close'] = df['close'].astype(float)
        df.set_index('timestamp', inplace=True)
        return df
    except requests.exceptions.RequestException as e:
        print(f"Błąd pobierania danych: {e}")
        return None

# Przygotowanie danych
def prepare_data(df, window=60):
    data = df['close'].values.reshape(-1, 1)

    # Normalizacja danych
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(data)

    # Przygotowanie sekwencji danych do modelu LSTM
    X, y = [], []
    for i in range(window, len(scaled_data)):
        X.append(scaled_data[i-window:i, 0])
        y.append(scaled_data[i, 0])

    X, y = np.array(X), np.array(y)

    # Kształtowanie danych do formatu [samples, time_steps, features] dla LSTM
    X = np.reshape(X, (X.shape[0], X.shape[1], 1))
    
    # Upewniamy się, że y ma kształt (samples, 1)
    y = y.reshape(-1, 1)
    
    return X, y, scaler

# Zbudowanie modelu LSTM
def build_model(input_shape):
    model = Sequential([
        Input(shape=input_shape),
        LSTM(units=50, return_sequences=True),
        LSTM(units=50, return_sequences=False),
        Dense(units=25),
        Dense(units=1)
    ])
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def save_model(model, loss):
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_filename = f"trading_model_{timestamp}_loss-{loss:.4f}.keras"
    model.save(model_filename)
    print(f"Model zapisany jako: {model_filename}")

def main():
    df = fetch_data(symbol="ETHUSDT", interval="1h", limit=1000)
    
    if df is None:
        print("Brak danych do trenowania modelu.")
        return

    random_start = random.randint(0, len(df) - 500)
    random_end = random_start + 500
    df_random = df.iloc[random_start:random_end]

    X, y, scaler = prepare_data(df_random, window=60)

    train_size = int(len(X) * 0.8)
    X_train, X_test = X[:train_size], X[train_size:]
    y_train, y_test = y[:train_size], y[train_size:]

    model = build_model((X_train.shape[1], 1))

    checkpoint_callback = ModelCheckpoint("best_model.keras", save_best_only=True, monitor='loss', mode='min')
    early_stopping_callback = EarlyStopping(monitor='loss', patience=5)

    print("\nRozpoczynanie treningu modelu LSTM...")
    model.fit(X_train, y_train, batch_size=32, epochs=20, validation_data=(X_test, y_test),
              callbacks=[checkpoint_callback, early_stopping_callback])

    print("\nPrzeprowadzanie predykcji na danych testowych...")
    predictions = model.predict(X_test)

    predictions = scaler.inverse_transform(predictions)
    y_test = scaler.inverse_transform(y_test.reshape(-1, 1))

    # Zamieniamy predykcje na 1D numpy array
    predictions_array = np.array(predictions).flatten()

    # Znajdujemy lokalne minima (potencjalne momenty kupna)
    buy_indexes = argrelextrema(predictions_array, np.less, order=5)[0]

    # Znajdujemy lokalne maksima (potencjalne momenty sprzedaży)
    sell_indexes = argrelextrema(predictions_array, np.greater, order=5)[0]

    # Symulacja inwestycji
    threshold = 0.01  # % różnicy
    initial_investment = 100
    cash = initial_investment
    shares = 0
    buy_sell_points = []  # Lista do oznaczania punktów na wykresie

    for i in range(len(predictions)):
        real_price = y_test[i][0]
        predicted_price = predictions[i][0]

        if real_price < predicted_price * (1 - threshold) and cash > 0:
            shares = cash / real_price  # Kupujemy za dostępny kapitał
            cash = 0
            buy_sell_points.append(("buy", df.index[-len(y_test) + i], real_price))
            print(f"Kupno: {shares:.4f} akcji po cenie {real_price:.2f} zł ({df.index[-len(y_test) + i]})")

            # Sprzedaż, gdy rzeczywista cena jest dużo wyższa niż prognoza
        elif real_price > predicted_price * (1 + threshold) and shares > 0:
            cash = shares * real_price  # Sprzedajemy wszystkie akcje
            shares = 0
            buy_sell_points.append(("sell", df.index[-len(y_test) + i], real_price))
            print(
                f"Sprzedaż: sprzedaż akcji za {cash:.2f} zł po cenie {real_price:.2f} zł ({df.index[-len(y_test) + i]})")

    # Finalna wartość portfela
    final_value = cash if shares == 0 else shares * y_test[-1][0]
    profit_loss = final_value - initial_investment
    print(f"\nZysk/Strata na inwestycji 100 zł: {profit_loss:.2f} zł")
    
    # Ocena modelu
    y_test_scaled = scaler.transform(y_test)
    print("\nOcena modelu na danych testowych:")
    loss = model.evaluate(X_test, y_test_scaled)
    print(f"Test Loss (strata na danych testowych): {loss:0.4f}\n")

    save_model(model, loss)

    # Dodajemy znaczniki na wykresie
    buy_points = [(time, price) for action, time, price in buy_sell_points if action == "buy"]
    sell_points = [(time, price) for action, time, price in buy_sell_points if action == "sell"]

    plt.figure(figsize=(12, 6))
    plt.plot(df.index[-len(y_test):], y_test, color='blue', label='Rzeczywista cena')
    plt.plot(df.index[-len(y_test):], predictions, color='red', linestyle='dashed', label='Przewidywana cena')

    # Rysujemy punkty kupna (zielone trójkąty)
    if buy_points:
        buy_times, buy_prices = zip(*buy_points)
        plt.scatter(buy_times, buy_prices, marker='^', color='green', s=100, label="Kupno")

    # Rysujemy punkty sprzedaży (czerwone trójkąty)
    if sell_points:
        sell_times, sell_prices = zip(*sell_points)
        plt.scatter(sell_times, sell_prices, marker='v', color='red', s=100, label="Sprzedaż")

    plt.title('Prognoza cen ETH i decyzje inwestycyjne')
    plt.xlabel('Data')
    plt.ylabel('Cena')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()
