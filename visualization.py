import matplotlib.pyplot as plt
import pandas as pd

def plot_predictions(df, y_test, predictions_1h, predictions_new, forecast_horizon_new, buy_sell_points):
    """
    Rysuje wykres porównujący rzeczywiste ceny z prognozami modeli.
    oraz oznacza punkty kupna/sprzedaży wygenerowane przez strategię.

    Parametry:
    - df: Pandas DataFrame z danymi historycznymi (kolumny: ceny, indeks: daty)
    - y_test: Rzeczywiste ceny do porównania z prognozami modelu (po inverse_transform)
    - predictions_1h: Prognozy modelu LSTM dla 1 godziny do przodu
    - predictions_new: Prognozy modelu LSTM dla forecast_horizon_new godzin do przodu (np. 3h)
    - forecast_horizon_new: Liczba godzin dla drugiego modelu (int, np. 3)
    - buy_sell_points: Lista punktów decyzyjnych [(action, timestamp, price), ...]
    """

    # Znajdź najkrótszą długość spośród danych, aby uniknąć błędów indeksowania
    min_len = min(len(y_test), len(predictions_1h), len(predictions_new))

    # Wyodrębnij indeksy dla ostatnich punktów
    index_base = df.index[-min_len:]

    # Przesuń indeks y_test o forecast_horizon_new godzin w lewo,
    # aby dla czasu T zobaczyć cenę z T + forecast_horizon_new
    shifted_y_test = pd.Series(y_test[-min_len:].flatten(), index=index_base)
    shifted_y_test.index = shifted_y_test.index - pd.Timedelta(hours=forecast_horizon_new)

    plt.figure(figsize=(12, 6))
    plt.plot(index_base, df['close'].values[-min_len:], label='Cena rzeczywista (z danych)', color='gray')
    # plt.plot(shifted_y_test.index, shifted_y_test.values, label='Rzeczywista przyszła cena', color='blue')
    plt.plot(index_base, predictions_1h[-min_len:], label='Prognoza 1h', linestyle='dashed', color='red')
    plt.plot(index_base, predictions_new[:min_len, 0], label=f'Prognoza {forecast_horizon_new}h',
             linestyle='dashed', color='green')

    buy_points = [(time, price) for action, time, price in buy_sell_points if action == "buy"]
    sell_points = [(time, price) for action, time, price in buy_sell_points if action == "sell"]

    if buy_points:
        buy_times, buy_prices = zip(*buy_points)
        plt.scatter(buy_times, buy_prices, marker='^', color='green', s=100, label="Kupno")

    if sell_points:
        sell_times, sell_prices = zip(*sell_points)
        plt.scatter(sell_times, sell_prices, marker='v', color='red', s=100, label="Sprzedaż")

    plt.title(f'Porównanie prognoz LSTM (1h vs {forecast_horizon_new}h)')
    plt.xlabel('Data')
    plt.ylabel('Cena')
    plt.legend()
    plt.show()
