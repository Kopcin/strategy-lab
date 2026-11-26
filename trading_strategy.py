import numpy as np

def simple_trading_strategy(df, y_test, predictions, threshold=0.01, initial_investment=100):
    """
    Symuluje strategię kupna i sprzedaży w oparciu o przewidywane ceny.

    :param df: DataFrame z danymi OHLCV
    :param y_test: Rzeczywiste ceny
    :param predictions: Prognozowane ceny przez model
    :param threshold: Procentowa różnica prognozy względem rzeczywistej ceny, aby kupić/sprzedać
    :param initial_investment: Kwota początkowa w zł
    :return: Lista transakcji (kupna/sprzedaży) i końcowa wartość portfela
    """
    cash = initial_investment
    shares = 0
    buy_sell_points = []

    for i in range(len(predictions)):
        real_price = y_test[i][0]  # Rzeczywista cena
        predicted_price = predictions[i][0]  # Prognoza

        # Decyzja o kupnie
        if real_price < predicted_price * (1 - threshold) and cash > 0:
            shares = cash / real_price  # Kupujemy za dostępny kapitał
            cash = 0
            buy_sell_points.append(("buy", df.index[-len(y_test) + i], real_price))
            print(f"Kupno: {shares:.4f} jednostek po {real_price:.2f} zł ({df.index[-len(y_test) + i]})")

        # Decyzja o sprzedaży
        elif real_price > predicted_price * (1 + threshold) and shares > 0:
            cash = shares * real_price  # Sprzedajemy wszystkie jednostki
            shares = 0
            buy_sell_points.append(("sell", df.index[-len(y_test) + i], real_price))
            print(f"Sprzedaż: {cash:.2f} zł po {real_price:.2f} zł ({df.index[-len(y_test) + i]})")

    # Finalna wartość portfela
    final_value = cash if shares == 0 else shares * y_test[-1][0]
    profit_loss = final_value - initial_investment
    print(f"\nZysk/Strata: {profit_loss:.2f} zł")

    return buy_sell_points, final_value


def improved_trading_strategy(df, y_test, predictions, threshold=0.01, stop_loss=0.02, take_profit=0.05, ma_period=50, initial_investment=100):
    """
    Ulepszona strategia:
    - Uwzględnia trend (50-okresowa średnia krocząca)
    - Stop-loss na poziomie 2%
    - Take-profit na poziomie 5%
    """
    cash = initial_investment
    shares = 0
    buy_sell_points = []
    moving_average = df['close'].rolling(window=ma_period).mean().values[-len(y_test):]
    entry_price = None  # Cena zakupu do monitorowania stop-loss / take-profit

    for i in range(len(predictions)):
        real_price = y_test[i][0]
        predicted_price = predictions[i][0]
        trend = real_price > moving_average[i] if i >= ma_period else True  # Sprawdzanie trendu

        if real_price < predicted_price * (1 - threshold) and cash > 0 and trend:
            shares = cash / real_price
            cash = 0
            entry_price = real_price
            buy_sell_points.append(("buy", df.index[-len(y_test) + i], real_price))
            print(f"Kupno: {shares:.4f} jednostek po {real_price:.2f} zł ({df.index[-len(y_test) + i]})")

        elif shares > 0:
            # Stop-loss: zamykamy pozycję, jeśli spadnie o więcej niż 2%
            if real_price <= entry_price * (1 - stop_loss):
                cash = shares * real_price
                shares = 0
                buy_sell_points.append(("sell", df.index[-len(y_test) + i], real_price))
                print(f"Sprzedaż: {cash:.2f} zł po {real_price:.2f} zł ({df.index[-len(y_test) + i]})")

            # Take-profit: zamykamy pozycję, jeśli zysk przekroczy 5%
            elif real_price >= entry_price * (1 + take_profit):
                cash = shares * real_price
                shares = 0
                buy_sell_points.append(("sell", df.index[-len(y_test) + i], real_price))
                print(f"Sprzedaż: {cash:.2f} zł po {real_price:.2f} zł ({df.index[-len(y_test) + i]})")

    final_value = cash if shares == 0 else shares * y_test[-1][0]
    profit_loss = final_value - initial_investment
    print(f"\nZysk/Strata: {profit_loss:.2f} zł") # dodaj w %

    return buy_sell_points, final_value