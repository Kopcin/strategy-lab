import os
from datetime import datetime

def save_model(model, loss):
    """
    Zapisuje model w folderze models/ z unikalną nazwą.

    :param model: Wytrenowany model LSTM
    :param loss: Strata modelu na zbiorze testowym (dla nazwy pliku)
    """

    model_dir = "models"
    if not os.path.exists(model_dir):
        os.makedirs(model_dir)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_filename = f"trading_model_{timestamp}_loss-{loss:.4f}.keras"

    model.save(model_filename)
    print(f"Model zapisany jako: {model_filename}")
