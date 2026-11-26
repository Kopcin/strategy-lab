import numpy as np

def predict_future(model, x_test, scaler):
    """
    Generuje prognozy cen na podstawie modelu.
    """
    predictions = model.predict(x_test)
    return scaler.inverse_transform(predictions)
