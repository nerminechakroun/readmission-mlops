import joblib
import numpy as np

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


# Chemin du modèle
MODEL_PATH = "models/readmission_model.joblib"


# Charger le modèle
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    raise RuntimeError(f"Impossible de charger le modèle : {e}")


# Création de l'application FastAPI
app = FastAPI(
    title="Readmission Prediction API",
    description="API de prédiction de réadmission des patients diabétiques",
    version="1.0.0"
)


# Structure des données reçues
class PredictionRequest(BaseModel):
    features: list[float]


# Route principale
@app.get("/")
def root():
    return {
        "message": "Readmission Prediction API",
        "status": "OK"
    }


# Endpoint de prédiction
@app.post("/predict")
def predict(request: PredictionRequest):

    try:
        # Vérifier le nombre de features
        expected_features = model.n_features_in_

        if len(request.features) != expected_features:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Le modèle attend {expected_features} features, "
                    f"mais {len(request.features)} ont été fournies."
                )
            )

        # Transformer les données en tableau numpy
        X = np.array([request.features])

        # Faire la prédiction
        prediction = model.predict(X)[0]

        if prediction == 1:
            message = "Le patient risque d'être réadmis dans les 30 jours."
        else:
            message = "Le patient ne sera probablement pas réadmis dans les 30 jours."

        return {
          "prediction": int(prediction),
             "message": message
        }
    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erreur pendant la prédiction : {str(e)}"
        )
