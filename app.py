from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Startup Success Predictor API")

MODEL_PATH = "models/model.joblib"

if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None
    print(f"⚠️ Attention : Le modèle n'a pas été trouvé à l'emplacement {MODEL_PATH}")

class StartupFeatures(BaseModel):
    angel_amount_usd: float
    years_to_angel: float
    category_code: str
    country_code: str

@app.post("/predict")
def predict(features: StartupFeatures):
    if model is None:
        raise HTTPException(status_code=500, detail="Le modèle n'est pas chargé sur le serveur.")
    
    try:
        input_data = pd.DataFrame([{
            "angel_amount_usd": features.angel_amount_usd,
            "years_to_angel": features.years_to_angel,
            "category_code": features.category_code,
            "country_code": features.country_code
        }])
        
        prediction = model.predict(input_data)[0]
        
        return {
            "prediction": int(prediction),
            "message": "Succès" if prediction == 1 else "Échec (pas de follow-on)"
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur lors de la prédiction : {str(e)}")
