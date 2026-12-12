import mlflow
import os
from dotenv import load_dotenv
from pipeline.static_data import model_name
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from serving.validation import LightGbmInput
load_dotenv()

try:

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI","http://localhost:5000"))

    model = mlflow.lightgbm.load_model(f"models:/{model_name}/1")
except Exception:
    print("MODEL NOT FOUND !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
    model = None

app = FastAPI()


@app.get("/")
def redirect_response():
    return RedirectResponse(url='/welcome')

@app.get("/welcome")
def welcome():
    if model is not None:
        return {'ok':True,'description':'welcome to the /welcome endpoint','features':f'features are {model.feature_name()}'}

    return {'ok':False,'description':"We couldn't load the model due to issues"}

@app.get("/health/{item_id}")
def welcome(item_id:int):
    return {'ok':True,'description':'welcome to the /welcome endpoint','parameter':item_id}

@app.post("/predict/") 
async def calculate_prediction(input:LightGbmInput):
    return {'item':input}