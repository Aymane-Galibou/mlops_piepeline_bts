import mlflow
import os
from dotenv import load_dotenv
from pipeline.static_data import model_name
load_dotenv()

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI","http://localhost:5000"))

model = mlflow.lightgbm.load_model(f"models:/{model_name}/1")


print(model.feature_name())