from fastapi import FastAPI, BackgroundTasks
from train import train_one_epoch, model
import torch

app = FastAPI(title="Neural Net MNIST API")

# Root endpoint for browser check
@app.get("/")
async def root():
    return {"message": "API is running. Use /train or /predict endpoints."}

# POST endpoint to start training
@app.post("/train")
async def train_endpoint(background_tasks: BackgroundTasks):
    background_tasks.add_task(train_one_epoch)
    return {"status": "Training started in background"}

# GET endpoint for /train to show friendly message in browser
@app.get("/train")
async def train_get():
    return {"message": "Use POST request to start training."}

# POST endpoint to predict
@app.post("/predict")
async def predict_endpoint(data: dict):
    try:
        x = torch.tensor(data['x']).unsqueeze(0).unsqueeze(0).float()  # [1,1,28,28]
    except Exception as e:
        return {"error": f"Invalid input format: {e}"}

    model.eval()
    with torch.no_grad():
        pred = model(x)
        predicted_class = torch.argmax(pred, dim=1).item()
    return {"prediction": predicted_class}

# GET endpoint for /predict to show friendly message in browser
@app.get("/predict")
async def predict_get():
    return {"message": "Use POST request with JSON body to get predictions."}
