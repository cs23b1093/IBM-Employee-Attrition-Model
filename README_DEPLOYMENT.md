# 🚀 Deployment Guide - Employee Attrition Predictor

## Streamlit Community Cloud (Recommended - FREE)

### Prerequisites:
1. GitHub account
2. Trained models in `models/` folder

### Steps:

#### 1. Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit - Employee Attrition Predictor"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

#### 2. Deploy on Streamlit Cloud
1. Go to https://share.streamlit.io/
2. Sign in with GitHub
3. Click "New app"
4. Select your repository
5. Set:
   - **Main file path**: `app.py`
   - **Python version**: 3.9+
6. Click "Deploy"

#### 3. Important Files to Include:
- ✅ `app.py` - Main application
- ✅ `requirements.txt` - Dependencies
- ✅ `models/` folder with:
  - `adaboost_model.pkl`
  - `random_forest_model.pkl`
  - `transformers.pkl`
- ✅ `src/` folder with:
  - `preprocessing.py`
  - `feature_engineering.py`
  - `model_train.py`

### Alternative: Heroku

#### 1. Create Procfile
```
web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
```

#### 2. Create setup.sh
```bash
mkdir -p ~/.streamlit/
echo "[server]
headless = true
port = $PORT
enableCORS = false
" > ~/.streamlit/config.toml
```

#### 3. Deploy
```bash
heroku login
heroku create your-app-name
git push heroku main
```

### Alternative: Docker

#### 1. Create Dockerfile
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py"]
```

#### 2. Build & Run
```bash
docker build -t attrition-app .
docker run -p 8501:8501 attrition-app
```

## 📝 Notes:

- **Model files** must be included (they're large, consider Git LFS)
- **CSV data** is in `.gitignore` (don't upload sensitive data)
- **Environment variables** can be set in Streamlit Cloud settings
- **Free tier** has resource limits

## 🔗 Useful Links:

- Streamlit Cloud: https://streamlit.io/cloud
- Heroku: https://www.heroku.com/
- Docker Hub: https://hub.docker.com/

## ⚠️ Before Deployment:

1. Test locally: `streamlit run app.py`
2. Check all models are in `models/` folder
3. Verify `requirements.txt` is complete
4. Remove any sensitive data/credentials
