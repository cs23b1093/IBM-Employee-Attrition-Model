# 🚀 Streamlit App Guide - Employee Attrition Predictor

## 📋 Overview

Professional Streamlit web application for predicting employee attrition using the trained AdaBoost model.

## 🎯 Features

### ✨ User Interface
- **Clean & Professional Design** with custom CSS styling
- **Three-column layout** for organized input
- **Real-time predictions** with confidence scores
- **Color-coded results** (Green = Stay, Red = Leave)
- **Interactive sidebar** with model information

### 🔧 Functionality
1. **Input Form** - 29 employee attributes across categories:
   - Personal Details (Age, Gender, Marital Status, Distance)
   - Education (Level, Field)
   - Job Details (Role, Level, Department, Travel)
   - Work Experience (Years, Promotions, Manager tenure)
   - Compensation (Income, Rates, Hikes, Stock Options)
   - Satisfaction & Performance (4 satisfaction metrics, involvement, rating)
   - Other (Overtime, Training)

2. **Prediction Pipeline**:
   - Loads saved preprocessor, feature engineer, and AdaBoost model
   - Applies preprocessing (encoding, scaling)
   - Creates 17 engineered features
   - Applies PCA transformation
   - Makes prediction with probability scores

3. **Results Display**:
   - Clear prediction (Stay/Leave)
   - Confidence percentage
   - Probability breakdown for both outcomes
   - Actionable recommendations based on prediction
   - Input summary view

## 🚀 Installation & Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models First (if not done)
```bash
cd src
python pipeline.py
cd ..
```

This creates the required model files in `models/` folder:
- `preprocessor.pkl`
- `feature_engineer.pkl`
- `adaboost_model.pkl`

### 3. Run the Streamlit App
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## 📱 How to Use

1. **Fill Employee Details**
   - Navigate through three columns
   - Enter all required information
   - Use dropdowns for categorical fields
   - Use number inputs for numeric fields

2. **Click "Predict Attrition"**
   - Button is centered and prominent
   - Shows loading spinner during prediction

3. **View Results**
   - See prediction with confidence score
   - Check probability breakdown
   - Read personalized recommendations
   - Expand to view input summary

## 🎨 UI Components

### Color Scheme
- **Primary Blue**: #1f77b4 (Headers)
- **Orange**: #ff7f0e (Sub-headers)
- **Green**: #28a745 (Low Risk - Stay)
- **Red**: #dc3545 (High Risk - Leave)
- **Light Gray**: #f0f2f6 (Metric cards)

### Layout
- **Wide layout** for better space utilization
- **Sidebar** with model info and instructions
- **Three-column form** for organized input
- **Responsive design** adapts to screen size

## 🔍 Prediction Logic

```python
Input Data → Preprocessing → Feature Engineering → PCA → AdaBoost Model → Prediction
```

1. **Preprocessing**: Encodes categorical variables, scales numeric features
2. **Feature Engineering**: Creates 17 derived features (ratios, interactions, composites)
3. **PCA**: Reduces dimensionality while retaining 95% variance
4. **AdaBoost**: Makes final prediction with probability scores

## 💡 Recommendations Engine

### High Risk (Likely to Leave)
- Schedule one-on-one meetings
- Review compensation
- Discuss promotions
- Recognize achievements
- Improve work-life balance
- Offer training opportunities

### Low Risk (Likely to Stay)
- Maintain engagement
- Provide regular feedback
- Support career development
- Monitor satisfaction

## 🛠️ Customization

### Change Model
To use Random Forest instead of AdaBoost:
```python
model = ModelTrainer.load('models/random_forest_model.pkl')
```

### Modify Styling
Edit the CSS in the `st.markdown()` section at the top of `app.py`

### Add Features
Add new input fields in `create_input_form()` function

## 📊 Model Information Display

Sidebar shows:
- Algorithm name (AdaBoost)
- Number of engineered features (17)
- PCA components count
- Usage instructions

## 🐛 Troubleshooting

### Error: "Models not found"
**Solution**: Run the pipeline first to train and save models
```bash
cd src && python pipeline.py
```

### Error: "Module not found"
**Solution**: Install dependencies
```bash
pip install -r requirements.txt
```

### Port already in use
**Solution**: Specify different port
```bash
streamlit run app.py --server.port 8502
```

## 📈 Performance

- **Load Time**: ~2-3 seconds (models cached)
- **Prediction Time**: <1 second
- **Memory Usage**: ~200-300 MB

## 🎯 Best Practices

1. **Always train models first** before running the app
2. **Use realistic values** for accurate predictions
3. **Review recommendations** for actionable insights
4. **Check input summary** to verify entered data

## 🔐 Security Notes

- App runs locally by default
- No data is stored or transmitted
- All predictions happen in-memory
- Models are loaded from local files

## 📝 Future Enhancements

Potential additions:
- Batch prediction from CSV upload
- Model comparison (RF vs AdaBoost)
- Feature importance visualization
- Historical prediction tracking
- Export results to PDF/Excel
- Dark mode toggle

---

**Enjoy predicting employee attrition with confidence!** 🎉
