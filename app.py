import streamlit as st
import pandas as pd
import numpy as np
import pickle
import sys
import os

# Add src to path
sys.path.append('src')

from preprocessing import DataPreprocessor
from feature_engineering import FeatureEngineer
from model_train import ModelTrainer

# Page configuration
st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👔",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #ff7f0e;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .stay-box {
        background-color: #d4edda;
        border: 2px solid #28a745;
    }
    .leave-box {
        background-color: #f8d7da;
        border: 2px solid #dc3545;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model_and_transformers():
    """Load trained AdaBoost model and fitted transformers"""
    try:
        import pickle
        
        # Load the trained AdaBoost model
        model = ModelTrainer.load('models/adaboost_model.pkl')
        
        # Load fitted transformers
        with open('models/transformers.pkl', 'rb') as f:
            transformers = pickle.load(f)
        
        return model, transformers
    except Exception as e:
        st.error(f"Error loading model: {e}")
        st.info("Please run the pipeline first: `python src/pipeline.py`")
        return None, None

def create_input_form():
    """Create input form for employee data"""
    st.markdown('<p class="sub-header">📝 Employee Information</p>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Personal Details**")
        age = st.number_input("Age", min_value=18, max_value=65, value=30)
        gender = st.selectbox("Gender", ["Male", "Female"])
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
        distance_from_home = st.number_input("Distance From Home (km)", min_value=0, max_value=100, value=10)
        
        st.markdown("**Education**")
        education = st.selectbox("Education Level", [1, 2, 3, 4, 5], 
                                format_func=lambda x: {1: "Below College", 2: "College", 3: "Bachelor", 4: "Master", 5: "Doctor"}[x])
        education_field = st.selectbox("Education Field", 
                                      ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"])
    
    with col2:
        st.markdown("**Job Details**")
        job_role = st.selectbox("Job Role", 
                               ["Sales Executive", "Research Scientist", "Laboratory Technician", 
                                "Manufacturing Director", "Healthcare Representative", "Manager", 
                                "Sales Representative", "Research Director", "Human Resources"])
        job_level = st.selectbox("Job Level", [1, 2, 3, 4, 5])
        department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
        business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
        
        st.markdown("**Work Experience**")
        total_working_years = st.number_input("Total Working Years", min_value=0, max_value=40, value=10)
        years_at_company = st.number_input("Years At Company", min_value=0, max_value=40, value=5)
        years_in_current_role = st.number_input("Years In Current Role", min_value=0, max_value=20, value=3)
        years_since_last_promotion = st.number_input("Years Since Last Promotion", min_value=0, max_value=15, value=1)
        years_with_curr_manager = st.number_input("Years With Current Manager", min_value=0, max_value=20, value=3)
        num_companies_worked = st.number_input("Number of Companies Worked", min_value=0, max_value=10, value=2)
    
    with col3:
        st.markdown("**Compensation**")
        monthly_income = st.number_input("Monthly Income ($)", min_value=1000, max_value=20000, value=5000, step=100)
        hourly_rate = st.number_input("Hourly Rate ($)", min_value=30, max_value=100, value=65)
        daily_rate = st.number_input("Daily Rate ($)", min_value=100, max_value=1500, value=800)
        monthly_rate = st.number_input("Monthly Rate ($)", min_value=2000, max_value=30000, value=15000, step=100)
        percent_salary_hike = st.number_input("Percent Salary Hike (%)", min_value=0, max_value=25, value=15)
        stock_option_level = st.selectbox("Stock Option Level", [0, 1, 2, 3])
        
        st.markdown("**Satisfaction & Performance**")
        environment_satisfaction = st.selectbox("Environment Satisfaction", [1, 2, 3, 4],
                                               format_func=lambda x: {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}[x])
        job_satisfaction = st.selectbox("Job Satisfaction", [1, 2, 3, 4],
                                       format_func=lambda x: {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}[x])
        relationship_satisfaction = st.selectbox("Relationship Satisfaction", [1, 2, 3, 4],
                                                format_func=lambda x: {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}[x])
        work_life_balance = st.selectbox("Work Life Balance", [1, 2, 3, 4],
                                        format_func=lambda x: {1: "Bad", 2: "Good", 3: "Better", 4: "Best"}[x])
        job_involvement = st.selectbox("Job Involvement", [1, 2, 3, 4],
                                      format_func=lambda x: {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}[x])
        performance_rating = st.selectbox("Performance Rating", [1, 2, 3, 4],
                                         format_func=lambda x: {1: "Low", 2: "Good", 3: "Excellent", 4: "Outstanding"}[x])
        
        st.markdown("**Other Details**")
        over_time = st.selectbox("Over Time", ["Yes", "No"])
        training_times_last_year = st.number_input("Training Times Last Year", min_value=0, max_value=6, value=2)
    
    # Create dataframe
    input_data = {
        'Age': age,
        'BusinessTravel': business_travel,
        'DailyRate': daily_rate,
        'Department': department,
        'DistanceFromHome': distance_from_home,
        'Education': education,
        'EducationField': education_field,
        'EnvironmentSatisfaction': environment_satisfaction,
        'Gender': gender,
        'HourlyRate': hourly_rate,
        'JobInvolvement': job_involvement,
        'JobLevel': job_level,
        'JobRole': job_role,
        'JobSatisfaction': job_satisfaction,
        'MaritalStatus': marital_status,
        'MonthlyIncome': monthly_income,
        'MonthlyRate': monthly_rate,
        'NumCompaniesWorked': num_companies_worked,
        'OverTime': over_time,
        'PercentSalaryHike': percent_salary_hike,
        'PerformanceRating': performance_rating,
        'RelationshipSatisfaction': relationship_satisfaction,
        'StockOptionLevel': stock_option_level,
        'TotalWorkingYears': total_working_years,
        'TrainingTimesLastYear': training_times_last_year,
        'WorkLifeBalance': work_life_balance,
        'YearsAtCompany': years_at_company,
        'YearsInCurrentRole': years_in_current_role,
        'YearsSinceLastPromotion': years_since_last_promotion,
        'YearsWithCurrManager': years_with_curr_manager
    }
    
    return pd.DataFrame([input_data])

def predict_attrition(input_df, model, transformers):
    """Make prediction using the complete pipeline"""
    try:
        # Step 1: Initialize preprocessor
        preprocessor = DataPreprocessor(remove_outliers=False)
        preprocessor.scaler = transformers['scaler']
        preprocessor.label_encoders = transformers['label_encoders']
        preprocessor.categorical_cols = transformers['categorical_cols']
        preprocessor.numeric_cols = transformers['numeric_cols']
        
        # Clean and encode data
        df_clean = preprocessor.clean_data(input_df)
        df_encoded = preprocessor.encode_categorical(df_clean, fit=False)
        df_scaled = preprocessor.scale_features(df_encoded, fit=False)
        
        # Step 2: Feature Engineering
        feature_engineer = FeatureEngineer()
        X_engineered = feature_engineer.create_features(df_scaled)
        
        # Step 3: Apply saved PCA transformation
        feature_engineer.pca = transformers['pca']
        feature_engineer.numeric_features = transformers['pca_features']
        
        X_final = feature_engineer.pca.transform(X_engineered[feature_engineer.numeric_features])
        pca_columns = [f'PC{i+1}' for i in range(feature_engineer.pca.n_components_)]
        X_final_df = pd.DataFrame(X_final, columns=pca_columns)
        
        # Step 4: Make prediction using AdaBoost model
        prediction = model.model.predict(X_final_df)[0]
        probability = model.model.predict_proba(X_final_df)[0]
        
        return prediction, probability
    except Exception as e:
        st.error(f"Prediction error: {e}")
        st.error(f"Details: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None, None

def main():
    # Header
    st.markdown('<p class="main-header">👔 Employee Attrition Prediction System</p>', unsafe_allow_html=True)
    st.markdown("### Predict whether an employee is likely to leave the company using AI-powered analysis")
    
    # Load model and transformers
    with st.spinner("Loading AI model..."):
        model, transformers = load_model_and_transformers()
    
    if model is None or transformers is None:
        st.stop()
    
    st.success("✅ Model loaded successfully! Using AdaBoost Classifier")
    
    # Sidebar
    with st.sidebar:
        st.image("https://img.icons8.com/fluency/96/000000/business.png", width=100)
        st.markdown("## About")
        st.info(
            "This application uses machine learning to predict employee attrition. "
            "Fill in the employee details and get instant predictions with confidence scores."
        )
        st.markdown("### Model Info")
        st.markdown(f"- **Algorithm**: AdaBoost Classifier")
        st.markdown(f"- **Features**: 17 engineered features")
        st.markdown(f"- **Dimensionality Reduction**: PCA")
        st.markdown("---")
        st.markdown("### How to Use")
        st.markdown("1. Fill in employee details")
        st.markdown("2. Click 'Predict Attrition'")
        st.markdown("3. View prediction & insights")
    
    # Input form
    input_df = create_input_form()
    
    # Predict button
    st.markdown("---")
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🔮 Predict Attrition", use_container_width=True, type="primary")
    
    if predict_button:
        with st.spinner("Analyzing employee data..."):
            prediction, probability = predict_attrition(input_df, model, transformers)
        
        if prediction is not None:
            st.markdown('<p class="sub-header">📊 Prediction Results</p>', unsafe_allow_html=True)
            
            # Prediction result
            if prediction == 1:
                st.markdown(
                    f'<div class="prediction-box leave-box">'
                    f'<h2 style="color: #dc3545; text-align: center;">⚠️ HIGH RISK - Employee Likely to Leave</h2>'
                    f'<h3 style="text-align: center;">Confidence: {probability[1]*100:.2f}%</h3>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f'<div class="prediction-box stay-box">'
                    f'<h2 style="color: #28a745; text-align: center;">✅ LOW RISK - Employee Likely to Stay</h2>'
                    f'<h3 style="text-align: center;">Confidence: {probability[0]*100:.2f}%</h3>'
                    f'</div>',
                    unsafe_allow_html=True
                )
            
            # Probability breakdown
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Probability of Staying", f"{probability[0]*100:.2f}%", 
                         delta=None if prediction == 0 else f"-{(probability[1]-probability[0])*100:.1f}%")
            with col2:
                st.metric("Probability of Leaving", f"{probability[1]*100:.2f}%",
                         delta=None if prediction == 1 else f"-{(probability[0]-probability[1])*100:.1f}%")
            
            # Recommendations
            st.markdown('<p class="sub-header">💡 Recommendations</p>', unsafe_allow_html=True)
            
            if prediction == 1:
                st.warning("**Action Required:** This employee shows high attrition risk. Consider the following:")
                recommendations = [
                    "🎯 Schedule a one-on-one meeting to discuss career goals and concerns",
                    "💰 Review compensation package and consider salary adjustment",
                    "📈 Discuss promotion opportunities and career development plans",
                    "🏆 Recognize achievements and provide positive feedback",
                    "🤝 Improve work-life balance and reduce overtime if applicable",
                    "📚 Offer training and skill development opportunities"
                ]
                for rec in recommendations:
                    st.markdown(f"- {rec}")
            else:
                st.success("**Good News:** This employee shows low attrition risk.")
                st.markdown("Continue to:")
                recommendations = [
                    "✅ Maintain current engagement levels",
                    "✅ Provide regular feedback and recognition",
                    "✅ Support career development goals",
                    "✅ Monitor satisfaction levels periodically"
                ]
                for rec in recommendations:
                    st.markdown(f"- {rec}")
            
            # Show input summary
            with st.expander("📋 View Input Summary"):
                # Convert to string to avoid Arrow serialization issues
                display_df = input_df.T.copy()
                display_df.columns = ['Value']
                st.dataframe(display_df, width='stretch')

if __name__ == "__main__":
    main()
