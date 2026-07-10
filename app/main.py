import streamlit as st
import pandas as pd
import joblib
import os

# Page configuration
st.set_page_config(
    page_title="Acme Bank - Marketing Portal",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for a premium look
st.markdown("""
<style>
    .reportview-container {
        background: #f0f2f6;
    }
    .metric-container {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        text-align: center;
    }
    .stButton>button {
        background-color: #2e6bc6;
        color: white;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model_xgb_precontact.pkl')
    return joblib.load(model_path)

try:
    pipeline = load_model()
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

def assign_priority(probability):
    if probability >= 0.35: # Custom business logic threshold
        return '1 - Very High Priority'
    elif probability >= 0.20:
        return '2 - High Priority'
    elif probability >= 0.10:
        return '3 - Medium Priority'
    else:
        return '4 - Low Priority'

def get_priority_color(priority):
    if 'Very High' in priority: return "red"
    if 'High' in priority: return "orange"
    if 'Medium' in priority: return "blue"
    return "gray"

# --- MAIN DASHBOARD ---
st.title("🏦 Term Deposit Prediction Portal")
st.markdown("Welcome to the Acme Bank AI-powered marketing dashboard. Select an operating mode below.")

mode = st.radio("Select Mode", ["Single Customer Analysis", "Batch Campaign Processing"], horizontal=True)

st.markdown("---")

if mode == "Single Customer Analysis":
    st.header("👤 Single Customer Analysis")
    
    # Layout with Sidebar
    st.sidebar.header("Customer Profile")
    
    with st.sidebar.form("customer_form"):
        st.subheader("Demographics")
        age = st.slider("Age", 18, 100, 35)
        job = st.selectbox("Job", ['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 'management', 'retired', 'self-employed', 'services', 'student', 'technician', 'unemployed', 'unknown'])
        marital = st.selectbox("Marital Status", ['married', 'single', 'divorced'])
        education = st.selectbox("Education", ['primary', 'secondary', 'tertiary', 'unknown'])
        
        st.subheader("Financials")
        balance = st.number_input("Average Yearly Balance (€)", value=1000)
        default = st.selectbox("Has Credit in Default?", ['yes', 'no'], index=1)
        housing = st.selectbox("Has Housing Loan?", ['yes', 'no'])
        loan = st.selectbox("Has Personal Loan?", ['yes', 'no'], index=1)
        
        st.subheader("Campaign History")
        contact = st.selectbox("Contact Communication Type", ['cellular', 'telephone', 'unknown'])
        day = st.slider("Last Contact Day of Month", 1, 31, 15)
        month = st.selectbox("Last Contact Month", ['jan', 'feb', 'mar', 'apr', 'may', 'jun', 'jul', 'aug', 'sep', 'oct', 'nov', 'dec'])
        campaign = st.number_input("Contacts during this campaign", min_value=1, value=1)
        pdays = st.number_input("Days since last campaign contact (-1 if never)", min_value=-1, value=-1)
        previous = st.number_input("Number of contacts before this campaign", min_value=0, value=0)
        poutcome = st.selectbox("Outcome of previous campaign", ['unknown', 'other', 'failure', 'success'])
        
        submit_button = st.form_submit_button("Predict Subscription")

    if submit_button:
        # Construct DataFrame
        input_data = pd.DataFrame([{
            'age': age, 'job': job, 'marital': marital, 'education': education, 'default': default,
            'balance': balance, 'housing': housing, 'loan': loan, 'contact': contact, 'day': day,
            'month': month, 'campaign': campaign, 'pdays': pdays, 'previous': previous, 'poutcome': poutcome
        }])
        
        with st.spinner("Analyzing profile..."):
            prob = pipeline.predict_proba(input_data)[0][1]
            priority = assign_priority(prob)
            color = get_priority_color(priority)
            
            st.markdown("### Prediction Results")
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown(f"""
                <div class='metric-container'>
                    <h4>Subscription Probability</h4>
                    <h1 style='color:{color}'>{prob*100:.1f}%</h1>
                </div>
                """, unsafe_allow_html=True)
                
            with col2:
                st.markdown(f"""
                <div class='metric-container'>
                    <h4>Marketing Priority</h4>
                    <h1 style='color:{color}'>{priority}</h1>
                </div>
                """, unsafe_allow_html=True)
            
            st.progress(float(prob))

else:
    st.header("📂 Batch Campaign Processing")
    st.markdown("Upload a raw CSV of customers (matching the schema of `bank-full.csv`) to instantly score and segment the entire list.")
    
    uploaded_file = st.file_uploader("Upload Customer List (.csv)", type="csv")
    
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file, sep=None, engine='python')
            required_cols = ['age', 'job', 'marital', 'education', 'default', 'balance', 'housing', 'loan', 'contact', 'day', 'month', 'campaign', 'pdays', 'previous', 'poutcome']
            
            # Check if all columns exist
            if not all(col in df.columns for col in required_cols):
                st.error(f"Missing required columns. Please ensure your CSV has: {', '.join(required_cols)}")
            else:
                with st.spinner("Processing campaign list..."):
                    # Extract features
                    X = df[required_cols]
                    
                    # Predict probabilities
                    probs = pipeline.predict_proba(X)[:, 1]
                    df['Subscription_Probability'] = probs.round(4)
                    df['Priority_Tier'] = df['Subscription_Probability'].apply(assign_priority)
                    
                    # Display metrics
                    st.success(f"Successfully processed {len(df)} customers!")
                    
                    st.markdown("### Campaign Segmentation Overview")
                    tier_counts = df['Priority_Tier'].value_counts().sort_index()
                    st.bar_chart(tier_counts)
                    
                    # Download button
                    csv = df.to_csv(index=False).encode('utf-8')
                    st.download_button(
                        label="Download Scored Campaign List",
                        data=csv,
                        file_name='scored_campaign_list.csv',
                        mime='text/csv',
                    )
                    
                    st.dataframe(df[['Priority_Tier', 'Subscription_Probability', 'age', 'job', 'balance']].head(100))
                    
        except Exception as e:
            st.error(f"Error processing file: {e}")
