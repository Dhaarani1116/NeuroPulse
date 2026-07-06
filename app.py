import streamlit as st
import pandas as pd
import numpy as np
from model import generate_synthetic_data, calculate_privacy_score, generate_report_card, detect_relationships
from auth import register_user, login_user, get_user_stats, change_password, delete_account
import time
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Initialize session state for authentication
if 'authenticated' not in st.session_state:
    st.session_state.authenticated = False
if 'username' not in st.session_state:
    st.session_state.username = None
if 'current_page' not in st.session_state:
    st.session_state.current_page = 'login'  # login, signup, app

# Page configuration
st.set_page_config(
    page_title="NeuroPulse - AI-driven Synthetic Data Generation",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
    }
    .feature-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    .error-message {
        background-color: #f8d7da;
        color: #721c24;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# AUTHENTICATION PAGES
if not st.session_state.authenticated:
    # Show login/signup pages
    st.markdown('<div class="main-header">', unsafe_allow_html=True)
    st.title("🧠 NeuroPulse")
    st.subheader("AI-driven Synthetic Data Generation")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Navigation tabs
    col1, col2 = st.columns(2)
    with col1:
        if st.button("🔐 Login", use_container_width=True, 
                    type="primary" if st.session_state.current_page == 'login' else "secondary"):
            st.session_state.current_page = 'login'
            st.rerun()
    with col2:
        if st.button("📝 Sign Up", use_container_width=True,
                    type="primary" if st.session_state.current_page == 'signup' else "secondary"):
            st.session_state.current_page = 'signup'
            st.rerun()
    
    st.markdown("---")
    
    if st.session_state.current_page == 'login':
        st.subheader("🔐 Login to Your Account")
        
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="Enter your username")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            
            col1, col2, col3 = st.columns([1, 1, 1])
            with col2:
                submit = st.form_submit_button("Login", use_container_width=True, type="primary")
            
            if submit:
                if username and password:
                    success, message, user_data = login_user(username, password)
                    if success:
                        st.session_state.authenticated = True
                        st.session_state.username = username
                        st.success(message)
                        time.sleep(1)
                        st.rerun()
                    else:
                        st.error(message)
                else:
                    st.error("Please enter both username and password!")
        
        st.markdown("---")
        st.info("💡 **Don't have an account?** Click 'Sign Up' above to create one!")
        
        # Show stats
        stats = get_user_stats()
        st.markdown(f"📊 **{stats['total_users']}** users registered")
    
    else:  # Signup page
        st.subheader("📝 Create New Account")
        
        with st.form("signup_form"):
            new_username = st.text_input("Username", placeholder="Choose a username (min 3 characters)")
            email = st.text_input("Email", placeholder="Enter your email")
            new_password = st.text_input("Password", type="password", placeholder="Choose a password (min 6 characters)")
            confirm_password = st.text_input("Confirm Password", type="password", placeholder="Confirm your password")
            
            col1, col2, col3 = st.columns([1, 1, 1])
            with col2:
                submit = st.form_submit_button("Sign Up", use_container_width=True, type="primary")
            
            if submit:
                if new_username and email and new_password and confirm_password:
                    if new_password != confirm_password:
                        st.error("Passwords do not match!")
                    else:
                        success, message = register_user(new_username, email, new_password)
                        if success:
                            st.success(message)
                            st.info("Please login with your new credentials!")
                            time.sleep(2)
                            st.session_state.current_page = 'login'
                            st.rerun()
                        else:
                            st.error(message)
                else:
                    st.error("Please fill in all fields!")
        
        st.markdown("---")
        st.info("💡 **Already have an account?** Click 'Login' above to sign in!")
    
    # STOP HERE if not authenticated
    st.stop()

# USER IS AUTHENTICATED - Show main app
# Sidebar user info
st.sidebar.markdown(f"### 👤 Welcome, **{st.session_state.username}**!")
if st.sidebar.button("🚪 Logout", use_container_width=True):
    st.session_state.authenticated = False
    st.session_state.username = None
    st.session_state.current_page = 'login'
    st.rerun()
st.sidebar.markdown("---")

# Main title and description
st.markdown('<div class="main-header">', unsafe_allow_html=True)
st.title("🧠 NeuroPulse")
st.subheader("AI-driven Synthetic Data Generation")
st.markdown('</div>', unsafe_allow_html=True)

# Introduction section
st.markdown("""
### Welcome to NeuroPulse!

NeuroPulse is a user-friendly web application that generates realistic synthetic data using advanced machine learning. 
Perfect for researchers, doctors, and students who need privacy-preserving datasets for testing and development.
""")

# Sidebar for configuration
st.sidebar.header("⚙️ Configuration")

# File upload section
st.sidebar.markdown("### 📁 Upload Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Choose a CSV file",
    type=['csv'],
    help="Upload your dataset in CSV format. The file should contain at least 2 columns."
)

# Number of rows input
st.sidebar.markdown("### 🔢 Synthetic Data Size")
num_rows = st.sidebar.number_input(
    "Number of rows to generate",
    min_value=10,
    max_value=10000,
    value=100,
    step=10,
    help="Select how many synthetic rows you want to generate"
)

# Advanced settings
with st.sidebar.expander("🔧 Advanced Settings"):
    show_progress = st.checkbox("Show training progress", value=True)
    download_format = st.selectbox("Download format", ["CSV", "Excel"])
    random_seed = st.number_input("Random Seed (for reproducibility)", min_value=0, max_value=9999, value=42, step=1)
    
    st.markdown("### 🎯 Custom Constraints")
    enable_constraints = st.checkbox("Enable Data Constraints", value=False)
    
    if enable_constraints:
        st.markdown("*Set min/max limits for numerical columns*")

# Demo datasets section
st.sidebar.markdown("---")
st.sidebar.markdown("### 📁 Demo Datasets")
demo_option = st.sidebar.selectbox(
    "Choose a demo dataset:",
    ["None (Upload your own)", "🏥 Healthcare - Patients", "💰 Banking - Transactions", "🛒 E-commerce - Customers", "👔 HR - Employees", "📊 Sales - Products"]
)

# Handle demo dataset selection
if demo_option != "None (Upload your own)" and uploaded_file is None:
    # Create demo data based on selection
    if demo_option == "🏥 Healthcare - Patients":
        demo_data = pd.DataFrame({
            'PatientID': range(1, 101),
            'Age': np.random.randint(18, 85, 100),
            'Gender': np.random.choice(['Male', 'Female'], 100),
            'BloodPressure': np.random.randint(90, 180, 100),
            'HeartRate': np.random.randint(60, 100, 100),
            'Diagnosis': np.random.choice(['Healthy', 'Diabetes', 'Hypertension', 'Normal'], 100),
            'TreatmentCost': np.random.randint(100, 5000, 100)
        })
    elif demo_option == "💰 Banking - Transactions":
        demo_data = pd.DataFrame({
            'TransactionID': range(1, 101),
            'CustomerID': np.random.randint(1000, 9999, 100),
            'Amount': np.random.randint(10, 10000, 100),
            'TransactionType': np.random.choice(['Credit', 'Debit', 'Transfer'], 100),
            'Merchant': np.random.choice(['Amazon', 'Walmart', 'Target', 'Starbucks', 'Uber'], 100),
            'Fraud': np.random.choice([0, 1], 100, p=[0.95, 0.05]),
            'AccountBalance': np.random.randint(100, 50000, 100)
        })
    elif demo_option == "🛒 E-commerce - Customers":
        demo_data = pd.DataFrame({
            'CustomerID': range(1, 101),
            'Age': np.random.randint(18, 70, 100),
            'Gender': np.random.choice(['Male', 'Female'], 100),
            'PurchaseAmount': np.random.randint(20, 500, 100),
            'ProductCategory': np.random.choice(['Electronics', 'Clothing', 'Home', 'Sports', 'Books'], 100),
            'Satisfaction': np.random.randint(1, 6, 100),
            'Membership': np.random.choice(['Gold', 'Silver', 'Bronze', 'None'], 100)
        })
    elif demo_option == "👔 HR - Employees":
        demo_data = pd.DataFrame({
            'EmployeeID': range(1, 101),
            'Age': np.random.randint(22, 65, 100),
            'Department': np.random.choice(['IT', 'Sales', 'HR', 'Finance', 'Marketing'], 100),
            'Salary': np.random.randint(30000, 150000, 100),
            'Experience': np.random.randint(0, 30, 100),
            'Performance': np.random.choice(['Excellent', 'Good', 'Average', 'Poor'], 100),
            'Promotion': np.random.choice([0, 1], 100, p=[0.8, 0.2])
        })
    elif demo_option == "📊 Sales - Products":
        demo_data = pd.DataFrame({
            'ProductID': range(1, 101),
            'ProductName': [f'Product_{i}' for i in range(1, 101)],
            'Category': np.random.choice(['A', 'B', 'C', 'D'], 100),
            'Price': np.random.randint(10, 1000, 100),
            'UnitsSold': np.random.randint(1, 500, 100),
            'Revenue': np.random.randint(100, 100000, 100),
            'Rating': np.random.uniform(1, 5, 100).round(1)
        })
    
    # Save demo data to a temporary CSV
    demo_data.to_csv('temp_demo.csv', index=False)
    uploaded_file = open('temp_demo.csv', 'rb')
    st.sidebar.success(f"✅ Loaded {demo_option}")

# Main content area
if uploaded_file is not None:
    # Display file information
    st.markdown('<div class="feature-box">', unsafe_allow_html=True)
    st.subheader("📊 Dataset Information")
    
    try:
        # Read and display basic info about the uploaded file
        sample_data = pd.read_csv(uploaded_file)
        st.write(f"**File name:** {uploaded_file.name}")
        st.write(f"**Dataset shape:** {sample_data.shape[0]} rows × {sample_data.shape[1]} columns")
        st.write(f"**Column names:** {', '.join(sample_data.columns.tolist())}")
        
        # Show first few rows
        st.write("**Preview of original data:**")
        st.dataframe(sample_data.head())
        
    except Exception as e:
        st.error(f"Error reading file: {str(e)}")
        st.stop()
    
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Generation button
    st.markdown("### 🚀 Generate Synthetic Data")
    
    if st.button("Generate Synthetic Data", type="primary", use_container_width=True):
        # Reset file pointer
        uploaded_file.seek(0)
        
        # Show progress
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        try:
            status_text.text("🔄 Initializing synthetic data generation...")
            progress_bar.progress(10)
            
            # Generate synthetic data
            status_text.text("🧠 Training Gaussian Mixture Model on your data...")
            progress_bar.progress(30)
            
            synthetic_data = generate_synthetic_data(uploaded_file, num_rows)
            
            status_text.text("✅ Synthetic data generation completed!")
            progress_bar.progress(100)
            
            # Clear progress indicators after a short delay
            time.sleep(2)
            progress_bar.empty()
            status_text.empty()
            
            # Display success message
            st.markdown('<div class="success-message">', unsafe_allow_html=True)
            st.success("🎉 Synthetic data generated successfully!")
            st.markdown('</div>', unsafe_allow_html=True)
            
            # Display synthetic data
            st.subheader("📈 Generated Synthetic Data")
            st.dataframe(synthetic_data)
            
            # 🔒 PRIVACY RISK SCORE
            st.markdown("---")
            st.subheader("🔒 Privacy Risk Analysis")
            
            privacy_score, risk_details = calculate_privacy_score(sample_data, synthetic_data)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                if privacy_score >= 80:
                    st.success(f"### 🟢 Score: {privacy_score}/100\n**Excellent Privacy**")
                elif privacy_score >= 60:
                    st.warning(f"### 🟡 Score: {privacy_score}/100\n**Good Privacy**")
                else:
                    st.error(f"### 🔴 Score: {privacy_score}/100\n**Needs Improvement**")
            
            with col2:
                st.metric("Records at Risk", risk_details['high_risk_count'])
            with col3:
                st.metric("Avg Similarity", f"{risk_details['avg_similarity']:.1%}")
            
            # 📊 DATA QUALITY REPORT CARD
            st.markdown("---")
            st.subheader("🎓 Data Quality Report Card")
            
            report = generate_report_card(sample_data, synthetic_data)
            
            cols = st.columns(4)
            grades = [
                ("📈 Statistical Match", report['statistical_match'], report['statistical_grade']),
                ("🔗 Correlation", report['correlation_preserve'], report['correlation_grade']),
                ("🔒 Privacy Safety", report['privacy_score'], report['privacy_grade']),
                ("⚡ Generation Speed", report['generation_time'], report['speed_grade'])
            ]
            
            for i, (label, value, grade) in enumerate(grades):
                with cols[i]:
                    st.metric(label, f"{grade}\n({value:.0f}%)")
            
            # Overall Grade
            overall = report['overall_grade']
            if overall.startswith('A'):
                st.success(f"### 🎉 Overall Grade: {overall}")
            elif overall.startswith('B'):
                st.info(f"### ✅ Overall Grade: {overall}")
            else:
                st.warning(f"### ⚠️ Overall Grade: {overall}")
            
            # 📊 COMPARISON CHARTS
            st.markdown("---")
            st.subheader("📊 Visual Comparison")
            
            # Get numerical columns for visualization
            numerical_cols = sample_data.select_dtypes(include=[np.number]).columns.tolist()
            
            if len(numerical_cols) > 0:
                # Distribution comparison for first 3 numerical columns
                st.markdown("#### 📈 Distribution Comparison")
                viz_cols = numerical_cols[:3]  # Show first 3
                
                for col in viz_cols:
                    fig = go.Figure()
                    fig.add_trace(go.Histogram(
                        x=sample_data[col], name='Original', 
                        opacity=0.7, nbinsx=30, marker_color='blue'
                    ))
                    fig.add_trace(go.Histogram(
                        x=synthetic_data[col], name='Synthetic', 
                        opacity=0.7, nbinsx=30, marker_color='red'
                    ))
                    fig.update_layout(
                        title=f"{col} Distribution",
                        barmode='overlay',
                        xaxis_title=col,
                        yaxis_title='Count',
                        height=300
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # 📦 BOX PLOTS - Show quartiles and outliers
                st.markdown("#### 📦 Box Plot Comparison (Quartiles & Outliers)")
                for col in viz_cols[:2]:  # Show first 2 columns
                    fig = go.Figure()
                    fig.add_trace(go.Box(
                        y=sample_data[col], name='Original',
                        boxmean='sd', marker_color='blue'
                    ))
                    fig.add_trace(go.Box(
                        y=synthetic_data[col], name='Synthetic',
                        boxmean='sd', marker_color='red'
                    ))
                    fig.update_layout(
                        title=f"{col} - Box Plot Comparison",
                        yaxis_title=col,
                        height=350,
                        showlegend=True
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # 🎻 VIOLIN PLOTS - Show distribution shape
                st.markdown("#### 🎻 Violin Plot (Distribution Shape)")
                for col in viz_cols[:2]:
                    fig = go.Figure()
                    fig.add_trace(go.Violin(
                        y=sample_data[col], name='Original',
                        side='negative', line_color='blue',
                        box_visible=True, meanline_visible=True
                    ))
                    fig.add_trace(go.Violin(
                        y=synthetic_data[col], name='Synthetic',
                        side='positive', line_color='red',
                        box_visible=True, meanline_visible=True
                    ))
                    fig.update_layout(
                        title=f"{col} - Violin Plot (Distribution Shape)",
                        yaxis_title=col,
                        height=350,
                        violingap=0
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # 📊 SCATTER PLOT - Show relationship between 2 columns
                if len(numerical_cols) >= 2:
                    st.markdown("#### 📊 Scatter Plot (Relationship Between Columns)")
                    col_x = numerical_cols[0]
                    col_y = numerical_cols[1]
                    
                    fig = go.Figure()
                    # Sample for better performance (max 200 points)
                    orig_sample = sample_data.sample(min(200, len(sample_data)))
                    synth_sample = synthetic_data.sample(min(200, len(synthetic_data)))
                    
                    fig.add_trace(go.Scatter(
                        x=orig_sample[col_x], y=orig_sample[col_y],
                        mode='markers', name='Original',
                        marker=dict(size=8, color='blue', opacity=0.6)
                    ))
                    fig.add_trace(go.Scatter(
                        x=synth_sample[col_x], y=synth_sample[col_y],
                        mode='markers', name='Synthetic',
                        marker=dict(size=8, color='red', opacity=0.6)
                    ))
                    fig.update_layout(
                        title=f"{col_x} vs {col_y} - Scatter Plot",
                        xaxis_title=col_x,
                        yaxis_title=col_y,
                        height=400
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # 📊 CATEGORICAL DATA - Bar charts
            categorical_cols = sample_data.select_dtypes(include=['object']).columns.tolist()
            if len(categorical_cols) > 0:
                st.markdown("#### 📊 Categorical Data Comparison")
                for col in categorical_cols[:3]:  # Show first 3 categorical columns
                    # Get value counts for both datasets
                    orig_counts = sample_data[col].value_counts().head(10)
                    synth_counts = synthetic_data[col].value_counts().head(10)
                    
                    # Combine categories
                    all_categories = list(set(orig_counts.index) | set(synth_counts.index))
                    
                    fig = go.Figure()
                    fig.add_trace(go.Bar(
                        x=all_categories,
                        y=[orig_counts.get(cat, 0) for cat in all_categories],
                        name='Original', marker_color='blue'
                    ))
                    fig.add_trace(go.Bar(
                        x=all_categories,
                        y=[synth_counts.get(cat, 0) for cat in all_categories],
                        name='Synthetic', marker_color='red'
                    ))
                    fig.update_layout(
                        title=f"{col} - Category Distribution",
                        xaxis_title=col,
                        yaxis_title='Count',
                        barmode='group',
                        height=350
                    )
                    st.plotly_chart(fig, use_container_width=True)
                
                # 🥧 PIE CHARTS - For top categorical column
                if len(categorical_cols) > 0:
                    st.markdown("#### 🥧 Pie Chart Comparison")
                    col = categorical_cols[0]
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        top_categories = sample_data[col].value_counts().head(6)
                        fig = go.Figure(data=[go.Pie(
                            labels=top_categories.index,
                            values=top_categories.values,
                            title=f"Original - {col}",
                            hole=0.3
                        )])
                        fig.update_layout(height=350)
                        st.plotly_chart(fig, use_container_width=True)
                    
                    with col2:
                        top_categories = synthetic_data[col].value_counts().head(6)
                        fig = go.Figure(data=[go.Pie(
                            labels=top_categories.index,
                            values=top_categories.values,
                            title=f"Synthetic - {col}",
                            hole=0.3
                        )])
                        fig.update_layout(height=350)
                        st.plotly_chart(fig, use_container_width=True)
            
            # 🔗 COLUMN RELATIONSHIPS
            st.markdown("---")
            st.subheader("🔗 Column Relationship Analysis")
            
            relationships = detect_relationships(sample_data)
            
            if relationships:
                rel_df = pd.DataFrame(relationships)
                st.dataframe(rel_df)
                
                # Correlation heatmap
                if len(numerical_cols) > 1:
                    st.markdown("#### 🌡️ Correlation Heatmap")
                    
                    # Calculate correlations for both datasets
                    orig_corr = sample_data[numerical_cols].corr()
                    synth_corr = synthetic_data[numerical_cols].corr()
                    
                    # Create side-by-side heatmaps
                    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
                    
                    sns.heatmap(orig_corr, annot=True, fmt='.2f', cmap='coolwarm', 
                               center=0, ax=ax1, cbar=False)
                    ax1.set_title('Original Data')
                    
                    sns.heatmap(synth_corr, annot=True, fmt='.2f', cmap='coolwarm', 
                               center=0, ax=ax2)
                    ax2.set_title('Synthetic Data')
                    
                    plt.tight_layout()
                    st.pyplot(fig)
            else:
                st.info("No strong relationships detected in the data.")
            
            # Download section
            st.markdown("---")
            st.subheader("💾 Download Synthetic Data")
            
            # Prepare download data
            if download_format == "CSV":
                csv_data = synthetic_data.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download as CSV",
                    data=csv_data,
                    file_name="synthetic_data.csv",
                    mime="text/csv",
                    use_container_width=True
                )
            else:
                excel_data = synthetic_data.to_excel(index=False, engine='openpyxl')
                st.download_button(
                    label="📥 Download as Excel",
                    data=excel_data,
                    file_name="synthetic_data.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True
                )
                
        except Exception as e:
            st.markdown('<div class="error-message">', unsafe_allow_html=True)
            st.error(f"❌ Error during synthetic data generation: {str(e)}")
            st.markdown('</div>', unsafe_allow_html=True)
            progress_bar.empty()
            status_text.empty()

else:
    # Instructions when no file is uploaded
    st.markdown('<div class="feature-box">', unsafe_allow_html=True)
    st.info("👆 Please upload a CSV file using the sidebar to get started.")
    st.markdown('</div>', unsafe_allow_html=True)
    
    # Features section
    st.subheader("✨ Key Features")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        **🔒 Privacy Protection**
        - Generates synthetic data without exposing original records
        - Preserves statistical patterns while protecting individual privacy
        """)
    
    with col2:
        st.markdown("""
        **🧠 Advanced ML**
        - Uses Gaussian Mixture Models for realistic data generation
        - Maintains correlations and distributions from original data
        """)
    
    with col3:
        st.markdown("""
        **👥 User-Friendly**
        - No coding required
        - Simple interface for researchers and professionals
        - Instant download in multiple formats
        """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 1rem;'>
    <p>NeuroPulse &copy; 2026 | AI-driven Synthetic Data Generation</p>
    <p>Built with Streamlit, SDV, and CTGAN</p>
</div>
""", unsafe_allow_html=True)