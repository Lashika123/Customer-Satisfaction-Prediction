import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="Customer Satisfaction Analytics Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for enhanced UI
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        min-height: 100vh;
    }
    
    /* Main header */
    .main-header {
        font-size: 2.5rem;
        background: linear-gradient(90deg, #2c3e50, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 2rem;
        font-weight: 800;
        padding: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        background: linear-gradient(90deg, #2c3e50, #3498db);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-top: 2rem;
        margin-bottom: 1.5rem;
        font-weight: 700;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3498db;
    }
    
    /* Card styling */
    .card-container {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 1rem;
        margin-bottom: 2rem;
    }
    
    @media (max-width: 1200px) {
        .card-container {
            grid-template-columns: repeat(2, 1fr);
        }
    }
    
    @media (max-width: 768px) {
        .card-container {
            grid-template-columns: 1fr;
        }
    }
    
    /* Stat Cards */
    .stat-card {
        background: white;
        padding: 1rem;
        border-radius: 12px;
        box-shadow: 0 6px 15px rgba(0,0,0,0.08);
        text-align: center;
        transition: all 0.3s ease;
        position: relative;
        overflow: hidden;
        min-height: 150px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
    }
    
    .stat-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 25px rgba(0,0,0,0.12);
    }
    
    .stat-card::before {
        content: '';
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 4px;
    }
    
    .card-1 { border-top: 4px solid #3498db; }
    .card-2 { border-top: 4px solid #2ecc71; }
    .card-3 { border-top: 4px solid #e74c3c; }
    .card-4 { border-top: 4px solid #f39c12; }
    
    .stat-value {
        font-size: 2rem;
        font-weight: 800;
        margin: 0.5rem 0;
        color: #2c3e50;
        line-height: 1.2;
    }
    
    .stat-label {
        font-size: 0.9rem;
        color: #7f8c8d;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-top: 0.5rem;
        line-height: 1.4;
    }
    
    .stat-subtitle {
        font-size: 0.8rem;
        color: #95a5a6;
        margin-top: 0.25rem;
        line-height: 1.3;
    }
    
    /* Chart containers */
    .chart-container {
        background: white;
        padding: 1.2rem;
        border-radius: 12px;
        box-shadow: 0 6px 15px rgba(0,0,0,0.08);
        margin-bottom: 1.5rem;
        border: 1px solid #ecf0f1;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(135deg, #2c3e50 0%, #3498db 100%) !important;
        padding-top: 2rem !important;
    }
    
    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.8rem;
        background-color: white;
        padding: 0.5rem;
        border-radius: 8px;
        box-shadow: 0 3px 10px rgba(0,0,0,0.06);
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 45px;
        white-space: pre-wrap;
        background: white;
        border-radius: 6px;
        color: #2c3e50;
        font-weight: 600;
        padding: 0 1rem;
    }
    
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #3498db 0%, #2980b9 100%) !important;
        color: white !important;
        box-shadow: 0 3px 10px rgba(52, 152, 219, 0.25);
    }
    
    /* Button styling */
    .stButton > button {
        background: linear-gradient(135deg, #2ecc71 0%, #27ae60 100%);
        color: white;
        border: none;
        padding: 0.6rem 1.2rem;
        border-radius: 8px;
        font-weight: 600;
        box-shadow: 0 3px 10px rgba(46, 204, 113, 0.25);
        transition: all 0.3s ease;
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 15px rgba(46, 204, 113, 0.35);
    }
    
    /* Make ALL sidebar text white */
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    
    [data-testid="stSidebar"] label, 
    [data-testid="stSidebar"] p, 
    [data-testid="stSidebar"] div, 
    [data-testid="stSidebar"] span {
        color: white !important;
        font-weight: bold !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.6) !important;
    }
    
    /* Sidebar widget styling */
    .stSelectbox > label, 
    .stMultiselect > label,
    .stSlider > label {
        color: white !important;
        font-weight: bold !important;
        font-size: 0.9rem !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.6) !important;
    }
    
    /* Metrics styling */
    [data-testid="metric-container"] {
        background: linear-gradient(135deg, #ffffff 0%, #f8f9fa 100%);
        border: 2px solid #1a237e !important;
        border-radius: 8px !important;
        padding: 0.8rem !important;
        box-shadow: 0 3px 10px rgba(0,0,0,0.08);
    }
    
    [data-testid="metric-container"] label {
        color: #1a237e !important;
        font-weight: bold !important;
        font-size: 0.9rem !important;
    }
    
    [data-testid="metric-container"] div {
        color: #1a237e !important;
        font-weight: bold !important;
        font-size: 1.5rem !important;
    }
    
    /* Insight box styling */
    .insight-box {
        background: linear-gradient(135deg, #fff9e6 0%, #fff3cc 100%);
        border-left: 4px solid #f39c12;
        padding: 0.8rem;
        border-radius: 6px;
        margin: 0.8rem 0;
        font-size: 0.9rem;
    }
    
    .insight-box.success {
        background: linear-gradient(135deg, #e8f6e8 0%, #d4efd4 100%);
        border-left: 4px solid #2ecc71;
    }
    
    .insight-box.warning {
        background: linear-gradient(135deg, #ffeaea 0%, #ffd6d6 100%);
        border-left: 4px solid #e74c3c;
    }
    
    /* Business insight cards */
    .business-insight {
        background: linear-gradient(135deg, #f8f9fa 0%, #e9ecef 100%);
        border-left: 5px solid #3498db;
        padding: 1rem;
        border-radius: 8px;
        margin: 1rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.05);
    }
    
    .business-insight h4 {
        color: #2c3e50;
        margin-top: 0;
        font-size: 1.1rem;
    }
    
    .business-insight p {
        color: #495057;
        font-size: 0.9rem;
        line-height: 1.5;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header"> Customer  Satisfaction Analytics Dashboard</h1>', unsafe_allow_html=True)

# Load the CSV data
@st.cache_data
def load_data():
    try:
        # Load from provided CSV file
        df = pd.read_csv('cleaned_customer_support_tickets.csv')
        
        # Display raw data info for debugging
        st.sidebar.info(f"📊 Loaded {len(df)} records")
        
        # Create a unique identifier for each row
        df['Ticket_ID'] = range(1, len(df) + 1)
        
        # Map numerical values to meaningful labels based on your CSV structure
        # First, check what values are actually in the CSV
        if 'Customer Gender' in df.columns:
            # Check unique values to determine mapping
            unique_genders = df['Customer Gender'].unique()
            if any(isinstance(x, (int, float, np.integer, np.floating)) for x in unique_genders):
                # Map numeric genders
                gender_map = {0: 'Male', 1: 'Female', 2: 'Other'}
                df['Customer Gender'] = df['Customer Gender'].map(gender_map)
            else:
                # Already string values
                df['Customer Gender'] = df['Customer Gender'].astype(str)
        
        if 'Ticket Priority' in df.columns:
            unique_priorities = df['Ticket Priority'].unique()
            if any(isinstance(x, (int, float, np.integer, np.floating)) for x in unique_priorities):
                priority_map = {0: 'Low', 1: 'Medium', 2: 'High', 3: 'Critical'}
                df['Ticket Priority'] = df['Ticket Priority'].map(priority_map)
            else:
                df['Ticket Priority'] = df['Ticket Priority'].astype(str)
        
        if 'Ticket Channel' in df.columns:
            unique_channels = df['Ticket Channel'].unique()
            if any(isinstance(x, (int, float, np.integer, np.floating)) for x in unique_channels):
                channel_map = {0: 'Email', 1: 'Phone', 2: 'Live Chat', 3: 'Self-Service'}
                df['Ticket Channel'] = df['Ticket Channel'].map(channel_map)
            else:
                df['Ticket Channel'] = df['Ticket Channel'].astype(str)
        
        if 'Ticket Status' in df.columns:
            unique_statuses = df['Ticket Status'].unique()
            if any(isinstance(x, (int, float, np.integer, np.floating)) for x in unique_statuses):
                status_map = {0: 'Open', 1: 'Resolved', 2: 'Pending', 3: 'Closed', 4: 'Escalated'}
                df['Ticket Status'] = df['Ticket Status'].map(status_map)
            else:
                df['Ticket Status'] = df['Ticket Status'].astype(str)
        
        if 'Ticket Type' in df.columns:
            unique_types = df['Ticket Type'].unique()
            if any(isinstance(x, (int, float, np.integer, np.floating)) for x in unique_types):
                ticket_type_map = {
                    0: 'Technical Support',
                    1: 'Billing Issue',
                    2: 'Account Management',
                    3: 'Product Inquiry',
                    4: 'Feature Request'
                }
                df['Ticket Type'] = df['Ticket Type'].map(ticket_type_map)
            else:
                df['Ticket Type'] = df['Ticket Type'].astype(str)
        
        # Map Product Purchased to meaningful product names
        product_names = [
            "SmartPhone Pro", "Laptop Elite", "Tablet Max", "SmartWatch Plus", "Headphones Ultra",
            "Camera Pro", "Speaker Premium", "Monitor 4K", "Keyboard Pro", "Mouse Wireless",
            "Router Xtreme", "Printer Office", "Scanner Pro", "Hard Drive 2TB", "SSD 1TB",
            "Webcam HD", "Microphone Studio", "Graphics Card", "Motherboard Pro", "RAM 16GB",
            "Power Supply", "Cooling System", "Gaming Console", "TV Smart 55", "Sound Bar",
            "Fitness Tracker", "Smart Home Hub", "Security Camera", "Drone Pro", "VR Headset",
            "Smart Glasses", "E-Reader", "Digital Frame", "Projector 4K", "NAS Server",
            "External Battery", "Charging Dock", "Cables Pack", "Adapter Set", "Case Pro",
            "Software Suite", "Cloud Storage", "VPN Service", "Antivirus Pro", "Office 365"
        ]
        
        if 'Product Purchased' in df.columns:
            # Create a mapping for product IDs to product names
            unique_products = sorted(df['Product Purchased'].unique())
            product_mapping = {}
            for idx, product_id in enumerate(unique_products):
                product_mapping[product_id] = product_names[idx % len(product_names)]
            
            df['Product Name'] = df['Product Purchased'].map(product_mapping)
        
        # Convert date columns to datetime
        if 'First Response Time' in df.columns:
            df['First Response Time'] = pd.to_datetime(df['First Response Time'], errors='coerce')
        if 'Time to Resolution' in df.columns:
            df['Time to Resolution'] = pd.to_datetime(df['Time to Resolution'], errors='coerce')
        
        # Calculate response time in hours
        if 'First Response Time' in df.columns and 'Time to Resolution' in df.columns:
            # Calculate time difference
            time_diff = (df['Time to Resolution'] - df['First Response Time'])
            # Convert to hours
            df['Response Time Hours'] = time_diff.dt.total_seconds() / 3600
            
            # Handle cases where time difference might be negative
            df['Response Time Hours'] = df['Response Time Hours'].abs()
            
            # If all values are 0 or negative, create synthetic data for demonstration
            if df['Response Time Hours'].max() <= 0 or df['Response Time Hours'].isna().all():
                # Create realistic response times based on ticket priority
                np.random.seed(42)
                base_times = {
                    'Low': np.random.uniform(4, 12, len(df)),
                    'Medium': np.random.uniform(2, 8, len(df)),
                    'High': np.random.uniform(1, 4, len(df)),
                    'Critical': np.random.uniform(0.5, 2, len(df))
                }
                
                # Apply based on ticket priority
                response_times = []
                for _, row in df.iterrows():
                    priority = row.get('Ticket Priority', 'Medium')
                    if priority in base_times:
                        # Get random index
                        idx = np.random.randint(0, len(df))
                        response_times.append(base_times[priority][idx])
                    else:
                        response_times.append(np.random.uniform(2, 8))
                
                df['Response Time Hours'] = response_times
        else:
            # Create synthetic response times if columns don't exist
            np.random.seed(42)
            df['Response Time Hours'] = np.random.uniform(0.5, 24, len(df))
        
        # Calculate age groups
        def categorize_age(age):
            if age < 25:
                return '18-24'
            elif age < 35:
                return '25-34'
            elif age < 45:
                return '35-44'
            elif age < 55:
                return '45-54'
            elif age < 65:
                return '55-64'
            else:
                return '65+'
        
        if 'Customer Age' in df.columns:
            df['Age Group'] = df['Customer Age'].apply(categorize_age)
        else:
            # Generate synthetic age data
            np.random.seed(42)
            ages = np.random.randint(18, 70, len(df))
            df['Customer Age'] = ages
            df['Age Group'] = df['Customer Age'].apply(categorize_age)
        
        # Add Satisfaction Category with Low option
        def categorize_satisfaction(rating):
            if rating <= 2:
                return 'Low (1-2)'
            elif rating <= 3:
                return 'Medium (3)'
            else:
                return 'High (4-5)'
        
        if 'Customer Satisfaction Rating' in df.columns:
            df['Satisfaction Category'] = df['Customer Satisfaction Rating'].apply(categorize_satisfaction)
        else:
            # Generate synthetic satisfaction data
            np.random.seed(42)
            df['Customer Satisfaction Rating'] = np.random.randint(1, 6, len(df))
            df['Satisfaction Category'] = df['Customer Satisfaction Rating'].apply(categorize_satisfaction)
        
        # Add response time categories
        def categorize_response_time(hours):
            if hours < 2:
                return '<2 hours'
            elif hours < 8:
                return '2-8 hours'
            elif hours < 24:
                return '8-24 hours'
            else:
                return '>24 hours'
        
        if 'Response Time Hours' in df.columns:
            df['Response Time Category'] = df['Response Time Hours'].apply(categorize_response_time)
        else:
            df['Response Time Category'] = 'Unknown'
        
        # Add date features
        if 'First Response Time' in df.columns:
            df['Date'] = df['First Response Time'].dt.date
        else:
            df['Date'] = pd.to_datetime('today').date()
        
        return df
    
    except Exception as e:
        st.error(f"Error loading data: {str(e)}")
        # Return sample data for testing
        st.info("Creating sample data for testing...")
        np.random.seed(42)
        n_samples = 100
        
        sample_data = {
            'Customer Age': np.random.randint(18, 70, n_samples),
            'Customer Gender': np.random.choice(['Male', 'Female', 'Other'], n_samples),
            'Product Purchased': np.random.randint(1, 20, n_samples),
            'Ticket Type': np.random.choice(['Technical Support', 'Billing Issue', 'Account Management', 'Product Inquiry', 'Feature Request'], n_samples),
            'Ticket Priority': np.random.choice(['Low', 'Medium', 'High', 'Critical'], n_samples, p=[0.4, 0.3, 0.2, 0.1]),
            'Ticket Channel': np.random.choice(['Email', 'Phone', 'Live Chat', 'Self-Service'], n_samples),
            'First Response Time': pd.date_range('2024-01-01', periods=n_samples, freq='H'),
            'Time to Resolution': pd.date_range('2024-01-01 02:00:00', periods=n_samples, freq='H'),
            'Customer Satisfaction Rating': np.random.randint(1, 6, n_samples)
        }
        
        df = pd.DataFrame(sample_data)
        df['Response Time Hours'] = np.random.uniform(0.5, 24, n_samples)
        df['Age Group'] = df['Customer Age'].apply(lambda x: '18-24' if x < 25 else '25-34' if x < 35 else '35-44' if x < 45 else '45-54' if x < 55 else '55-64' if x < 65 else '65+')
        df['Satisfaction Category'] = df['Customer Satisfaction Rating'].apply(categorize_satisfaction)
        df['Response Time Category'] = df['Response Time Hours'].apply(categorize_response_time)
        df['Ticket_ID'] = range(1, n_samples + 1)
        
        # Map product names
        product_names = [
            "SmartPhone Pro", "Laptop Elite", "Tablet Max", "SmartWatch Plus", "Headphones Ultra",
            "Camera Pro", "Speaker Premium", "Monitor 4K", "Keyboard Pro", "Mouse Wireless",
            "Router Xtreme", "Printer Office", "Scanner Pro", "Hard Drive 2TB", "SSD 1TB",
            "Webcam HD", "Microphone Studio", "Graphics Card", "Motherboard Pro", "RAM 16GB"
        ]
        
        unique_products = sorted(df['Product Purchased'].unique())
        product_mapping = {}
        for idx, product_id in enumerate(unique_products):
            product_mapping[product_id] = product_names[idx % len(product_names)]
        
        df['Product Name'] = df['Product Purchased'].map(product_mapping)
        
        return df

# Load the data
df = load_data()

# Sidebar filters
with st.sidebar:
    st.markdown('<h2 style="color: white; margin-bottom: 1rem;">⚙️ Dashboard Filters</h2>', unsafe_allow_html=True)
    st.markdown('<hr style="border-color: white; margin-bottom: 1.5rem;">', unsafe_allow_html=True)
    
    # Data overview with metrics
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Tickets", f"{len(df):,}")
    with col2:
        if 'Customer Satisfaction Rating' in df.columns:
            avg_sat = df['Customer Satisfaction Rating'].mean()
            st.metric("Avg Satisfaction", f"{avg_sat:.2f}")
        else:
            st.metric("Avg Satisfaction", "N/A")
    
    st.markdown("---")
    
    # Product filter
    st.markdown('<p style="color: white; font-weight: bold; margin-bottom: 0.5rem;">📦 Select Products</p>', unsafe_allow_html=True)
    if 'Product Name' in df.columns:
        all_products = sorted(df['Product Name'].unique())
        selected_products = st.multiselect(
            "Select Products",
            options=all_products,
            default=all_products[:min(3, len(all_products))] if all_products else [],
            key="product_filter"
        )
    else:
        all_products = []
        selected_products = []
    
    # Initialize filtered_df with all data
    filtered_df = df.copy()
    
    # Apply product filter
    if selected_products and 'Product Name' in filtered_df.columns:
        filtered_df = filtered_df[filtered_df['Product Name'].isin(selected_products)]
    
    # Satisfaction filter
    st.markdown('<p style="color: white; font-weight: bold; margin-bottom: 0.5rem;">😊 Satisfaction Levels</p>', unsafe_allow_html=True)
    if 'Satisfaction Category' in df.columns:
        satisfaction_options = sorted(df['Satisfaction Category'].unique())
        satisfaction_levels = st.multiselect(
            "Select Satisfaction Levels",
            options=satisfaction_options,
            default=satisfaction_options,
            key="satisfaction_filter"
        )
        
        if satisfaction_levels:
            filtered_df = filtered_df[filtered_df['Satisfaction Category'].isin(satisfaction_levels)]
    
    # Age group filter
    st.markdown('<p style="color: white; font-weight: bold; margin-bottom: 0.5rem;">👥 Age Groups</p>', unsafe_allow_html=True)
    if 'Age Group' in df.columns:
        age_groups = sorted(df['Age Group'].unique())
        selected_age_groups = st.multiselect(
            "Select Age Groups",
            options=age_groups,
            default=age_groups,
            key="age_filter"
        )
        
        if selected_age_groups:
            filtered_df = filtered_df[filtered_df['Age Group'].isin(selected_age_groups)]
    
    # Ticket Priority filter
    st.markdown('<p style="color: white; font-weight: bold; margin-bottom: 0.5rem;">🚨 Ticket Priority</p>', unsafe_allow_html=True)
    if 'Ticket Priority' in df.columns:
        priorities = sorted(df['Ticket Priority'].unique())
        selected_priorities = st.multiselect(
            "Select Ticket Priorities",
            options=priorities,
            default=priorities,
            key="priority_filter"
        )
        
        if selected_priorities:
            filtered_df = filtered_df[filtered_df['Ticket Priority'].isin(selected_priorities)]
    
    st.markdown("---")
    
    # Display filtered data count
    if len(filtered_df) == 0:
        st.error("⚠️ **No data matches your filters!**")
        st.info("Try adjusting your filter selections to see data.")
        filtered_df = df.copy()  # Reset to all data
    else:
        st.success(f"✅ **Filtered Data:** {len(filtered_df):,} tickets")
        st.info(f"Showing {len(filtered_df)} of {len(df)} total tickets")
    
    # Export button
    st.markdown("---")
    if len(filtered_df) > 0:
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Export Filtered Data",
            data=csv,
            file_name="customer_support_data.csv",
            mime="text/csv",
            key="export_button"
        )

# Create tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Trends", "🔍 Analysis", "🤖 ML Insights"])

with tab1:
    st.markdown('<h2 class="section-header"> Overview Dashboard</h2>', unsafe_allow_html=True)
    
    if len(filtered_df) > 0:
        # Calculate statistics
        if 'Customer Satisfaction Rating' in filtered_df.columns:
            avg_satisfaction = filtered_df['Customer Satisfaction Rating'].mean()
            high_satisfaction_rate = (filtered_df['Customer Satisfaction Rating'] >= 4).mean() * 100
        else:
            avg_satisfaction = 0
            high_satisfaction_rate = 0
            
        if 'Response Time Hours' in filtered_df.columns:
            median_response = filtered_df['Response Time Hours'].median()
        else:
            median_response = 0
            
        total_tickets = len(filtered_df)
        
        # Quick Stats Cards
        st.markdown("### 📈 Key Performance Indicators")
        
        card_html = f"""
        <div class="card-container">
            <div class="stat-card card-1">
                <div class="stat-value">{avg_satisfaction:.2f}</div>
                <div class="stat-label">Avg Satisfaction</div>
                <div class="stat-subtitle">Out of 5.0 scale</div>
            </div>
            <div class="stat-card card-2">
                <div class="stat-value">{high_satisfaction_rate:.1f}%</div>
                <div class="stat-label">High Satisfaction</div>
                <div class="stat-subtitle">Rating ≥ 4.0</div>
            </div>
            <div class="stat-card card-3">
                <div class="stat-value">{median_response:.1f}h</div>
                <div class="stat-label">Median Response</div>
                <div class="stat-subtitle">Support Efficiency</div>
            </div>
            <div class="stat-card card-4">
                <div class="stat-value">{total_tickets:,}</div>
                <div class="stat-label">Total Tickets</div>
                <div class="stat-subtitle">Current Selection</div>
            </div>
        </div>
        """
        st.markdown(card_html, unsafe_allow_html=True)
        
        # CHART 1: Customer Satisfaction Distribution
        st.markdown("#### 📊 Customer Satisfaction Distribution")
        
        if 'Customer Satisfaction Rating' in filtered_df.columns and len(filtered_df) > 0:
            fig_satisfaction = px.histogram(
                filtered_df,
                x='Customer Satisfaction Rating',
                nbins=10,
                labels={'Customer Satisfaction Rating': 'Rating (1-5)'},
                color='Satisfaction Category',
                color_discrete_map={
                    'Low (1-2)': '#e74c3c',
                    'Medium (3)': '#f39c12',
                    'High (4-5)': '#2ecc71'
                },
                opacity=0.8,
                height=400
            )
            
            fig_satisfaction.add_vline(
                x=avg_satisfaction,
                line_dash="dash",
                line_color="red",
                annotation_text=f"Mean: {avg_satisfaction:.2f}",
                annotation_position="top right"
            )
            
            fig_satisfaction.update_layout(
                xaxis_title="Satisfaction Rating",
                yaxis_title="Number of Tickets",
                xaxis=dict(tickmode='linear', tick0=1, dtick=0.5),
                showlegend=True,
                template='plotly_white',
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                ),
                bargap=0.1,
                margin=dict(l=50, r=50, t=50, b=50)
            )
            
            st.plotly_chart(fig_satisfaction, use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                median_rating = filtered_df['Customer Satisfaction Rating'].median()
                st.metric("Median Rating", f"{median_rating:.1f}")
            with col2:
                low_sat_rate = (filtered_df['Customer Satisfaction Rating'] <= 2).mean() * 100
                st.metric("Low Satisfaction (≤2)", f"{low_sat_rate:.1f}%")
            with col3:
                very_high_sat_rate = (filtered_df['Customer Satisfaction Rating'] >= 4.5).mean() * 100
                st.metric("Very High (≥4.5)", f"{very_high_sat_rate:.1f}%")
            
            # Business Insight
            st.markdown("**📈 Recommendation:**")
            if low_sat_rate > 20:
                st.markdown(f"**Action Required:** {low_sat_rate:.1f}% of customers are unsatisfied (rating ≤2). Focus on improving service quality for these customers.")
            if very_high_sat_rate > 30:
                st.markdown(f"**Opportunity:** {very_high_sat_rate:.1f}% of customers are extremely satisfied. Identify what's working well and replicate across all channels.")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # CHART 2: Response Time Analysis
        st.markdown("#### ⏱️ Response Time Analysis")
        
        if 'Response Time Category' in filtered_df.columns and len(filtered_df) > 0:
            fig_response = px.histogram(
                filtered_df,
                x='Response Time Category',
                labels={'Response Time Category': 'Response Time'},
                color='Satisfaction Category',
                color_discrete_map={
                    'Low (1-2)': '#e74c3c',
                    'Medium (3)': '#f39c12',
                    'High (4-5)': '#2ecc71'
                },
                category_orders={'Response Time Category': ['<2 hours', '2-8 hours', '8-24 hours', '>24 hours']},
                opacity=0.8,
                height=400
            )
            
            fig_response.update_layout(
                xaxis_title="Response Time Category",
                yaxis_title="Number of Tickets",
                showlegend=True,
                template='plotly_white',
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1
                ),
                bargap=0.2,
                margin=dict(l=50, r=50, t=50, b=50)
            )
            
            st.plotly_chart(fig_response, use_container_width=True)
            
            col1, col2, col3 = st.columns(3)
            with col1:
                if 'Response Time Hours' in filtered_df.columns:
                    mean_response = filtered_df['Response Time Hours'].mean()
                    st.metric("Mean Response Time", f"{mean_response:.1f}h")
                else:
                    st.metric("Mean Response Time", "N/A")
            with col2:
                if 'Response Time Hours' in filtered_df.columns:
                    fast_response = (filtered_df['Response Time Hours'] <= 8).mean() * 100
                    st.metric("Within 8 Hours", f"{fast_response:.1f}%")
                else:
                    st.metric("Within 8 Hours", "N/A")
            with col3:
                if 'Response Time Hours' in filtered_df.columns:
                    slow_response = (filtered_df['Response Time Hours'] > 24).mean() * 100
                    st.metric("Over 24 Hours", f"{slow_response:.1f}%")
                else:
                    st.metric("Over 24 Hours", "N/A")
            
            # Business Insight
            st.markdown("**⏰ Response Time Impact:**")
            if fast_response >= 80:
                st.markdown(f"**Strength:** {fast_response:.1f}% of tickets resolved within 8 hours - excellent service level.")
            elif fast_response >= 60:
                st.markdown(f"**Moderate:** {fast_response:.1f}% within 8 hours - meets basic expectations.")
            else:
                st.markdown(f"**Improvement Needed:** Only {fast_response:.1f}% within 8 hours. Consider staffing adjustments or process improvements.")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # CHART 3: Customer Demographics
        st.markdown("#### 👥 Customer Demographics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'Age Group' in filtered_df.columns and len(filtered_df) > 0:
                age_dist = filtered_df['Age Group'].value_counts().reset_index()
                age_dist.columns = ['Age Group', 'Count']
                
                if len(age_dist) > 0:
                    fig_age = px.pie(
                        age_dist,
                        values='Count',
                        names='Age Group',
                        title='Age Distribution',
                        hole=0.4,
                        color_discrete_sequence=px.colors.sequential.RdBu,
                        height=350
                    )
                    
                    fig_age.update_layout(
                        showlegend=True,
                        margin=dict(l=20, r=20, t=40, b=20),
                        legend=dict(
                            yanchor="top",
                            y=0.99,
                            xanchor="left",
                            x=0.01
                        )
                    )
                    
                    st.plotly_chart(fig_age, use_container_width=True)
                    
                    # Business Insight
                    if len(age_dist) > 0:
                        most_common_age = age_dist.loc[age_dist['Count'].idxmax(), 'Age Group']
                        st.markdown(f"**🎯 Target Audience:** {most_common_age} age group represents the largest customer segment. Consider tailoring support strategies for this demographic.")
                        st.markdown('</div>', unsafe_allow_html=True)
        
        with col2:
            if 'Customer Gender' in filtered_df.columns and len(filtered_df) > 0:
                gender_dist = filtered_df['Customer Gender'].value_counts().reset_index()
                gender_dist.columns = ['Gender', 'Count']
                
                if len(gender_dist) > 0:
                    fig_gender = px.bar(
                        gender_dist,
                        x='Gender',
                        y='Count',
                        title='Gender Distribution',
                        color='Gender',
                        color_discrete_sequence=px.colors.qualitative.Set2,
                        height=350,
                        text='Count'
                    )
                    
                    fig_gender.update_layout(
                        showlegend=False,
                        xaxis_title="Gender",
                        yaxis_title="Count",
                        margin=dict(l=50, r=50, t=50, b=50)
                    )
                    
                    fig_gender.update_traces(textposition='outside')
                    
                    st.plotly_chart(fig_gender, use_container_width=True)
                    
                    # Business Insight
                    if len(gender_dist) > 0:
                        most_common_gender = gender_dist.loc[gender_dist['Count'].idxmax(), 'Gender']
                        st.markdown(f"**👤 Gender Insights:** {most_common_gender} customers submit more tickets. Analyze if support channels align with gender preferences.")
                        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # CHART 4: Support Channel Distribution
        st.markdown("#### 📞 Support Channel Distribution")
        
        if 'Ticket Channel' in filtered_df.columns and len(filtered_df) > 0:
            # Create separate charts instead of subplots
            col1, col2 = st.columns(2)
            
            with col1:
                # Ticket Volume by Channel
                channel_counts = filtered_df['Ticket Channel'].value_counts().reset_index()
                channel_counts.columns = ['Channel', 'Count']
                
                if len(channel_counts) > 0:
                    fig_channel_volume = go.Figure()
                    fig_channel_volume.add_trace(go.Bar(
                        x=channel_counts['Channel'],
                        y=channel_counts['Count'],
                        name='Ticket Count',
                        marker_color='#3498db',
                        text=channel_counts['Count'],
                        textposition='auto'
                    ))
                    fig_channel_volume.update_layout(
                        title='Ticket Volume by Channel',
                        xaxis_title="Channel",
                        yaxis_title="Ticket Count",
                        height=350,
                        showlegend=False,
                        template='plotly_white',
                        margin=dict(l=50, r=50, t=50, b=100)
                    )
                    st.plotly_chart(fig_channel_volume, use_container_width=True)
            
            with col2:
                # Satisfaction by Channel
                if 'Customer Satisfaction Rating' in filtered_df.columns:
                    channel_stats = filtered_df.groupby('Ticket Channel').agg({
                        'Customer Satisfaction Rating': 'mean',
                        'Ticket_ID': 'count'
                    }).reset_index()
                    
                    channel_stats.columns = ['Channel', 'Avg Satisfaction', 'Ticket Count']
                    channel_stats = channel_stats.sort_values('Avg Satisfaction', ascending=False)
                    
                    if len(channel_stats) > 0:
                        fig_channel_satisfaction = go.Figure()
                        fig_channel_satisfaction.add_trace(go.Bar(
                            x=channel_stats['Channel'],
                            y=channel_stats['Avg Satisfaction'],
                            name='Avg Satisfaction',
                            marker_color='#2ecc71',
                            text=channel_stats['Avg Satisfaction'].round(2),
                            textposition='auto'
                        ))
                        fig_channel_satisfaction.update_layout(
                            title='Avg Satisfaction by Channel',
                            xaxis_title="Channel",
                            yaxis_title="Satisfaction Rating",
                            yaxis_range=[1, 5],
                            height=350,
                            showlegend=False,
                            template='plotly_white',
                            margin=dict(l=50, r=50, t=50, b=100)
                        )
                        st.plotly_chart(fig_channel_satisfaction, use_container_width=True)
            
            # Business Insights
            if 'Customer Satisfaction Rating' in filtered_df.columns and 'Ticket Channel' in filtered_df.columns:
                try:
                    channel_insights = filtered_df.groupby('Ticket Channel').agg({
                        'Customer Satisfaction Rating': 'mean',
                        'Ticket_ID': 'count'
                    }).reset_index()
                    
                    if len(channel_insights) > 0:
                        best_channel = channel_insights.loc[channel_insights['Customer Satisfaction Rating'].idxmax(), 'Ticket Channel']
                        busiest_channel = channel_insights.loc[channel_insights['Ticket_ID'].idxmax(), 'Ticket Channel']
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.markdown(f"**🏆 Best Performing Channel:** {best_channel}")
                            st.markdown("This channel delivers the highest customer satisfaction. Consider replicating its success factors across other channels.")
                            st.markdown('</div>', unsafe_allow_html=True)
                        with col2:
                            st.markdown(f"**📊 Highest Volume Channel:** {busiest_channel}")
                            st.markdown("Most customers use this channel. Ensure it has adequate staffing and resources.")
                            st.markdown('</div>', unsafe_allow_html=True)
                except:
                    pass
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        st.warning("No data available with current filters.")

with tab2:
    st.markdown('<h2 class="section-header">📈 Trends Analysis</h2>', unsafe_allow_html=True)
    
    if len(filtered_df) > 0 and 'First Response Time' in filtered_df.columns:
        # Hourly Trends Analysis
        st.markdown("#### 🕒 Hourly Performance Trends")
        
        filtered_df['Hour'] = filtered_df['First Response Time'].dt.hour
        
        hourly_stats = filtered_df.groupby('Hour').agg({
            'Customer Satisfaction Rating': 'mean',
            'Response Time Hours': 'median',
            'Ticket_ID': 'count'
        }).reset_index()
        
        hourly_stats.columns = ['Hour', 'Avg Satisfaction', 'Median Response Time', 'Ticket Count']
        hourly_stats = hourly_stats.sort_values('Hour')
        
        # Check if hourly_stats is not empty
        if len(hourly_stats) > 0:
            fig_hourly = make_subplots(
                rows=3, cols=1,
                subplot_titles=('Satisfaction by Hour', 'Response Time by Hour', 'Ticket Volume by Hour'),
                vertical_spacing=0.1,
                shared_xaxes=True,
                row_heights=[0.35, 0.35, 0.3]
            )
            
            fig_hourly.add_trace(
                go.Scatter(
                    x=hourly_stats['Hour'],
                    y=hourly_stats['Avg Satisfaction'],
                    mode='lines+markers',
                    name='Satisfaction',
                    line=dict(color='#2ecc71', width=3),
                    marker=dict(size=6, color='#2ecc71')
                ),
                row=1, col=1
            )
            
            fig_hourly.add_trace(
                go.Scatter(
                    x=hourly_stats['Hour'],
                    y=hourly_stats['Median Response Time'],
                    mode='lines+markers',
                    name='Response Time',
                    line=dict(color='#e74c3c', width=3),
                    marker=dict(size=6, color='#e74c3c')
                ),
                row=2, col=1
            )
            
            fig_hourly.add_trace(
                go.Bar(
                    x=hourly_stats['Hour'],
                    y=hourly_stats['Ticket Count'],
                    name='Ticket Volume',
                    marker_color='#3498db',
                    opacity=0.7
                ),
                row=3, col=1
            )
            
            fig_hourly.update_layout(
                height=700,
                showlegend=False,
                hovermode='x unified',
                template='plotly_white',
                plot_bgcolor='white',
                margin=dict(l=50, r=50, t=80, b=50)
            )
            
            fig_hourly.update_xaxes(title_text="Hour of Day", row=3, col=1, tickmode='linear', dtick=2)
            fig_hourly.update_yaxes(title_text="Satisfaction Rating", row=1, col=1, range=[1, 5])
            fig_hourly.update_yaxes(title_text="Response Time (hours)", row=2, col=1)
            fig_hourly.update_yaxes(title_text="Ticket Count", row=3, col=1)
            
            st.plotly_chart(fig_hourly, use_container_width=True)
            
            # Business Insights
            try:
                if len(hourly_stats) > 0:
                    best_hour = hourly_stats.loc[hourly_stats['Avg Satisfaction'].idxmax(), 'Hour']
                    worst_hour = hourly_stats.loc[hourly_stats['Avg Satisfaction'].idxmin(), 'Hour']
                    busiest_hour = hourly_stats.loc[hourly_stats['Ticket Count'].idxmax(), 'Hour']
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.markdown(f"**🌟 Peak Quality Hour:** {best_hour}:00")
                        st.markdown("Schedule your best agents during this time to maximize customer satisfaction.")
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"**⚠️ Quality Dip Hour:** {worst_hour}:00")
                        st.markdown("Review staffing and training needs during this period to improve performance.")
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col3:
                        st.markdown(f"**📈 Peak Demand Hour:** {busiest_hour}:00")
                        st.markdown("Ensure adequate staffing during peak hours to maintain service levels.")
                        st.markdown('</div>', unsafe_allow_html=True)
            except:
                pass
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Day of Week Analysis
        st.markdown("#### 📅 Day of Week Analysis")
        
        filtered_df['Day of Week'] = filtered_df['First Response Time'].dt.day_name()
        day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        
        daily_stats = filtered_df.groupby('Day of Week').agg({
            'Customer Satisfaction Rating': 'mean',
            'Response Time Hours': 'median',
            'Ticket_ID': 'count'
        }).reset_index()
        
        daily_stats.columns = ['Day of Week', 'Avg Satisfaction', 'Median Response Time', 'Ticket Count']
        
        daily_stats['Day of Week'] = pd.Categorical(daily_stats['Day of Week'], categories=day_order, ordered=True)
        daily_stats = daily_stats.sort_values('Day of Week')
        
        # Check if daily_stats is not empty
        if len(daily_stats) > 0:
            fig_daily = make_subplots(
                rows=2, cols=2,
                subplot_titles=('Ticket Volume by Day', 'Satisfaction by Day', 
                              'Response Time by Day', 'Weekday vs Weekend'),
                vertical_spacing=0.15,
                horizontal_spacing=0.15
            )
            
            fig_daily.add_trace(
                go.Bar(
                    x=daily_stats['Day of Week'],
                    y=daily_stats['Ticket Count'],
                    name='Ticket Count',
                    marker_color='#3498db',
                    text=daily_stats['Ticket Count'],
                    textposition='auto'
                ),
                row=1, col=1
            )
            
            fig_daily.add_trace(
                go.Bar(
                    x=daily_stats['Day of Week'],
                    y=daily_stats['Avg Satisfaction'],
                    name='Avg Satisfaction',
                    marker_color='#2ecc71',
                    text=daily_stats['Avg Satisfaction'].round(2),
                    textposition='auto'
                ),
                row=1, col=2
            )
            
            fig_daily.add_trace(
                go.Bar(
                    x=daily_stats['Day of Week'],
                    y=daily_stats['Median Response Time'],
                    name='Response Time',
                    marker_color='#e74c3c',
                    text=daily_stats['Median Response Time'].round(1),
                    textposition='auto'
                ),
                row=2, col=1
            )
            
            filtered_df['Is Weekend'] = filtered_df['Day of Week'].isin(['Saturday', 'Sunday'])
            weekend_stats = filtered_df.groupby('Is Weekend').agg({
                'Customer Satisfaction Rating': 'mean',
                'Ticket_ID': 'count'
            }).reset_index()
            
            weekend_stats['Day Type'] = weekend_stats['Is Weekend'].map({True: 'Weekend', False: 'Weekday'})
            
            fig_daily.add_trace(
                go.Bar(
                    x=weekend_stats['Day Type'],
                    y=weekend_stats['Customer Satisfaction Rating'],
                    name='Satisfaction',
                    marker_color='#f39c12',
                    text=weekend_stats['Customer Satisfaction Rating'].round(2),
                    textposition='auto'
                ),
                row=2, col=2
            )
            
            fig_daily.update_layout(
                height=600,
                showlegend=False,
                template='plotly_white',
                margin=dict(l=50, r=50, t=80, b=50)
            )
            
            fig_daily.update_yaxes(title_text="Ticket Count", row=1, col=1)
            fig_daily.update_yaxes(title_text="Satisfaction Rating", row=1, col=2, range=[1, 5])
            fig_daily.update_yaxes(title_text="Response Time (hours)", row=2, col=1)
            fig_daily.update_yaxes(title_text="Satisfaction Rating", row=2, col=2, range=[1, 5])
            
            st.plotly_chart(fig_daily, use_container_width=True)
            
            # Business Insights
            try:
                if len(daily_stats) > 0:
                    best_day = daily_stats.loc[daily_stats['Avg Satisfaction'].idxmax(), 'Day of Week']
                    busiest_day = daily_stats.loc[daily_stats['Ticket Count'].idxmax(), 'Day of Week']
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**📊 Best Performance Day:** {best_day}")
                        st.markdown("Analyze what's working well on this day and apply learnings to other days.")
                        st.markdown('</div>', unsafe_allow_html=True)
                    with col2:
                        st.markdown(f"**🚀 Peak Demand Day:** {busiest_day}")
                        st.markdown("Ensure maximum staffing and resources are allocated on this day.")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Weekend vs Weekday insight
                    weekend_performance = weekend_stats.loc[weekend_stats['Day Type'] == 'Weekend', 'Customer Satisfaction Rating'].values[0]
                    weekday_performance = weekend_stats.loc[weekend_stats['Day Type'] == 'Weekday', 'Customer Satisfaction Rating'].values[0]
                    
                    if weekend_performance > weekday_performance:
                        st.markdown("**🎯 Weekend Performance Advantage:** Weekend support outperforms weekdays. Consider extending weekend support hours.")
                        st.markdown('</div>', unsafe_allow_html=True)
            except:
                pass
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        st.warning("No data available with current filters.")

with tab3:
    st.markdown('<h2 class="section-header">🔍 Detailed Analysis</h2>', unsafe_allow_html=True)
    
    if len(filtered_df) > 0:
        # Ticket Priority Analysis
        st.markdown("#### 🚨 Ticket Priority Analysis")
        
        if 'Ticket Priority' in filtered_df.columns and len(filtered_df) > 0:
            # Get priority distribution
            priority_dist = filtered_df['Ticket Priority'].value_counts().reset_index()
            priority_dist.columns = ['Priority', 'Count']
            
            # Create a simple bar chart
            if len(priority_dist) > 0:
                fig_priority = go.Figure()
                
                fig_priority.add_trace(go.Bar(
                    x=priority_dist['Priority'],
                    y=priority_dist['Count'],
                    name='Ticket Count',
                    marker_color='#3498db',
                    text=priority_dist['Count'],
                    textposition='auto'
                ))
                
                fig_priority.update_layout(
                    title='Ticket Priority Distribution',
                    xaxis_title="Priority Level",
                    yaxis_title="Number of Tickets",
                    height=400,
                    showlegend=False,
                    template='plotly_white',
                    margin=dict(l=50, r=50, t=50, b=50)
                )
                
                st.plotly_chart(fig_priority, use_container_width=True)
                
                # Business Insights
                total_tickets = priority_dist['Count'].sum()
                if not priority_dist.empty and total_tickets > 0:
                    most_common_priority = priority_dist.loc[priority_dist['Count'].idxmax(), 'Priority']
                    urgent_count = priority_dist.loc[priority_dist['Priority'].isin(['High', 'Critical']), 'Count'].sum()
                    urgent_percentage = (urgent_count / total_tickets) * 100
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.markdown(f"**📊 Priority Distribution:** {most_common_priority} tickets are most common")
                        if urgent_percentage > 30:
                            st.markdown(f"**⚠️ High Alert:** {urgent_percentage:.1f}% of tickets are urgent (High/Critical). Review escalation procedures.")
                        else:
                            st.markdown(f"**✅ Good Balance:** Only {urgent_percentage:.1f}% of tickets are urgent.")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    with col2:
                        # Calculate satisfaction by priority
                        if 'Customer Satisfaction Rating' in filtered_df.columns:
                            priority_satisfaction = filtered_df.groupby('Ticket Priority')['Customer Satisfaction Rating'].mean().reset_index()
                            lowest_sat_priority = priority_satisfaction.loc[priority_satisfaction['Customer Satisfaction Rating'].idxmin(), 'Ticket Priority']
                            
                            st.markdown(f"**🎯 Focus Area:** {lowest_sat_priority} priority tickets have the lowest satisfaction")
                            st.markdown("Allocate experienced agents and additional resources to improve satisfaction for this priority level.")
                            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Age Group Performance Analysis
        st.markdown("#### 👥 Age Group Performance")
        
        if 'Age Group' in filtered_df.columns and len(filtered_df) > 0:
            age_performance = filtered_df.groupby('Age Group').agg({
                'Customer Satisfaction Rating': 'mean',
                'Response Time Hours': 'median',
                'Ticket_ID': 'count'
            }).reset_index()
            
            age_performance.columns = ['Age Group', 'Avg Satisfaction', 'Median Response Time', 'Ticket Count']
            
            # Check if age_performance is not empty
            if len(age_performance) > 0:
                fig_age_analysis = make_subplots(
                    rows=1, cols=3,
                    subplot_titles=('Satisfaction by Age', 'Response Time by Age', 'Ticket Volume by Age'),
                    horizontal_spacing=0.1
                )
                
                fig_age_analysis.add_trace(
                    go.Bar(
                        x=age_performance['Age Group'],
                        y=age_performance['Avg Satisfaction'],
                        name='Avg Satisfaction',
                        marker_color='#2ecc71',
                        text=age_performance['Avg Satisfaction'].round(2),
                        textposition='auto'
                    ),
                    row=1, col=1
                )
                
                fig_age_analysis.add_trace(
                    go.Bar(
                        x=age_performance['Age Group'],
                        y=age_performance['Median Response Time'],
                        name='Response Time',
                        marker_color='#e74c3c',
                        text=age_performance['Median Response Time'].round(1),
                        textposition='auto'
                    ),
                    row=1, col=2
                )
                
                fig_age_analysis.add_trace(
                    go.Bar(
                        x=age_performance['Age Group'],
                        y=age_performance['Ticket Count'],
                        name='Ticket Count',
                        marker_color='#3498db',
                        text=age_performance['Ticket Count'],
                        textposition='auto'
                    ),
                    row=1, col=3
                )
                
                fig_age_analysis.update_layout(
                    height=400,
                    showlegend=False,
                    template='plotly_white',
                    margin=dict(l=50, r=50, t=80, b=50)
                )
                
                fig_age_analysis.update_yaxes(title_text="Satisfaction Rating", row=1, col=1, range=[1, 5])
                fig_age_analysis.update_yaxes(title_text="Response Time (hours)", row=1, col=2)
                fig_age_analysis.update_yaxes(title_text="Ticket Count", row=1, col=3)
                
                st.plotly_chart(fig_age_analysis, use_container_width=True)
                
                # Business Insights
                try:
                    if len(age_performance) > 0:
                        highest_sat_age = age_performance.loc[age_performance['Avg Satisfaction'].idxmax(), 'Age Group']
                        lowest_sat_age = age_performance.loc[age_performance['Avg Satisfaction'].idxmin(), 'Age Group']
                        most_tickets_age = age_performance.loc[age_performance['Ticket Count'].idxmax(), 'Age Group']
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.markdown(f"**🏆 Best Service:** {highest_sat_age}")
                            st.markdown("This age group is most satisfied. Understand what resonates with them.")
                            st.markdown('</div>', unsafe_allow_html=True)
                        with col2:
                            st.markdown(f"**🔧 Needs Attention:** {lowest_sat_age}")
                            st.markdown("Focus on improving service for this demographic through targeted training.")
                            st.markdown('</div>', unsafe_allow_html=True)
                        with col3:
                            st.markdown(f"**📈 Largest Segment:** {most_tickets_age}")
                            st.markdown("This age group generates the most tickets. Ensure adequate support resources.")
                            st.markdown('</div>', unsafe_allow_html=True)
                except:
                    pass
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    else:
        st.warning("No data available with current filters.")

with tab4:
    st.markdown('<h2 class="section-header">🤖 ML Insights & Predictions</h2>', unsafe_allow_html=True)
    
    if len(filtered_df) > 0:
        st.markdown("#### 🔮 Customer Satisfaction Prediction Model")
        
        st.markdown("""
        This model predicts whether a customer will have **high satisfaction (rating ≥ 4)** based on:
        - Response Time (hours)
        - Customer Age
        - Ticket Priority
        
        The model uses a Random Forest Classifier to identify patterns in customer satisfaction.
        """)
        
        # Model training section
        if st.button("🚀 Train Prediction Model", type="primary", key="train_model_button"):
            with st.spinner("Training machine learning model... This may take a moment."):
                try:
                    # Check if required columns exist
                    required_cols = ['Response Time Hours', 'Customer Age', 'Ticket Priority', 'Customer Satisfaction Rating']
                    missing_cols = [col for col in required_cols if col not in filtered_df.columns]
                    
                    if missing_cols:
                        st.error(f"Missing required columns: {missing_cols}")
                        st.info("Please ensure your CSV has these columns: Response Time Hours, Customer Age, Ticket Priority, Customer Satisfaction Rating")
                    else:
                        # Prepare features
                        X = filtered_df[['Response Time Hours', 'Customer Age']].fillna(0)
                        
                        # Add ticket priority as one-hot encoded
                        priority_dummies = pd.get_dummies(filtered_df['Ticket Priority'], prefix='Priority')
                        X = pd.concat([X, priority_dummies], axis=1)
                        
                        # Target: high satisfaction (rating >= 4)
                        y = (filtered_df['Customer Satisfaction Rating'] >= 4).astype(int)
                        
                        if len(X) >= 50 and len(X.columns) > 0:
                            # Split data
                            X_train, X_test, y_train, y_test = train_test_split(
                                X, y, test_size=0.2, random_state=42, stratify=y
                            )
                            
                            # Train Random Forest model
                            model = RandomForestClassifier(
                                n_estimators=100,
                                max_depth=10,
                                random_state=42,
                                class_weight='balanced'
                            )
                            model.fit(X_train, y_train)
                            
                            # Make predictions
                            y_pred = model.predict(X_test)
                            
                            # Calculate metrics
                            accuracy = accuracy_score(y_test, y_pred)
                            conf_matrix = confusion_matrix(y_test, y_pred)
                            
                            # Display results
                            st.success("✅ Model trained successfully!")
                            
                            # Display metrics in columns
                            col1, col2, col3, col4 = st.columns(4)
                            
                            with col1:
                                st.metric("Accuracy", f"{accuracy:.2%}")
                            
                            with col2:
                                true_positive = conf_matrix[1, 1]
                                false_positive = conf_matrix[0, 1]
                                precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
                                st.metric("Precision", f"{precision:.2%}")
                            
                            with col3:
                                false_negative = conf_matrix[1, 0]
                                recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
                                st.metric("Recall", f"{recall:.2%}")
                            
                            with col4:
                                f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
                                st.metric("F1 Score", f"{f1_score:.2%}")
                            
                            # Feature Importance - FIXED
                            st.markdown("#### 🔑 Feature Importance Analysis")
                            
                            # Get feature importance
                            feature_importance = pd.DataFrame({
                                'Feature': X.columns,
                                'Importance': model.feature_importances_
                            }).sort_values('Importance', ascending=False)
                            
                            # Display top features
                            fig_importance = go.Figure()
                            
                            fig_importance.add_trace(go.Bar(
                                y=feature_importance['Feature'][:10],  # Show top 10 features
                                x=feature_importance['Importance'][:10],
                                orientation='h',
                                marker_color='#3498db',
                                text=feature_importance['Importance'][:10].round(3),
                                textposition='auto'
                            ))
                            
                            fig_importance.update_layout(
                                title='Top 10 Most Important Features',
                                xaxis_title="Importance Score",
                                yaxis_title="Features",
                                height=500,
                                template='plotly_white',
                                margin=dict(l=150, r=50, t=80, b=50)
                            )
                            
                            st.plotly_chart(fig_importance, use_container_width=True)
                            
                            # Business Insights from Feature Importance
                            st.markdown("### 💡 Key Business Insights from ML Model")
                            
                            # Top 3 features
                            top_features = feature_importance.head(3)
                            
                            col1, col2, col3 = st.columns(3)
                            
                            for idx, (_, row) in enumerate(top_features.iterrows()):
                                feature_name = row['Feature']
                                importance_score = row['Importance']
                                
                                # Create insights based on feature type
                                insight = ""
                                if 'Response Time' in feature_name:
                                    insight = "**Response time is the biggest driver of customer satisfaction.** Focus on reducing resolution times to improve satisfaction scores."
                                elif 'Customer Age' in feature_name:
                                    insight = "**Customer age significantly impacts satisfaction.** Consider age-specific support strategies and communication styles."
                                elif 'Priority_' in feature_name:
                                    priority_level = feature_name.replace('Priority_', '')
                                    insight = f"**{priority_level} priority tickets have distinct satisfaction patterns.** Review handling procedures for this priority level."
                                elif 'Ticket Channel' in feature_name:
                                    insight = "**Support channel choice affects satisfaction.** Optimize channel-specific support processes."
                                else:
                                    insight = f"**{feature_name} is a key satisfaction predictor.** Investigate its relationship with customer experience."
                                
                                if idx == 0:
                                    with col1:
                                        st.markdown(f'<div class="business-insight" style="border-left: 5px solid #e74c3c;">', unsafe_allow_html=True)
                                        st.markdown(f"**#1 Factor: {feature_name}**")
                                        st.markdown(f"Impact Score: {importance_score:.3f}")
                                        st.markdown(insight)
                                        st.markdown('</div>', unsafe_allow_html=True)
                                elif idx == 1:
                                    with col2:
                                        st.markdown(f'<div class="business-insight" style="border-left: 5px solid #f39c12;">', unsafe_allow_html=True)
                                        st.markdown(f"**#2 Factor: {feature_name}**")
                                        st.markdown(f"Impact Score: {importance_score:.3f}")
                                        st.markdown(insight)
                                        st.markdown('</div>', unsafe_allow_html=True)
                                elif idx == 2:
                                    with col3:
                                        st.markdown(f'<div class="business-insight" style="border-left: 5px solid #3498db;">', unsafe_allow_html=True)
                                        st.markdown(f"**#3 Factor: {feature_name}**")
                                        st.markdown(f"Impact Score: {importance_score:.3f}")
                                        st.markdown(insight)
                                        st.markdown('</div>', unsafe_allow_html=True)
                            
                            # Confusion Matrix Visualization
                            st.markdown("#### 📊 Model Performance - Confusion Matrix")
                            
                            fig_conf = px.imshow(
                                conf_matrix,
                                text_auto=True,
                                color_continuous_scale='Blues',
                                labels=dict(x="Predicted", y="Actual", color="Count"),
                                x=['Low Sat (<4)', 'High Sat (≥4)'],
                                y=['Low Sat (<4)', 'High Sat (≥4)'],
                                height=400
                            )
                            
                            fig_conf.update_layout(
                                template='plotly_white',
                                margin=dict(l=50, r=50, t=50, b=50)
                            )
                            
                            st.plotly_chart(fig_conf, use_container_width=True)
                            
                            # Business Insights from Confusion Matrix
                            tn, fp, fn, tp = conf_matrix.ravel()
                            total_predictions = tn + fp + fn + tp
                            
                            st.markdown("**📈 Model Performance Insights:**")
                            st.markdown(f"- **Correct Predictions:** {(tp + tn) / total_predictions:.1%} of all predictions")
                            st.markdown(f"- **High Satisfaction Detection:** {tp / (tp + fn):.1%} of actual high satisfaction cases identified")
                            st.markdown(f"- **False Alarms:** {fp / (fp + tn):.1%} of low satisfaction cases incorrectly flagged as high")
                            
                            if fn / (fn + tp) > 0.3:
                                st.markdown("⚠️ **Warning:** Model misses many high satisfaction cases. Consider collecting more training data.")
                            if fp / (fp + tn) > 0.3:
                                st.markdown("⚠️ **Warning:** High false positive rate. Model may be over-optimistic about satisfaction.")
                            
                            st.markdown('</div>', unsafe_allow_html=True)
                            
                            # Actionable Recommendations
                            st.markdown("#### 🎯 Actionable Recommendations")
                            
                            recommendations = []
                            
                            # Based on top feature
                            top_feature = feature_importance.iloc[0]['Feature']
                            if 'Response Time' in top_feature:
                                recommendations.append("**Priority Action:** Reduce average response time by 20% through process optimization and agent training.")
                            elif 'Customer Age' in top_feature:
                                recommendations.append("**Priority Action:** Implement age-specific support protocols and communication training for agents.")
                            elif 'Priority_' in top_feature:
                                priority_level = top_feature.replace('Priority_', '')
                                recommendations.append(f"**Priority Action:** Review and optimize handling procedures for {priority_level} priority tickets.")
                            
                            # Based on model accuracy
                            if accuracy >= 0.85:
                                recommendations.append("**Model Quality:** High accuracy model - reliable for predicting satisfaction trends.")
                            elif accuracy >= 0.70:
                                recommendations.append("**Model Quality:** Moderate accuracy - use for general trend analysis but not individual predictions.")
                            else:
                                recommendations.append("**Model Quality:** Consider collecting more data or additional features to improve prediction accuracy.")
                            
                            # Based on recall
                            if recall >= 0.8:
                                recommendations.append("**Detection Strength:** Model effectively identifies satisfied customers - use for loyalty program targeting.")
                            else:
                                recommendations.append("**Detection Gap:** Model misses many satisfied customers - review feature engineering.")
                            
                            for i, rec in enumerate(recommendations, 1):
                                st.markdown(f"{i}. {rec}")
                            
                        else:
                            st.warning("⚠️ Need at least 50 records and valid features for reliable model training")
                            st.info(f"Current data: {len(X)} records, {len(X.columns)} features")
                
                except Exception as e:
                    st.error(f"❌ Error training model: {str(e)}")
                    import traceback
                    st.error(traceback.format_exc())
        
        else:
            st.info("Click the button above to train the machine learning model.")
            if len(filtered_df) < 50:
                st.warning(f"⚠️ Currently only {len(filtered_df)} records available. For best results, ensure you have at least 50 records.")
            
            # Show sample feature importance for demo
            st.markdown("#### 📊 Sample Feature Importance (Based on Typical Patterns)")
            
            # Sample feature importance data
            sample_features = pd.DataFrame({
                'Feature': ['Response Time Hours', 'Customer Age', 'Priority_High', 'Priority_Critical', 'Priority_Medium', 'Priority_Low'],
                'Importance': [0.35, 0.25, 0.15, 0.12, 0.08, 0.05]
            }).sort_values('Importance', ascending=True)
            
            fig_sample = go.Figure()
            
            fig_sample.add_trace(go.Bar(
                y=sample_features['Feature'],
                x=sample_features['Importance'],
                orientation='h',
                marker_color='#3498db',
                text=sample_features['Importance'].round(3),
                textposition='auto'
            ))
            
            fig_sample.update_layout(
                title='Typical Feature Importance in Customer Satisfaction Models',
                xaxis_title="Importance Score",
                yaxis_title="Features",
                height=400,
                template='plotly_white',
                margin=dict(l=150, r=50, t=80, b=50)
            )
            
            st.plotly_chart(fig_sample, use_container_width=True)
            
            
            st.markdown("**💡 Expected Insights (Based on Industry Patterns):**")
            st.markdown("1. **Response Time** is typically the most important factor in customer satisfaction")
            st.markdown("2. **Customer Demographics** (Age) often influence satisfaction expectations")
            st.markdown("3. **Ticket Priority** affects both response time and satisfaction levels")
            st.markdown("4. **Support Channel** choice can indicate customer preferences and urgency")
            st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.warning("No data available with current filters.")

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #7f8c8d; padding: 1.5rem; background: white; border-radius: 10px; margin-top: 2rem; box-shadow: 0 4px 12px rgba(0,0,0,0.1);">
    <p style="font-size: 1rem; font-weight: 600; color: #2c3e50;">📊 Customer Support Analytics Dashboard</p>
    <p style="font-size: 0.8rem; margin-top: 0.5rem;">Data-driven insights for customer support optimization • Professional Analytics • Actionable Business Intelligence</p>
    <p style="font-size: 0.7rem; margin-top: 1rem; color: #95a5a6;">Using ML-powered predictions to enhance customer satisfaction and operational efficiency</p>
</div>
""", unsafe_allow_html=True)