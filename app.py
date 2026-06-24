import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ============================================
# PAGE CONFIGURATION
# ============================================
st.set_page_config(
    page_title="Housing Market Analysis",
    page_icon="house",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================
# LOAD DATA (with caching for performance)
# ============================================
@st.cache_data
def load_data():
    """Load housing dataset"""
    df = pd.read_csv('housing.csv')
    return df

# Load the data
df = load_data()

# ============================================
# SIDEBAR NAVIGATION
# ============================================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Choose a section:",
    ["Home", "Data Overview", "Exploratory Analysis", "Price Prediction", "Location Analysis"]
)

# ============================================
# PAGE 1: HOME
# ============================================
if page == "Home":
    st.title("California Housing Market Analysis")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Properties", f"{len(df):,}")
    with col2:
        st.metric("Avg House Price", f"${df['median_house_value'].mean():,.0f}")
    with col3:
        st.metric("Price Range", f"${df['median_house_value'].min():,.0f} - ${df['median_house_value'].max():,.0f}")
    
    st.markdown("---")
    
    st.subheader("What This App Does:")
    st.info("""
    This dashboard helps you explore California housing data with interactive visualizations:
    
    1. Data Overview - See the raw data and basic statistics
    2. Exploratory Analysis - Visualize relationships between variables
    3. Price Prediction - Predict house prices based on features
    4. Location Analysis - Analyze housing by geographic location
    """)
    
    st.subheader("Dataset Features:")
    features_info = {
        "Feature": ["Longitude", "Latitude", "Housing Age", "Total Rooms", "Total Bedrooms", 
                   "Population", "Households", "Median Income", "Median House Value", "Ocean Proximity"],
        "Description": [
            "Geographic longitude (-122 to -114)",
            "Geographic latitude (32 to 42)",
            "Age of the housing in years",
            "Total rooms in the block",
            "Total bedrooms in the block",
            "Total population in the block",
            "Total households in the block",
            "Median income of households (in dollars 10000s)",
            "Median house value (Target Variable)",
            "Proximity to ocean (NEAR BAY, INLAND, etc.)"
        ]
    }
    
    features_df = pd.DataFrame(features_info)
    st.dataframe(features_df, use_container_width=True, hide_index=True)

# ============================================
# PAGE 2: DATA OVERVIEW
# ============================================
elif page == "Data Overview":
    st.title("Data Overview")
    st.markdown("---")
    
    # Show raw data
    st.subheader("Raw Data")
    col1, col2 = st.columns(2)
    with col1:
        rows = st.slider("Rows to display:", 5, 100, 20)
    with col2:
        if st.checkbox("Show data info"):
            st.write(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
            st.write(f"Missing values: {df.isnull().sum().sum()} cells")
    
    st.dataframe(df.head(rows), use_container_width=True)
    
    st.markdown("---")
    
    # Statistics
    st.subheader("Statistical Summary")
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Numerical Statistics:**")
        st.dataframe(df.describe(), use_container_width=True)
    
    with col2:
        st.write("**Categorical Data:**")
        cat_stats = df[['ocean_proximity']].describe()
        st.write(cat_stats)
        st.write("Ocean Proximity Value Counts:")
        st.bar_chart(df['ocean_proximity'].value_counts())
    
    st.markdown("---")
    
    # Missing values
    st.subheader("Missing Values Analysis")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        st.success("No missing values found!")
    else:
        st.dataframe(missing[missing > 0])

# ============================================
# PAGE 3: EXPLORATORY ANALYSIS
# ============================================
elif page == "Exploratory Analysis":
    st.title("Exploratory Data Analysis")
    st.markdown("---")
    
    analysis_type = st.selectbox(
        "Select Analysis Type:",
        ["Distribution", "Correlation", "Feature Relationships", "Price Analysis"]
    )
    
    # DISTRIBUTION ANALYSIS
    if analysis_type == "Distribution":
        st.subheader("Distribution of Features")
        
        col1, col2 = st.columns(2)
        
        with col1:
            feature = st.selectbox(
                "Select feature:",
                df.select_dtypes(include=[np.number]).columns.tolist()
            )
        
        with col2:
            bins = st.slider("Number of bins:", 10, 100, 30)
        
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.hist(df[feature], bins=bins, color='skyblue', edgecolor='black', alpha=0.7)
        ax.set_xlabel(feature, fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(f'Distribution of {feature}', fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)
        
        st.info(f"Mean: ${df[feature].mean():.2f} | Std Dev: ${df[feature].std():.2f}")
    
    # CORRELATION ANALYSIS
    elif analysis_type == "Correlation":
        st.subheader("Feature Correlation Matrix")
        
        numeric_df = df.select_dtypes(include=[np.number])
        
        fig, ax = plt.subplots(figsize=(10, 8))
        corr_matrix = numeric_df.corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                    center=0, ax=ax, cbar_kws={'label': 'Correlation'})
        ax.set_title('Feature Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)
        
        st.info("Red = Positive correlation | Blue = Negative correlation")
    
    # FEATURE RELATIONSHIPS
    elif analysis_type == "Feature Relationships":
        st.subheader("Feature Relationships with House Price")
        
        col1, col2 = st.columns(2)
        
        with col1:
            x_feature = st.selectbox(
                "Select X-axis feature:",
                df.select_dtypes(include=[np.number]).columns.tolist()
            )
        
        with col2:
            chart_type = st.radio("Chart type:", ["Scatter", "Hex Bin"])
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        if chart_type == "Scatter":
            ax.scatter(df[x_feature], df['median_house_value'], alpha=0.5, s=10, color='steelblue')
        else:
            ax.hexbin(df[x_feature], df['median_house_value'], gridsize=30, cmap='YlOrRd', mincnt=1)
            plt.colorbar(ax.hexbin(df[x_feature], df['median_house_value'], gridsize=30), ax=ax, label='Count')
        
        ax.set_xlabel(x_feature, fontsize=12)
        ax.set_ylabel('Median House Value', fontsize=12)
        ax.set_title(f'{x_feature} vs House Price', fontsize=14, fontweight='bold')
        ax.grid(alpha=0.3)
        st.pyplot(fig)
    
    # PRICE ANALYSIS
    else:
        st.subheader("House Price Analysis by Category")
        
        category = st.selectbox("Group by:", ["ocean_proximity", "housing_median_age"])
        
        if category == "ocean_proximity":
            price_by_category = df.groupby('ocean_proximity')['median_house_value'].agg(['mean', 'median', 'count'])
            price_by_category = price_by_category.sort_values('mean', ascending=False)
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            # Bar chart
            price_by_category['mean'].plot(kind='bar', ax=ax1, color='steelblue')
            ax1.set_title('Average House Price by Ocean Proximity', fontweight='bold')
            ax1.set_ylabel('Average Price ($)')
            ax1.set_xlabel('Ocean Proximity')
            ax1.tick_params(axis='x', rotation=45)
            ax1.grid(axis='y', alpha=0.3)
            
            # Box plot
            df.boxplot(column='median_house_value', by='ocean_proximity', ax=ax2)
            ax2.set_title('House Price Distribution by Ocean Proximity', fontweight='bold')
            ax2.set_ylabel('House Price ($)')
            plt.suptitle('')
            
            st.pyplot(fig)
            st.dataframe(price_by_category, use_container_width=True)

# ============================================
# PAGE 4: PRICE PREDICTION
# ============================================
elif page == "Price Prediction":
    st.title("House Price Prediction Model")
    st.markdown("---")
    
    st.info("This model predicts house prices based on the input features you provide!")
    
    # Train the model
    @st.cache_resource
    def train_model():
        """Train a linear regression model"""
        X = df[['longitude', 'latitude', 'housing_median_age', 'total_rooms', 
                'total_bedrooms', 'population', 'households', 'median_income']]
        y = df['median_house_value']
        
        # Remove rows with NaN
        X = X.fillna(X.mean())
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train model
        model = LinearRegression()
        model.fit(X_scaled, y)
        
        return model, scaler, X.columns
    
    model, scaler, feature_names = train_model()
    
    st.subheader("Enter Property Details:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        longitude = st.slider("Longitude:", -124.0, -114.0, -120.0)
        latitude = st.slider("Latitude:", 32.0, 42.0, 37.0)
        housing_age = st.slider("Housing Age (years):", 1, 52, 25)
        total_rooms = st.number_input("Total Rooms:", 10, 40000, 2000)
    
    with col2:
        total_bedrooms = st.number_input("Total Bedrooms:", 1, 6000, 500)
        population = st.number_input("Population:", 10, 35000, 1500)
        households = st.number_input("Households:", 10, 6500, 500)
        median_income = st.slider("Median Income (in $10,000s):", 0.5, 15.0, 5.0)
    
    # Make prediction
    if st.button("Predict Price", use_container_width=True):
        features = np.array([[longitude, latitude, housing_age, total_rooms, 
                            total_bedrooms, population, households, median_income]])
        features_scaled = scaler.transform(features)
        prediction = model.predict(features_scaled)[0]
        
        col1, col2, col3 = st.columns(3)
        
        with col2:
            st.metric(
                "Predicted House Price",
                f"${prediction:,.2f}",
                delta=f"${prediction - df['median_house_value'].mean():,.2f} vs avg"
            )
        
        st.success(f"Based on the input features, the predicted house price is ${prediction:,.2f}")
    
    st.markdown("---")
    st.subheader("Model Performance")
    
    # Calculate R² score
    X_full = df[['longitude', 'latitude', 'housing_median_age', 'total_rooms', 
                 'total_bedrooms', 'population', 'households', 'median_income']].fillna(df.mean())
    y_full = df['median_house_value']
    X_full_scaled = scaler.transform(X_full)
    r2_score = model.score(X_full_scaled, y_full)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("R² Score", f"{r2_score:.4f}")
    with col2:
        st.metric("Model Type", "Linear Regression")
    with col3:
        st.metric("Training Samples", f"{len(df):,}")

# ============================================
# PAGE 5: LOCATION ANALYSIS
# ============================================
elif page == "Location Analysis":
    st.title("Geographic Location Analysis")
    st.markdown("---")
    
    st.subheader("House Prices by Location")
    
    col1, col2 = st.columns(2)
    
    with col1:
        price_column = st.selectbox(
            "Visualize by:",
            ["median_house_value", "median_income", "population"]
        )
    
    with col2:
        chart_type = st.radio("Chart type:", ["Scatter", "Density"])
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    if chart_type == "Scatter":
        scatter = ax.scatter(df['longitude'], df['latitude'], 
                           c=df[price_column], cmap='viridis', 
                           s=10, alpha=0.6)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label(price_column.replace('_', ' ').title(), fontsize=12)
    else:
        # Density plot
        from scipy.stats import gaussian_kde
        xy = np.vstack([df['longitude'], df['latitude']])
        z = gaussian_kde(xy)(xy)
        scatter = ax.scatter(df['longitude'], df['latitude'], 
                           c=z, cmap='hot', s=10, alpha=0.6)
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Density', fontsize=12)
    
    ax.set_xlabel('Longitude', fontsize=12)
    ax.set_ylabel('Latitude', fontsize=12)
    ax.set_title(f'California Housing: {price_column.replace("_", " ").title()} by Location', 
                fontsize=14, fontweight='bold')
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    
    st.markdown("---")
    st.subheader("Location Statistics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Price by Ocean Proximity:**")
        price_by_ocean = df.groupby('ocean_proximity')['median_house_value'].mean().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, 5))
        price_by_ocean.plot(kind='barh', ax=ax, color='steelblue')
        ax.set_xlabel('Average House Price ($)')
        ax.set_title('Average Price by Ocean Proximity')
        ax.grid(axis='x', alpha=0.3)
        st.pyplot(fig)
    
    with col2:
        st.write("**Property Count by Ocean Proximity:**")
        count_by_ocean = df['ocean_proximity'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 5))
        count_by_ocean.plot(kind='pie', ax=ax, autopct='%1.1f%%', colors=['#FF9999', '#66B2FF', '#99FF99', '#FFD700', '#FF99CC'])
        ax.set_ylabel('')
        ax.set_title('Distribution of Properties')
        st.pyplot(fig)

# ============================================
# FOOTER
# ============================================
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray; font-size: 12px;'>
    California Housing Market Analysis Dashboard | Built with Streamlit
</div>
""", unsafe_allow_html=True)