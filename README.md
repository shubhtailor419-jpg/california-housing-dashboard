# California Housing Market Dashboard

An interactive Streamlit-based dashboard for analyzing California housing market data. Explore property characteristics, perform exploratory data analysis, predict house prices, and analyze geographic trends.

## Features

- **Home Page**: Quick overview with key metrics (total properties, average price, price range)
- **Data Overview**: View raw data, statistical summaries, and missing values analysis
- **Exploratory Analysis**: 
  - Distribution analysis of features
  - Correlation matrix visualization
  - Feature relationships with house prices
  - Price analysis by categories
- **Price Prediction**: Linear regression model to predict house prices based on property features
- **Location Analysis**: Geographic visualization of properties with price and demographic data

## Installation

### Prerequisites
- Python 3.7+
- pip (Python package installer)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/california-housing-dashboard.git
cd california-housing-dashboard
```

2. Create a virtual environment (optional but recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

1. Ensure you have the `housing.csv` file in your project directory
2. Run the Streamlit app:
```bash
streamlit run app.py
```

3. Open your browser and navigate to `http://localhost:8501`

## Dataset

The application uses the California Housing dataset with the following features:

| Feature | Description |
|---------|-------------|
| **Longitude** | Geographic longitude (-122 to -114) |
| **Latitude** | Geographic latitude (32 to 42) |
| **Housing Age** | Age of housing in years |
| **Total Rooms** | Total rooms in the block |
| **Total Bedrooms** | Total bedrooms in the block |
| **Population** | Total population in the block |
| **Households** | Total households in the block |
| **Median Income** | Median income (in $10,000s) |
| **Median House Value** | Target variable - median house price |
| **Ocean Proximity** | Proximity to ocean (NEAR BAY, INLAND, etc.) |

## Dependencies

```
streamlit
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy
```

See `requirements.txt` for specific versions.

## Project Structure

```
california-housing-dashboard/
├── app.py                 # Main Streamlit application
├── housing.csv           # Dataset file
├── requirements.txt      # Project dependencies
└── README.md            # This file
```

## How to Use Each Section

### Home
View quick statistics and understand the application's functionality and features.

### Data Overview
- Adjust the number of rows to display
- View detailed statistical summaries
- Check data shape and missing values

### Exploratory Analysis
Choose from four analysis types:
- **Distribution**: Select any numerical feature to see its distribution
- **Correlation**: View the correlation matrix of all numerical features
- **Feature Relationships**: Scatter or hex bin plots of features vs house price
- **Price Analysis**: Analyze prices by ocean proximity or housing age

### Price Prediction
- Input property details using interactive sliders and number inputs
- Get instant house price predictions
- View model performance metrics (R² score)

### Location Analysis
- Visualize properties on a geographic map by price, income, or population
- Compare average prices by ocean proximity
- See distribution of properties by location type

## Model Information

The price prediction model uses:
- **Algorithm**: Linear Regression
- **Features**: 8 numerical features (location, property characteristics, demographics)
- **Preprocessing**: StandardScaler for feature normalization
- **Training Data**: Full California housing dataset

## Notes

- The app caches data and models for improved performance
- Missing values in training data are filled with column means
- All prices are in dollars; income is in units of $10,000

## Future Enhancements

- Advanced models (Random Forest, Gradient Boosting)
- Interactive map with Folium integration
- Time-series analysis
- Model comparison tools
- Data export functionality
