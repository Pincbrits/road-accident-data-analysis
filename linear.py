import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def create_sample_dataset():
    """
    Create a sample dataset for road accident severity analysis
    In a real scenario, you would load data from a CSV file or database
    """
    np.random.seed(42)
    n_samples = 1000
    
    # Generate synthetic data for road accidents
    data = {
        'speed_limit': np.random.choice([30, 40, 50, 60, 70, 80], n_samples),
        'weather_condition': np.random.choice([1, 2, 3], n_samples),  # 1=sunny, 2=rainy, 3=foggy
        'road_condition': np.random.choice([1, 2, 3], n_samples),     # 1=dry, 2=wet, 3=icy
        'vehicle_age': np.random.randint(0, 20, n_samples),
        'driver_experience': np.random.randint(1, 40, n_samples),
        'time_of_day': np.random.randint(0, 24, n_samples),
        'day_of_week': np.random.randint(1, 8, n_samples),
        'number_of_vehicles': np.random.randint(1, 5, n_samples)
    }
    
    df = pd.DataFrame(data)
    
    # Create severity based on features (with some randomness)
    # Higher values indicate more severe accidents
    severity = (
        0.3 * df['speed_limit'] +
        0.5 * df['weather_condition'] * 10 +
        0.4 * df['road_condition'] * 15 +
        0.2 * df['vehicle_age'] +
        -0.1 * df['driver_experience'] +
        0.1 * df['time_of_day'] +
        0.05 * df['day_of_week'] +
        0.3 * df['number_of_vehicles'] * 5 +
        np.random.normal(0, 5, n_samples)  # Adding noise
    )
    
    # Ensure severity is positive
    df['accident_severity'] = np.clip(severity, 1, 100)
    
    return df

def preprocess_data(df):
    """
    Preprocess the data for modeling
    """
    # Check for missing values
    print("Missing values in dataset:")
    print(df.isnull().sum())
    
    # Basic statistics
    print("\nDataset description:")
    print(df.describe())
    
    return df

def visualize_data(df):
    """
    Create visualizations for the dataset
    """
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Road Accident Data Analysis', fontsize=16)
    
    # Distribution of accident severity
    axes[0, 0].hist(df['accident_severity'], bins=30, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Distribution of Accident Severity')
    axes[0, 0].set_xlabel('Severity Score')
    axes[0, 0].set_ylabel('Frequency')
    
    # Correlation heatmap
    corr_matrix = df.corr()
    sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[0, 1])
    axes[0, 1].set_title('Correlation Matrix')
    
    # Speed limit vs severity
    axes[1, 0].scatter(df['speed_limit'], df['accident_severity'], alpha=0.5)
    axes[1, 0].set_xlabel('Speed Limit')
    axes[1, 0].set_ylabel('Accident Severity')
    axes[1, 0].set_title('Speed Limit vs Accident Severity')
    
    # Weather condition vs severity
    weather_severity = df.groupby('weather_condition')['accident_severity'].mean()
    axes[1, 1].bar(weather_severity.index, weather_severity.values, color='lightcoral')
    axes[1, 1].set_xlabel('Weather Condition (1=Sunny, 2=Rainy, 3=Foggy)')
    axes[1, 1].set_ylabel('Average Severity')
    axes[1, 1].set_title('Weather Condition vs Average Severity')
    
    plt.tight_layout()
    plt.savefig('data_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()

def build_model(df):
    """
    Build and train the linear regression model
    """
    # Define dependent and independent variables
    y = df['accident_severity']  # Dependent variable
    X = df.drop('accident_severity', axis=1)  # Independent variables
    
    print("Dependent Variable (Target): accident_severity")
    print("Independent Variables:")
    for col in X.columns:
        print(f"  - {col}")
    
    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Create and train the model
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # Make predictions
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # Evaluate the model
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("\nModel Performance:")
    print(f"Training MSE: {train_mse:.2f}")
    print(f"Testing MSE: {test_mse:.2f}")
    print(f"Training R²: {train_r2:.4f}")
    print(f"Testing R²: {test_r2:.4f}")
    
    # Feature importance (coefficients)
    print("\nFeature Coefficients:")
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'coefficient': model.coef_
    }).sort_values('coefficient', key=abs, ascending=False)
    
    print(feature_importance)
    
    return model, X_test, y_test, y_test_pred

def save_model(model, filename='accident_severity_model.pkl'):
    """
    Save the trained model to disk
    """
    joblib.dump(model, filename)
    print(f"\nModel saved as {filename}")

def predict_severity_example(model):
    """
    Example prediction using the model
    """
    # Example hypothetical scenario
    # [speed_limit, weather_condition, road_condition, vehicle_age, 
    #  driver_experience, time_of_day, day_of_week, number_of_vehicles]
    example_data = np.array([[70, 2, 2, 5, 10, 18, 3, 2]])
    
    # Create feature names for clarity
    feature_names = ['speed_limit', 'weather_condition', 'road_condition', 'vehicle_age',
                     'driver_experience', 'time_of_day', 'day_of_week', 'number_of_vehicles']
    
    print("\nExample Prediction:")
    print("Hypothetical Scenario:")
    for i, feature in enumerate(feature_names):
        print(f"  {feature}: {example_data[0][i]}")
    
    predicted_severity = model.predict(example_data)[0]
    print(f"\nPredicted Accident Severity: {predicted_severity:.2f}")
    
    # Interpret the result
    if predicted_severity < 30:
        severity_level = "Low"
    elif predicted_severity < 70:
        severity_level = "Moderate"
    else:
        severity_level = "High"
    
    print(f"Severity Level: {severity_level}")
    
    return predicted_severity

def visualize_predictions(y_test, y_test_pred):
    """
    Visualize model predictions
    """
    plt.figure(figsize=(10, 6))
    
    # Actual vs Predicted scatter plot
    plt.subplot(1, 2, 1)
    plt.scatter(y_test, y_test_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Actual Severity')
    plt.ylabel('Predicted Severity')
    plt.title('Actual vs Predicted Accident Severity')
    
    # Residuals plot
    plt.subplot(1, 2, 2)
    residuals = y_test - y_test_pred
    plt.scatter(y_test_pred, residuals, alpha=0.5)
    plt.axhline(y=0, color='r', linestyle='--')
    plt.xlabel('Predicted Severity')
    plt.ylabel('Residuals')
    plt.title('Residuals Plot')
    
    plt.tight_layout()
    plt.savefig('model_predictions.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """
    Main function to run the entire analysis
    """
    print("Road Accident Severity Analysis")
    print("=" * 40)
    
    # 1. Create/load dataset
    print("1. Creating sample dataset...")
    df = create_sample_dataset()
    print(f"Dataset created with {len(df)} records")
    
    # 2. Preprocess data
    print("\n2. Preprocessing data...")
    df = preprocess_data(df)
    
    # 3. Visualize data
    print("\n3. Visualizing data...")
    visualize_data(df)
    
    # 4. Build and train model
    print("\n4. Building and training model...")
    model, X_test, y_test, y_test_pred = build_model(df)
    
    # 5. Save model
    print("\n5. Saving model...")
    save_model(model)
    
    # 6. Example prediction
    print("\n6. Making example prediction...")
    predict_severity_example(model)
    
    # 7. Visualize predictions
    print("\n7. Visualizing predictions...")
    visualize_predictions(y_test, y_test_pred)
    
    print("\nAnalysis complete!")
    print("Model saved as 'accident_severity_model.pkl'")
    print("Visualizations saved as 'data_visualization.png' and 'model_predictions.png'")

if __name__ == "__main__":
    main()