import warnings
warnings.filterwarnings('ignore')

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

matplotlib.use('Agg')
sns.set(style='whitegrid')


class MLAgent:
    """
    MLAgent for Smartphone Battery Health Analysis and Prediction.
    Loads data, cleans it, performs EDA, trains a RandomForestRegressor,
    and saves all plots automatically.
    """

    def __init__(self, features_path: str, targets_path: str, output_dir: str = "output"):
        self.features_path = features_path
        self.targets_path = targets_path
        self.output_dir = output_dir

        # Create output folder if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)

        self.df = None
        self.numeric_df = None
        self.model = None
        self.X_train = self.X_test = self.y_train = self.y_test = None
        self.y_pred = None

        print("MLAgent initialized successfully.")

    def load_and_merge_data(self):
        df_features = pd.read_csv(self.features_path, encoding='ascii', delimiter=',')
        df_targets = pd.read_csv(self.targets_path, encoding='ascii', delimiter=',')
        self.df = pd.merge(df_features, df_targets, on='Device_ID')
        print("Merged data shape:", self.df.shape)

    def clean_data(self):
        for col in self.df.columns:
            if self.df[col].dtype in ['int64', 'float64']:
                self.df[col].fillna(self.df[col].median(), inplace=True)
            else:
                self.df[col].fillna(self.df[col].mode()[0], inplace=True)
        print("Missing values handled. Data cleaning completed.")

    def perform_eda(self):
        self.numeric_df = self.df.select_dtypes(include=[np.number])

        # Correlation heatmap
        if self.numeric_df.shape[1] >= 4:
            plt.figure(figsize=(10, 8))
            sns.heatmap(self.numeric_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
            plt.title('Correlation Heatmap of Numeric Features')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, 'correlation_heatmap.png'))
            plt.close()

        # Pairplot
        sns.pairplot(self.numeric_df)
        plt.suptitle('Pair Plot of Numeric Variables', y=1.02)
        plt.savefig(os.path.join(self.output_dir, 'pairplot_numeric.png'))
        plt.close()

        # Histograms
        for col in self.numeric_df.columns:
            plt.figure(figsize=(6, 3))
            sns.histplot(self.numeric_df[col], kde=True)
            plt.title(f'Histogram of {col}')
            plt.tight_layout()
            plt.savefig(os.path.join(self.output_dir, f'histogram_{col}.png'))
            plt.close()

        # Count plot for recommended_action
        plt.figure(figsize=(6,3))
        sns.countplot(x='recommended_action', data=self.df, palette='pastel')
        plt.title('Count of Recommended Actions')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'countplot_recommended_action.png'))
        plt.close()

        # Box plot
        plt.figure(figsize=(8,4))
        sns.boxplot(x='background_app_usage_level', y='usage_intensity_score', data=self.df, palette='Set2')
        plt.title('Box Plot of Usage Intensity Score by Background App Usage Level')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'boxplot_usage_intensity.png'))
        plt.close()

        print("EDA plots saved.")

    def train_model(self):
        target = 'current_battery_health_percent'
        features = self.numeric_df.drop(columns=[target]).columns
        X = self.df[features]
        y = self.df[target]

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        self.model.fit(self.X_train, self.y_train)

        self.y_pred = self.model.predict(self.X_test)
        r2 = r2_score(self.y_test, self.y_pred)
        mse = mean_squared_error(self.y_test, self.y_pred)

        print(f'R2 Score: {r2:.3f}')
        print(f'Mean Squared Error: {mse:.3f}')

        # Plot Actual vs Predicted
        plt.figure(figsize=(6,6))
        plt.scatter(self.y_test, self.y_pred, alpha=0.6, color='navy')
        plt.xlabel('Actual Battery Health Percent')
        plt.ylabel('Predicted Battery Health Percent')
        plt.title('Actual vs Predicted Battery Health')
        plt.plot([self.y_train.min(), self.y_train.max()],
                 [self.y_train.min(), self.y_train.max()], color='red', lw=2)
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'actual_vs_predicted.png'))
        plt.close()

    def feature_importance(self):
        importances = self.model.feature_importances_
        features = self.numeric_df.drop(columns=['current_battery_health_percent']).columns
        indices = np.argsort(importances)

        plt.figure(figsize=(8, 6))
        plt.barh(range(len(indices)), importances[indices], color='teal', align='center')
        plt.yticks(range(len(indices)), [features[i] for i in indices])
        plt.xlabel('Feature Importance')
        plt.title('Feature Importances from RandomForestRegressor')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'feature_importances.png'))
        plt.close()
        print("Feature importance plot saved.")

    def run_all(self):
        print("Running MLAgent pipeline...")
        self.load_and_merge_data()
        self.clean_data()
        self.perform_eda()
        self.train_model()
        self.feature_importance()
        print("MLAgent pipeline completed successfully.")


# Example usage
if __name__ == "__main__":
    features_path = r"E:\New folder (12)\ai_customer_intelligence\data\smartphone_battery_features.csv"
    targets_path =r"E:\New folder (12)\ai_customer_intelligence\data\smartphone_battery_targets.csv"

    agent = MLAgent(features_path, targets_path, output_dir="output")
    agent.run_all()
