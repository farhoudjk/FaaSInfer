import os
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

class OperatorPredictor:
    def __init__(self, models_dir):
        self.models_dir = models_dir
        self.models = {}
        os.makedirs(self.models_dir, exist_ok=True)

    def train(self, data_dir):
        """Trains a Random Forest for each operator CSV found in data_dir."""
        print("🚀 Starting Model Training...")
        
        for file in os.listdir(data_dir):
            if not file.endswith(".csv"): continue
            
            op_name = file.replace(".csv", "")
            df = pd.read_csv(os.path.join(data_dir, file))
            
            # Features (X) and Target (y)
            # We exclude 'operator' column as it's implicit in the file name
            X = df[['tp', 'pp', 'batch_size', 'seq_len', 'hidden_dim']]
            y = df['runtime_ms']
            
            if len(df) < 5:
                print(f"⚠️  Skipping {op_name}: Not enough data points ({len(df)})")
                continue

            # Random Forest Configuration
            model = RandomForestRegressor(
                n_estimators=100, 
                random_state=42,
                n_jobs=-1 # Use all CPU cores
            )
            
            model.fit(X, y)
            
            # Calculate R^2 score
            r2 = model.score(X, y)
            
            # Save Model
            model_path = os.path.join(self.models_dir, f"{op_name}.pkl")
            joblib.dump(model, model_path)
            self.models[op_name] = model
            print(f"   ✅ Trained {op_name:<25} | Points: {len(df):<4} | R2: {r2:.4f}")

    def load_models(self):
        """Loads all trained models from disk."""
        for file in os.listdir(self.models_dir):
            if file.endswith(".pkl"):
                op_name = file.replace(".pkl", "")
                self.models[op_name] = joblib.load(os.path.join(self.models_dir, file))

    def predict_latency(self, op_name, config):
        """
        Predicts latency for a specific operator configuration.
        config: dict with keys ['tp', 'pp', 'batch_size', 'seq_len', 'hidden_dim']
        """
        if op_name not in self.models:
            return 0.0
            
        model = self.models[op_name]
        
        # Prepare input vector (must match training order)
        X_input = pd.DataFrame([config])
        X_input = X_input[['tp', 'pp', 'batch_size', 'seq_len', 'hidden_dim']]
        
        return model.predict(X_input)[0]