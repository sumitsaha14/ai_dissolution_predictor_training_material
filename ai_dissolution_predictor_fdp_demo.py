"""
FDP demo: AI-based dissolution predictor
Run in the same folder as AI_Dissolution_Predictor_FDP_Workbook.xlsx.
Requires: pandas, scikit-learn, matplotlib, openpyxl (for reading Excel).
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

FILE = "AI_Dissolution_Predictor_FDP_Workbook.xlsx"

# Select either "teaching" or "open"
MODE = "teaching"

if MODE == "teaching":
    df = pd.read_excel(FILE, sheet_name="Teaching_Dataset", header=1)
    feature_cols = [
        'Drug_load_pct','HPMC_K100M_pct','MCC_pct','Lactose_pct','PVP_binder_pct',
        'Mg_stearate_pct','API_D50_um','Compression_force_MPa','Hardness_kp',
        'Porosity_pct','Dissolution_pH','Paddle_RPM'
    ]
    target_cols = ['Release_1h_pct','Release_2h_pct','Release_4h_pct','Release_8h_pct','Release_12h_pct']
    new_df = pd.read_excel(FILE, sheet_name="New_Formulations", header=1)
else:
    train_df = pd.read_excel(FILE, sheet_name="Open_SRMT_Train", header=1)
    test_df = pd.read_excel(FILE, sheet_name="Open_SRMT_Test", header=1)
    feature_cols = [c for c in train_df.columns if c not in ['Set','Formulation_ID','Release_2h_pct','Release_4h_pct','Release_6h_pct','Release_8h_pct']]
    target_cols = ['Release_2h_pct','Release_4h_pct','Release_6h_pct','Release_8h_pct']
    X_train, X_test = train_df[feature_cols], test_df[feature_cols]
    y_train, y_test = train_df[target_cols], test_df[target_cols]

models = {
    'Linear regression': LinearRegression(),
    'Ridge regression': Pipeline([('scaler', StandardScaler()), ('model', Ridge(alpha=1.0))]),
    'Random forest': RandomForestRegressor(n_estimators=350, random_state=42, min_samples_leaf=2),
    'Extra trees': ExtraTreesRegressor(n_estimators=300, random_state=42, min_samples_leaf=2),
    'Gradient boosting': MultiOutputRegressor(GradientBoostingRegressor(random_state=42, n_estimators=180, learning_rate=0.04, max_depth=3)),
    'SVR-RBF': Pipeline([('scaler', StandardScaler()), ('model', MultiOutputRegressor(SVR(C=30, epsilon=2.0, kernel='rbf')))]),
    'kNN regression': Pipeline([('scaler', StandardScaler()), ('model', KNeighborsRegressor(n_neighbors=7, weights='distance'))]),
    'MLP / ANN': Pipeline([('scaler', StandardScaler()), ('model', MLPRegressor(hidden_layer_sizes=(64,32), activation='relu', alpha=0.001, max_iter=3000, random_state=42))]),
}

if MODE == "teaching":
    X_train, X_test, y_train, y_test = train_test_split(
        df[feature_cols], df[target_cols], test_size=0.25, random_state=42
    )

print("Model comparison")
results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = np.clip(model.predict(X_test), 0, 100)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred, multioutput='uniform_average')
    results.append((name, rmse, r2))
    print(f"{name:20s} RMSE={rmse:5.2f} percentage points | R2={r2:5.3f}")

best_name = sorted(results, key=lambda x: x[1])[0][0]
best_model = models[best_name]
best_model.fit(df[feature_cols], df[target_cols])
print("\nBest model:", best_name)

if MODE == "teaching":
    pred_new = np.clip(best_model.predict(new_df[feature_cols]), 0, 100)
    pred_new = pd.DataFrame(pred_new, columns=target_cols)
    out = pd.concat([new_df[['Formulation_ID']], pred_new], axis=1)
    print("\nPredicted dissolution for new formulations")
    print(out.to_string(index=False))

    # Plot the first new formulation
    times = [1,2,4,8,12]
    plt.figure(figsize=(7,4))
    plt.plot(times, pred_new.iloc[0].values, marker='o', label=f"Prediction: {out.loc[0, 'Formulation_ID']}")
    plt.plot(times, [25,40,65,85,95], marker='s', linestyle='--', label='Teaching target profile')
    plt.xlabel('Time (h)')
    plt.ylabel('Cumulative release (%)')
    plt.title('AI-predicted dissolution profile')
    plt.ylim(0, 105)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig('predicted_release_curve.png', dpi=150, bbox_inches='tight')
    plt.show()
