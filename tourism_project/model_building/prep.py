import pandas as pd
from sklearn.model_selection import train_test_split

# 1. Load the dataset directly from the repository data folder
RAW_PATH = "tourism_project/data/tourism.csv"
df = pd.read_csv(RAW_PATH)

# 2. Remove unnecessary columns (stray CSV index and unique customer identifier)
cols_to_drop = [col for col in ["Unnamed: 0", "CustomerID"] if col in df.columns]
df.drop(columns=cols_to_drop, inplace=True)

# 3. Perform data cleaning on inconsistent categorical values
df["Gender"] = df["Gender"].replace({"Fe Male": "Female"})
df["MaritalStatus"] = df["MaritalStatus"].replace({"Unmarried": "Single"})

# Note: Categorical columns remain as raw strings here. The training pipeline
# applies OneHotEncoder inside ColumnTransformer so training and Streamlit
# inference use identical feature representations.

# 4. Separate features (X) and target (y)
X = df.drop(columns=["ProdTaken"])
y = df["ProdTaken"]

# 5. Split into training (80%) and testing (20%) sets with stratification
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Save splits locally in the root directory for GitHub Actions artifact upload
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data preparation completed successfully.")
print(f"Dropped columns: {cols_to_drop}")
print(f"Cleaned Gender categories: {sorted(X['Gender'].unique())}")
print(f"Cleaned MaritalStatus categories: {sorted(X['MaritalStatus'].unique())}")
print(f"Xtrain shape: {Xtrain.shape}, Xtest shape: {Xtest.shape}")
print(f"ytrain positive class rate: {ytrain.mean():.4f}, ytest positive class rate: {ytest.mean():.4f}")
