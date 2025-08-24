import pandas as pd
import os  # For checking if the file exists
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import f1_score  

# File path
file_path = r"../data/processed/hybrid_aml_dataset.csv" 

# Check if file exists
if not os.path.isfile(file_path):
    print(f"Error: File not found at {file_path}")
else:
    # Load CSV, skip bad lines if any
    df = pd.read_csv(file_path, on_bad_lines='skip')
    
    # Display first 10 rows
    print("First 10 rows of the data:")
    print(df.head(10))
    print("\n" + "-"*50 + "\n")
    
    # Dataset info
    print("Dataset Info:")
    print(df.info())
    print("\n" + "-"*50 + "\n")
    
    # Summary statistics
    print("Summary Statistics:")
    print(df.describe())
    print("\n" + "-"*50 + "\n")
    
    # Fraud vs Legit distribution
    if 'targets' in df.columns:
        print("Distribution of Fraud (1) vs Legit (0) Transactions:")
        print(df['targets'].value_counts())
    else:
        print("Error: 'targets' column not found")

    # --- EXPLORATORY DATA ANALYSIS (EDA) ---
    print("\n" + "="*50)
    print("STARTING EXPLORATORY DATA ANALYSIS (EDA)")
    print("="*50)

    # 1. Visualize the Class Imbalance
    plt.figure(figsize=(8, 5))
    df['targets'].value_counts().plot(kind='bar', color=['green', 'red'])
    plt.title('Distribution of Legit (0) vs Fraud (1) Transactions')
    plt.xlabel('Class (0=Legit, 1=Fraud)')
    plt.ylabel('Count')
    plt.xticks(rotation=0)
    plt.savefig('../reports/images/class_distribution.png', dpi=300, bbox_inches='tight') # <- CHANGED
    plt.close() # <- ADDED

    # 2. Check the distribution of a few features for each class
    features_to_plot = ['amount', 'col_0', 'col_1'] # You can change these to your feature names
    for feature in features_to_plot:
        if feature in df.columns:
            plt.figure(figsize=(10, 6))
            plt.hist(df[df['targets'] == 0][feature], alpha=0.7, color='green', label='Legit', density=True, bins=30)
            plt.hist(df[df['targets'] == 1][feature], alpha=0.7, color='red', label='Fraud', density=True, bins=30)
            plt.title(f'Distribution of {feature} by Class')
            plt.xlabel(feature)
            plt.ylabel('Density')
            plt.legend()
            plt.savefig(f'../reports/images/distribution_{feature}.png', dpi=300, bbox_inches='tight') # <- CHANGED
            plt.close() # <- ADDED
        else:
            print(f"Warning: Column '{feature}' not found in dataset.")

    # 3. Calculate and plot a correlation heatmap
    print("\nCalculating correlations...")
    corr_matrix = df.corr()
    plt.figure(figsize=(12, 8))
    sns.heatmap(corr_matrix, cmap='coolwarm', center=0, annot=False)
    plt.title('Correlation Matrix Heatmap')
    plt.tight_layout()
    plt.savefig('../reports/images/correlation_heatmap.png', dpi=300, bbox_inches='tight') # <- CHANGED
    plt.close() # <- ADDED

    # 4. Check the correlation of each feature with the target
    if 'targets' in df.columns:
        print("\nTop 10 features most correlated with 'targets':")
        target_corr = corr_matrix['targets'].drop('targets').sort_values(key=abs, ascending=False)
        print(target_corr.head(10))

    # --- DATA PREPROCESSING & MODELING ---
    print("\n" + "="*50)
    print("STARTING DATA PREPROCESSING & MODELING")
    print("="*50)

    # 1. Drop the redundant and misleading column (if it exists)
    if 'Unnamed: 0' in df.columns:
        df_clean = df.drop(columns=['Unnamed: 0'])
        print("Dropped the 'Unnamed: 0' column.")
    else:
        df_clean = df.copy()
        print("'Unnamed: 0' column not found. Using original dataframe.")

    # 2. Separate Features (X) and Target (y)
    X = df_clean.drop(columns=['targets'])
    y = df_clean['targets']
    print("Separated features (X) and target (y).")

    # 3. Scale the Features
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    print("Scaled the features using StandardScaler.")

    # 4. Split the Data into Training and Testing Sets
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    print("Split the data into training (80%) and testing (20%) sets.")
    print(f"Training set size: {X_train.shape}")
    print(f"Testing set size: {X_test.shape}")

    # 5. Train a Logistic Regression Model
    print("\nTraining a Logistic Regression Model...")
    from sklearn.linear_model import LogisticRegression
    model_lr = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
    model_lr.fit(X_train, y_train)
    print("Model training complete.")

    # 6. Evaluate the Model
    from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

    y_pred_lr = model_lr.predict(X_test)

    print("\nModel Performance (Logistic Regression):")
    print(classification_report(y_test, y_pred_lr))

    # Plot Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_lr)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot()
    plt.savefig('../reports/images/confusion_matrix.png', dpi=300, bbox_inches='tight') # <- CHANGED
    plt.close() # <- ADDED

    # 7. (Optional) Show Feature Importance from the Model
    print("\nTop 10 features by model coefficient (Logistic Regression):")
    # Get the feature names and coefficients
    importance = pd.DataFrame({'feature': X.columns, 'coefficient': model_lr.coef_[0]})
    # Sort by the absolute value of the coefficient and show top 10
    top_10_features = importance.reindex(importance.coefficient.abs().sort_values(ascending=False).index).head(10)
    print(top_10_features)
    
    # --- TRAINING A RANDOM FOREST MODEL ---
    print("\n" + "="*50)
    print("TRAINING A RANDOM FOREST MODEL")
    print("="*50)

    from sklearn.ensemble import RandomForestClassifier
    model_rf = RandomForestClassifier(random_state=42, class_weight='balanced', n_estimators=100)
    model_rf.fit(X_train, y_train)
    print("Random Forest model trained.")

    # Evaluate the Random Forest model
    y_pred_rf = model_rf.predict(X_test)

    print("\nModel Performance (Random Forest):")
    print(classification_report(y_test, y_pred_rf))

    # Compare the two models
    print("\nComparison of F1-Scores for Fraud Class (1):")
    # Calculate the F1-score for Logistic Regression properly instead of using 0.80
    lr_f1 = f1_score(y_test, y_pred_lr, pos_label=1)
    rf_f1 = f1_score(y_test, y_pred_rf, pos_label=1)
    print(f"Logistic Regression: {lr_f1:.3f}")
    print(f"Random Forest: {rf_f1:.3f}")