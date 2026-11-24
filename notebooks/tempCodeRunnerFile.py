print("\n10. Data quality checks")

print("Missing cells:", int(df.isnull().sum().sum()))
print("Duplicate rows:", int(df.duplicated().sum()))

if TARGET in df.columns:
    print("Missing target values:", int(df[TARGET].isnull().sum()))

    print("\nValues in the target column:")
    print(df[TARGET].value_counts(dropna=False))

print("\nUnique values per column:")
print(df.nunique().sort_values())



# Common columns in the UCI CDC Diabetes Health Indicators dataset
candidate_features = [
    "BMI",
    "Age",
    "HighBP",
    "HighChol",
    "PhysActivity",
    "GenHlth"
]

available_features = [
    col for col in candidate_features if col in df.columns
]

if available_features:
    df[available_features].hist(
        bins=20,
        figsize=(12, 8),
        edgecolor="black"
    )

    plt.suptitle("Distributions of Selected Health Indicators")
    plt.tight_layout()
    plt.show()
else:
    print("None of the expected feature columns were found.")
