import seaborn as sns
import matplotlib.pyplot as plt
# importing the titanic dataset
df = sns.load_dataset("titanic")

# displaying first 10 rows
print(df.head())

# checking for missing values
df.isnull()

# checking missing values in each column
print(df.isnull().sum())

# delete rows or datapoints to handle missing values 
df.shape
print(df.shape)
df.dropna() # This drops all rows even with one missing value

# ----------------------
# MEDIAN VALUE IMPUTATION
# ----------------------

# Create a new column with missing values filled
df['age_mean'] = df['age'].fillna( df['age'].rolling(window=3, min_periods=1).mean())

# Plot histogram of the new column
sns.histplot(df['age_mean'], kde=True)

# Show plot
# plt.show()

# Verify result
# print(df[['age', 'age_mean']].head(20))

# ----------------------
# MEAN VALUE IMPUTATION
# ----------------------
df['age_median'] = df['age'].fillna(df['age'].rolling(window=3, min_periods=1).median())

# Plot histogram of the new column
sns.histplot(df['age_median'], kde=True)

# Show plot
# plt.show()

# Verify result
# print(df[['age','age_mean','age_median']].head(20))

# ----------------------
# MODE VALUE IMPUTATION
# ----------------------

df['age_mode'] = df['age'].fillna(
    df['age'].rolling(window=8, min_periods=1).apply(lambda x: x.mode()[0])
)


# Plot histogram of the new column
sns.histplot(df['age_mode'], kde=True)

# Show plot
# plt.show()

# Verify result
print(df[['age','age_mean','age_median','age_mode']].head(20))
