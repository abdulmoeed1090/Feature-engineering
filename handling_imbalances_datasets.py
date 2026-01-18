import pandas as pd
import seaborn as sns

# Majority class (Class 0)
class_0 = pd.DataFrame({
    'age': [25, 30, 35, 40, 45],
    'income': [50000, 60000, 70000, 80000, 90000],
    'education': ['Bachelor', 'Master', 'PhD', 'Bachelor', 'Master'],
    'target': [0] * 5          # majority class
})

# Minority class (Class 1)
class_1 = pd.DataFrame({
    'age': [22, 28],
    'income': [40000, 50000],
    'education': ['Bachelor', 'Master'],
    'target': [1] * 2          # minority class
})

# Combine datasets
df = pd.concat([class_0, class_1], ignore_index=True)

print(df)

# --------------------
# UP SAMPLING MINORITY
# --------------------


df_minority=df[df.target==1]
df_majority=df[df.target==0]

from sklearn.utils import resample
df_minority_upsampled=resample(df_minority,replace=True,
         n_samples=len(df_majority),
         random_state=42)

df_upsampled = pd.concat([df_majority,df_minority_upsampled],ignore_index=True)
print("up sampled to 5",df_upsampled['target'].value_counts())



# --------------------
# DOWN SAMPLING MAJORITY
# --------------------


df_minority=df[df.target==1]
df_majority=df[df.target==0]


from sklearn.utils import resample
df_minority_downsampled=resample(df_majority,replace=True,
         n_samples=len(df_minority),
         random_state=42)

df_downsampled = pd.concat([df_minority,df_minority_downsampled],ignore_index=True)
print("down sampled to 2",df_downsampled['target'].value_counts())

