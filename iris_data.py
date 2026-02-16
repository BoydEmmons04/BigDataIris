from ucimlrepo import fetch_ucirepo

import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Fetch iris
iris = fetch_ucirepo(id=53)

# Features in a pandas data frame, Makes sure that the columns are clean strings, keeps only numeric features
X = iris.data.features.copy()
X.columns = [str(c) for c in X.columns]
X_num =  X.select_dtypes(include="number")

# constucts the correlation matrix for the numeric features
corr_matrix = X_num.corr(method="pearson")

# Display the correlation coefficients rounded
print("Correlation coefficients:")
print(corr_matrix.round(3))

plt.figure(figsize=(7, 5))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, square=True, linewidths=.5)
plt.title('Iris Feature Correlation Heatmap')
plt.tight_layout()
plt.show()

y = iris.data.targets
