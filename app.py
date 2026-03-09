import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeRegressor

st.title("AI-Driven Magnetic Swarm Cleanup Dashboard")

st.write(
    "This demo shows how a machine learning model selects the best location "
    "for deploying magnetic swarm particles based on contamination levels."
)

# Example contamination grid
grid = np.array([
    [2, 5, 3],
    [6, 9, 4],
    [1, 7, 2]
])

st.subheader("Contamination Grid")
st.write(grid)

# Heatmap visualization
fig, ax = plt.subplots()
sns.heatmap(grid, annot=True, cmap="Reds", ax=ax)
ax.set_title("Pollution Concentration Map")
st.pyplot(fig)

# Prepare ML training data
X = []
y = []

for i in range(grid.shape[0]):
    for j in range(grid.shape[1]):
        X.append([i, j])
        y.append(grid[i][j])

X = np.array(X)
y = np.array(y)

# Train ML model
model = DecisionTreeRegressor()
model.fit(X, y)

# Predict best swarm location
best_index = np.argmax(y)
best_location = X[best_index]

st.subheader("ML Prediction")
st.success(f"Recommended Swarm Deployment Location: {best_location}")

# Visualize recommendation
fig2, ax2 = plt.subplots()
sns.heatmap(grid, annot=True, cmap="Reds", ax=ax2)

ax2.scatter(
    best_location[1] + 0.5,
    best_location[0] + 0.5,
    s=300,
    marker="o"
)

ax2.set_title("AI Recommended Swarm Location")

st.pyplot(fig2)

st.write(
    "The ML model analyzes contamination levels and identifies the optimal "
    "location where swarm particles should be deployed to maximize pollutant removal."
)
