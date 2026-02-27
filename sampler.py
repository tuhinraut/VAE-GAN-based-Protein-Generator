import pandas as pd
import matplotlib.pyplot as plt
import itertools
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import plotly.express as px
import plotly.graph_objects as go

# Load the data
data = pd.read_csv('data1.csv', header=None)
annotations = pd.read_csv('test_annotations.txt', header=None, names=['GO_annotation'])

# Combine data and annotations
data['annotation'] = annotations['GO_annotation']

# Define colors for annotations
unique_annotations = data['annotation'].unique()
colors = {ann: color for ann, color in zip(unique_annotations, ['r', 'g', 'b', 'c'])}

# Generate all combinations of two columns
combinations = list(itertools.combinations(data.columns[:-1], 2))

# Create scatter plots
fig, axs = plt.subplots(2, 5, figsize=(20, 8))
axs = axs.ravel()

for ax, (x_col, y_col) in zip(axs, combinations):
    for ann_val, ann_color in colors.items():
        mask = data['annotation'] == ann_val
        ax.scatter(data.loc[mask, x_col], data.loc[mask, y_col], c=ann_color, label=f'Annotation {ann_val}', alpha=0.5)
    ax.set_xlabel(f'Column {x_col}')
    ax.set_ylabel(f'Column {y_col}')
    ax.legend()

plt.tight_layout()
plt.savefig('scatter_plots.png')
plt.close()

# Define features and target
X = data.iloc[:, :-1]
y = data['annotation']

# Encode the target variable
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Scale the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train logistic regression model
model = LogisticRegression(multi_class='ovr', solver='liblinear')
model.fit(X_train_scaled, y_train)

# Function to sample a point and predict its annotation
def sample_and_predict():
    # Sample a random point in the 3D space
    sample_point = np.random.uniform(low=X.min().values, high=X.max().values, size=(1, X.shape[1]))
    sample_point_scaled = scaler.transform(sample_point)
    
    # Predict the annotation
    prediction = model.predict(sample_point_scaled)
    predicted_annotation = le.inverse_transform(prediction)
    
    return sample_point, predicted_annotation

# Example usage
sample_point, predicted_annotation = sample_and_predict()
print(f'Sampled Point: {sample_point}')
print(f'Predicted Annotation: {predicted_annotation}')

# Create 2D scatter plots for all combinations of 2 dimensions
dimensions = X.columns
for i in range(len(dimensions)):
    for j in range(i + 1, len(dimensions)):
        dim1 = dimensions[i]
        dim2 = dimensions[j]
        
        # Train logistic regression model on the 2D data
        X_2d = X_train[[dim1, dim2]]
        X_2d_scaled = scaler.fit_transform(X_2d)
        model_2d = LogisticRegression(penalty='l2', solver='liblinear', multi_class='ovr')
        model_2d.fit(X_2d_scaled, y_train)
        
        # Create a mesh grid for plotting decision boundaries
        x_min, x_max = X_2d[dim1].min() - 1, X_2d[dim1].max() + 1
        y_min, y_max = X_2d[dim2].min() - 1, X_2d[dim2].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                             np.arange(y_min, y_max, 0.1))
        Z = model_2d.predict(scaler.transform(np.c_[xx.ravel(), yy.ravel()]))
        Z = Z.reshape(xx.shape)
        
        # Plot the points and decision boundaries
        fig = px.scatter(data, x=dim1, y=dim2, color='annotation', labels={'color': 'Annotations'})
        fig.add_trace(go.Contour(x=xx[0], y=yy[:, 0], z=Z, showscale=False, opacity=0.3, colorscale='Viridis'))
        
        # Add labels for the regions
        unique_labels = np.unique(Z)
        for label in unique_labels:
            mask = Z == label
            x_center = xx[mask].mean()
            y_center = yy[mask].mean()
            fig.add_trace(go.Scatter(
                x=[x_center], y=[y_center],
                text=[le.inverse_transform([label])[0]],
                mode='text',
                showlegend=False
            ))
        
        fig.update_layout(title=f'2D Scatter Plot with Logistic Regression Boundaries ({dim1} vs {dim2})')
        fig.write_image(f'scatter_plot_{dim1}_vs_{dim2}.png')
