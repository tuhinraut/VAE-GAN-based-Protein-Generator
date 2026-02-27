import pandas as pd
import numpy as np
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
import plotly.graph_objects as go

# Load the data
points = pd.read_csv('data1.csv')
with open('test_annotations.txt', 'r') as f:
    annotations = [line.strip() for line in f]

# Encode the annotations
le = LabelEncoder()
encoded_annotations = le.fit_transform(annotations)

# Train the SVM classifier
svm = SVC(kernel='rbf', decision_function_shape='ovo')
svm.fit(points, encoded_annotations)

# Create a grid of points for the decision boundary
x_min, x_max = points['z_0'].min() - 0.5, points['z_0'].max() + 0.5
y_min, y_max = points['z_1'].min() - 0.5, points['z_1'].max() + 0.5
z_min, z_max = points['z_2'].min() - 0.5, points['z_2'].max() + 0.5
xx, yy, zz = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02),
                         np.arange(z_min, z_max, 0.02))

# Predict the class for each point in the grid
grid = np.c_[xx.ravel(), yy.ravel(), zz.ravel()]
Z = svm.predict(grid)
Z = Z.reshape(xx.shape)

# Create the 3D plot
fig = go.Figure()

# Plot the original points
for i, annotation in enumerate(le.classes_):
    mask = encoded_annotations == i
    fig.add_trace(go.Scatter3d(
        x=points.loc[mask, 'z_0'],
        y=points.loc[mask, 'z_1'],
        z=points.loc[mask, 'z_2'],
        mode='markers',
        name=annotation,
        marker=dict(size=5)
    ))

# Plot the decision boundaries
for i in range(len(le.classes_)):
    fig.add_trace(go.Isosurface(
        x=xx.ravel(),
        y=yy.ravel(),
        z=zz.ravel(),
        value=Z.ravel(),
        isomin=i-0.5,
        isomax=i+0.5,
        opacity=0.1,
        name=f'Boundary {le.classes_[i]}'
    ))

# Set the layout
fig.update_layout(
    scene=dict(
        xaxis_title='z_0',
        yaxis_title='z_1',
        zaxis_title='z_2'
    ),
    title='3D Latent Space with Decision Boundaries',
    autosize=False,
    width=800,
    height=800
)

# Show the plot
fig.show()

# Print the boundary equations
print("Boundary Equations:")
for i, class_name in enumerate(le.classes_):
    print(f"Class {class_name}:")
    support_vectors = svm.support_vectors_
    dual_coef = svm.dual_coef_
    intercept = svm.intercept_
    
    equation = f"f(x) = "
    for j, sv in enumerate(support_vectors):
        coef = dual_coef[0][j]
        equation += f"{coef:.4f} * K(x, {sv}) + "
    equation += f"{intercept[0]:.4f}"
    print(equation)
    print()