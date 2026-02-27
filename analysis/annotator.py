import pandas as pd
import plotly.express as px

# Load the annotated points from the CSV file
annotated_points_df = pd.read_csv('annotated_points.csv')  # Replace with your actual file path

# Create a 3D scatter plot using Plotly
fig = px.scatter_3d(
    annotated_points_df,
    x='z_0',
    y='z_1',
    z='z_2',
    color='GO_annotation',
    title='3D Scatter Plot of Annotated Points',
    labels={'z_0': 'Z_0', 'z_1': 'Z_1', 'z_2': 'Z_2', 'GO_annotation': 'GO Annotation'}
)

# Show the plot
fig.show()

# Save the plot as an HTML file
fig.write_html('annotated_points_plot.html')
