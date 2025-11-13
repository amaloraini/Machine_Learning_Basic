# Machine Learning Web Application

A simple, interactive web application that demonstrates fundamental machine learning algorithms using Flask and scikit-learn.

## Features

### 1. K-Means Clustering
- Interactive canvas to add data points
- Visualize how K-means groups similar points together
- Adjust the number of clusters
- See clustering results in real-time

### 2. Text Analysis
- Compare multiple text documents
- Uses TF-IDF (Term Frequency-Inverse Document Frequency)
- Calculate cosine similarity between texts
- Visual similarity matrix

### 3. Logistic Regression
- Create training data by clicking on canvas
- Left-click for Class 0, Right-click for Class 1
- Train a binary classifier
- Test predictions on random points

### 4. PCA (Principal Component Analysis)
- Reduce high-dimensional data to 2D
- Visualize dimensionality reduction
- See explained variance ratios
- Compare original vs. reduced data

## Installation

1. Install the required dependencies:
```bash
pip install -r requirements.txt
```

## Running the Application

1. Start the Flask server:
```bash
python app.py
```

2. Open your web browser and navigate to:
```
http://localhost:5000
```

3. The home page will display cards for each ML algorithm demo. Click on any card to try it out!

## How to Use

### K-Means Clustering
1. Click on the canvas to add points
2. Set the number of clusters
3. Click "Run K-Means" to see the clustering
4. Centroids are shown as larger circles

### Text Analysis
1. Enter 2-3 text documents in the text areas
2. Click "Analyze Similarity"
3. View the similarity matrix (values closer to 1.0 mean more similar texts)

### Logistic Regression
1. Left-click to add Class 0 points (red)
2. Right-click to add Class 1 points (blue)
3. Click "Add Random Test Points"
4. Click "Train Model" to see predictions

### PCA
1. Set the original dimensions and number of points
2. Click "Generate & Apply PCA"
3. Compare the original data (first 2 dimensions) with PCA-reduced data
4. View explained variance ratios

## Technology Stack

- **Backend**: Flask (Python web framework)
- **ML Library**: scikit-learn
- **Frontend**: HTML5, CSS3, JavaScript (vanilla)
- **Data Processing**: NumPy

## API Endpoints

- `GET /` - Home page
- `GET /kmeans` - K-Means clustering page
- `POST /api/kmeans` - Run K-Means algorithm
- `GET /text-analysis` - Text analysis page
- `POST /api/text-similarity` - Calculate text similarity
- `GET /logistic-regression` - Logistic regression page
- `POST /api/logistic-regression` - Train and predict
- `GET /pca` - PCA page
- `POST /api/pca` - Apply PCA transformation

## Development

The application runs in debug mode by default on `http://0.0.0.0:5000`. The server will automatically reload when you make changes to the code.

## Notes

- All visualizations are rendered using HTML5 Canvas
- No external charting libraries required
- Responsive design for different screen sizes
- Clean, modern UI with gradient backgrounds
