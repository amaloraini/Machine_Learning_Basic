from flask import Flask, render_template, request, jsonify
import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
import json

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/kmeans')
def kmeans_page():
    return render_template('kmeans.html')

@app.route('/api/kmeans', methods=['POST'])
def kmeans_cluster():
    try:
        data = request.json
        points = np.array(data['points'])
        n_clusters = int(data['clusters'])

        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        labels = kmeans.fit_predict(points)
        centroids = kmeans.cluster_centers_

        return jsonify({
            'labels': labels.tolist(),
            'centroids': centroids.tolist(),
            'inertia': float(kmeans.inertia_)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/text-analysis')
def text_analysis_page():
    return render_template('text_analysis.html')

@app.route('/api/text-similarity', methods=['POST'])
def text_similarity():
    try:
        data = request.json
        texts = data['texts']

        if len(texts) < 2:
            return jsonify({'error': 'Need at least 2 texts'}), 400

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(texts)

        similarity_matrix = cosine_similarity(tfidf_matrix)

        return jsonify({
            'similarity_matrix': similarity_matrix.tolist(),
            'vocabulary': list(vectorizer.vocabulary_.keys())[:20]  # First 20 words
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/logistic-regression')
def logistic_regression_page():
    return render_template('logistic_regression.html')

@app.route('/api/logistic-regression', methods=['POST'])
def logistic_regression_predict():
    try:
        data = request.json
        X_train = np.array(data['X_train'])
        y_train = np.array(data['y_train'])
        X_test = np.array(data['X_test'])

        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)
        score = model.score(X_train, y_train)

        return jsonify({
            'predictions': predictions.tolist(),
            'probabilities': probabilities.tolist(),
            'accuracy': float(score),
            'coefficients': model.coef_.tolist()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/pca')
def pca_page():
    return render_template('pca.html')

@app.route('/api/pca', methods=['POST'])
def pca_transform():
    try:
        data = request.json
        X = np.array(data['data'])
        n_components = int(data.get('n_components', 2))

        pca = PCA(n_components=n_components)
        X_transformed = pca.fit_transform(X)

        return jsonify({
            'transformed_data': X_transformed.tolist(),
            'explained_variance': pca.explained_variance_ratio_.tolist(),
            'components': pca.components_.tolist()
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
