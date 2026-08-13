from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
import numpy as np
from typing import List

class Vectorizer:
    """
    Converts text chunks into dense numerical vectors (embeddings)
    using TF-IDF followed by Truncated SVD dimensionality reduction.
    """
    def __init__(self, target_dimensions: int = 50):
        self.target_dimensions = target_dimensions
        # We use stop_words='english' to ignore common words like 'the', 'is', 'and'
        self.tfidf = TfidfVectorizer(stop_words='english')
        self.svd = None
        self.is_fitted = False
        
    def fit(self, texts: List[str]):
        """
        Learns the vocabulary (TF-IDF) and the dimensionality reduction (SVD).
        Must be called on the corpus before transforming.
        """
        # 1. TF-IDF Step: Learn vocabulary and IDF weights
        tfidf_matrix = self.tfidf.fit_transform(texts)
        n_samples, n_features = tfidf_matrix.shape
        
        # 2. SVD Step: Learn how to reduce the sparse matrix into dense vectors
        # SVD components must be strictly less than n_features and <= n_samples.
        # SVD Step
        # SVD requires dimensions to be smaller than the number of documents.
        # SVD on incredibly small toy datasets mathematically squashes the vectors 
        # so much that distance metrics fail (everything looks equally distant).
        # We will bypass SVD entirely unless we have at least 10 chunks.
        max_possible_components = min(n_samples - 1, n_features - 1)
        actual_components = min(self.target_dimensions, max_possible_components)
        
        if actual_components >= 1 and n_samples >= 10:
            self.svd = TruncatedSVD(n_components=actual_components, random_state=42)
            self.svd.fit(tfidf_matrix)
        else:
            # Bypass SVD for small datasets; just use raw dense TF-IDF vectors
            self.svd = None 
            
        self.is_fitted = True

    def transform(self, texts: List[str]) -> np.ndarray:
        """
        Converts texts into dense vectors (float32, which FAISS requires).
        """
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before transforming.")
            
        # Convert text to sparse TF-IDF vectors using the learned vocabulary
        tfidf_matrix = self.tfidf.transform(texts)
        
        if self.svd is not None:
            # Reduce dimensionality to create dense "embeddings"
            dense_vectors = self.svd.transform(tfidf_matrix)
        else:
            # If dataset was too small for SVD, just use the raw TF-IDF dense array
            dense_vectors = tfidf_matrix.toarray()
            
        # FAISS (our vector database) strictly requires float32 data types
        return dense_vectors.astype(np.float32)
