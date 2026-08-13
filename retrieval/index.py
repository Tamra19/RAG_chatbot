import faiss
from typing import List, Tuple
from documents.models import Document
from .vectorizer import Vectorizer

class VectorIndex:
    """
    Manages the FAISS vector database, vector insertion, and similarity search.
    """
    def __init__(self, vectorizer: Vectorizer):
        self.vectorizer = vectorizer
        self.index = None
        self.documents = []  # Maps FAISS integer indices back to our Document objects

    def build_index(self, documents: List[Document]):
        """
        Vectorizes the documents and inserts them into the FAISS index.
        """
        if not documents:
            raise ValueError("No documents provided to build the index.")
            
        self.documents = documents
        texts = [doc.text for doc in documents]
        
        # 1. Fit the vectorizer on the corpus (learn vocabulary and SVD)
        self.vectorizer.fit(texts)
        
        # 2. Transform the corpus into dense vectors
        vectors = self.vectorizer.transform(texts)
        
        # 3. Initialize FAISS index
        # IndexFlatL2 uses Euclidean distance (L2 norm) to measure similarity between vectors
        dimension = vectors.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        
        # 4. Insert vectors into the index
        self.index.add(vectors)

    def search(self, query: str, top_k: int = 3) -> List[Tuple[Document, float]]:
        """
        Searches the index for the most similar chunks to the query.
        Returns a list of tuples: (Document, distance_score)
        """
        if self.index is None or self.index.ntotal == 0:
            raise RuntimeError("Index is empty. Call build_index first.")
            
        # Edge case: Empty queries shouldn't crash the search
        if not query.strip():
            return []
            
        # 1. Query Transformation
        # We MUST apply the exact same transformation (same vocabulary/SVD) to the query 
        # as we did to the documents, otherwise they won't share the same coordinate space.
        query_vector = self.vectorizer.transform([query])
        
        # 2. Perform Top-K Similarity Search
        actual_k = min(top_k, self.index.ntotal)
        
        # FAISS returns two arrays: 
        # D contains the distances (scores), I contains the integer indices of the matches
        distances, indices = self.index.search(query_vector, actual_k)
        
        # 3. Metadata Mapping
        # Convert the integer indices back into our original Document objects
        results = []
        for i, idx in enumerate(indices[0]):
            if idx != -1:  # FAISS returns -1 if there are not enough matches
                doc = self.documents[idx]
                distance = distances[0][i]
                results.append((doc, float(distance)))
                
        return results
