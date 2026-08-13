from documents.loader import DirectoryLoader
from documents.chunker import TextChunker
from retrieval.vectorizer import Vectorizer
from retrieval.index import VectorIndex
from evaluation.dataset import EVALUATION_DATA

def main():
    print("--- Phase 6: Retrieval Evaluation ---\n")
    
    # 1. Setup the Retrieval Pipeline
    loader = DirectoryLoader("sample_data")
    docs = loader.load()
    
    chunker = TextChunker(chunk_size=500, overlap=80)
    chunks = chunker.chunk_documents(docs)
    
    vectorizer = Vectorizer(target_dimensions=50)
    index = VectorIndex(vectorizer=vectorizer)
    index.build_index(chunks)
    
    # 2. Evaluate
    top_1_correct = 0
    top_3_correct = 0
    total = len(EVALUATION_DATA)
    
    print("Evaluating 12 questions...\n")
    for item in EVALUATION_DATA:
        query = item["question"]
        expected = item["expected_source"]
        
        # We retrieve the Top-3 chunks
        results = index.search(query, top_k=3)
        retrieved_sources = [doc.metadata["source"] for doc, _ in results]
        
        is_top_1 = len(retrieved_sources) > 0 and retrieved_sources[0] == expected
        is_top_3 = expected in retrieved_sources
        
        if is_top_1:
            top_1_correct += 1
        if is_top_3:
            top_3_correct += 1
            
        # Log failures for investigation
        if not is_top_1:
            print(f"FAILED TOP-1: '{query}'")
            print(f"  Expected: {expected}")
            print(f"  Retrieved: {retrieved_sources}\n")
            
    print("--- Results ---")
    print(f"Top-1 Accuracy: {top_1_correct}/{total} ({(top_1_correct/total)*100:.1f}%)")
    print(f"Top-3 Accuracy: {top_3_correct}/{total} ({(top_3_correct/total)*100:.1f}%)")

if __name__ == "__main__":
    main()
