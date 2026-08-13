from documents.loader import DirectoryLoader

def main():
    loader = DirectoryLoader("sample_data")
    docs = loader.load()
    
    print(f"Successfully loaded {len(docs)} documents.\n")
    
    for idx, doc in enumerate(docs, 1):
        print(f"--- Document {idx} ---")
        print(f"Source Metadata: {doc.metadata['source']}")
        print(f"Cleaned Text: {doc.text[:70]}...")  # Print just the beginning
        print()

if __name__ == "__main__":
    main()
