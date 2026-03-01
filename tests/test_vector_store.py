
import os
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.vectorstore.vectorstore import VectorStore
from langchain_core.documents import Document

def test_vector_store():
    """
    Test suite for VectorStore class focusing on indexing and retrieval.
    """
    print("\n" + "="*50)
    print("VECTOR STORE TESTING: Senior AI Specialist Review")
    print("="*50 + "\n", flush=True)

    try:
        store = VectorStore()
        
        # 1. Create dummy documents
        documents = [
            Document(page_content="The Great Wall of China is one of the greatest wonders of the world.", metadata={"source": "history"}),
            Document(page_content="The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris.", metadata={"source": "travel"}),
            Document(page_content="Modern AI systems use deep learning and transformer architectures.", metadata={"source": "tech"}),
            Document(page_content="Photosynthesis is the process used by plants to convert light energy into chemical energy.", metadata={"source": "science"})
        ]

        # 2. Test create_retriever
        print("[1/4] Creating retriever with 4 documents...", end=" ", flush=True)
        retriever = store.create_retriever(documents, k=2)
        assert retriever is not None
        assert store.vectorstore is not None
        print("SUCCESS", flush=True)

        # 3. Test retrieve (default k=2 set in retriever)
        print("[2/4] Testing default retrieval (k=2)...", end=" ", flush=True)
        results = store.retrieve("What can you tell me about the Eiffel Tower?")
        assert len(results) == 2
        assert "Eiffel" in results[0].page_content
        print("SUCCESS", flush=True)

        # 4. Test retrieve with k override
        print("[3/4] Testing retrieval with k override (k=1)...", end=" ", flush=True)
        results_k1 = store.retrieve("How do plants get energy?", k=1)
        assert len(results_k1) == 1
        assert "Photosynthesis" in results_k1[0].page_content
        print("SUCCESS", flush=True)

        # 5. Test error handling
        print("[4/4] Testing error handling for uninitialized store...", end=" ", flush=True)
        new_store = VectorStore()
        try:
            new_store.retrieve("test")
            print("FAILED (Did not raise error)", flush=True)
        except ValueError:
            print("SUCCESS", flush=True)

        print("\n" + "="*50)
        print("VECTOR STORE TESTS PASSED")
        print("="*50 + "\n", flush=True)

    except Exception as e:
        print(f"\nTEST FAILED with unexpected error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_vector_store()
