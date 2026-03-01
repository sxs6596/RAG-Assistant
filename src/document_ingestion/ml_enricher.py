"""
Senior AI Engineer ML Layer: Document Clustering & Metadata Enrichment.

This module provides an ML-driven strategy to organize documents into semantic 
clusters before vector storage. This reduces search latency and improves 
retrieval precision by enabling metadata-guided filtering.
"""

import numpy as np
from sklearn.cluster import KMeans
from typing import List, Dict
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

class MLEnricher:
    """
    ML Layer for semantic document partitioning and metadata enrichment.
    """
    def __init__(self, n_clusters: int = 5):
        self.n_clusters = n_clusters
        self.embeddings_model = OpenAIEmbeddings()

    def enrich_documents(self, documents: List[Document]) -> List[Document]:
        """
        Processes documents through a clustering pipeline and enriches metadata.
        
        Steps:
        1. Vectorize document content.
        2. Cluster chunks using K-Means.
        3. Assign semantic labels to clusters.
        4. Update document metadata.
        """
        if not documents:
            return []

        # 1. Generate Embeddings for all chunks
        print(f"[ML Layer] Vectorizing {len(documents)} chunks for clustering...")
        texts = [doc.page_content for doc in documents]
        vectors = self.embeddings_model.embed_documents(texts)
        vectors_np = np.array(vectors)

        # 2. Perform K-Means Clustering
        # We ensure n_clusters isn't larger than the number of documents
        actual_clusters = min(self.n_clusters, len(documents))
        print(f"[ML Layer] Clustering into {actual_clusters} semantic partitions...")
        kmeans = KMeans(n_clusters=actual_clusters, random_state=42, n_init='auto')
        cluster_ids = kmeans.fit_predict(vectors_np)

        # 3. Enrich Metadata
        for i, doc in enumerate(documents):
            cluster_id = int(cluster_ids[i])
            doc.metadata.update({
                "cluster_id": cluster_id,
                "ml_organized": True,
                "semantic_partition": f"Cluster_{cluster_id}"
            })

        print(f"[ML Layer] Metadata enrichment complete.")
        return documents

    def summarize_clusters(self, documents: List[Document], llm) -> Dict[int, str]:
        """
        (Optional) Synthesizes a human-readable topic for each cluster using the LLM.
        This allows the ReAct agent to route queries based on topic metadata.
        """
        clusters = {}
        for doc in documents:
            cid = doc.metadata["cluster_id"]
            if cid not in clusters:
                clusters[cid] = []
            if len(clusters[cid]) < 3: # Just take the first few chunks for summary
                clusters[cid].append(doc.page_content)

        cluster_topics = {}
        print(f"[ML Layer] Synthesizing topic labels for clusters...")
        for cid, snippets in clusters.items():
            context = "\n---\n".join(snippets)
            prompt = f"Given these document snippets, provide a 3-word title for this topic group:\n\n{context}"
            topic = llm.invoke(prompt).content.strip()
            cluster_topics[cid] = topic

        # Add the labels back to metadata
        for doc in documents:
            doc.metadata["topic_label"] = cluster_topics[doc.metadata["cluster_id"]]

        return cluster_topics
