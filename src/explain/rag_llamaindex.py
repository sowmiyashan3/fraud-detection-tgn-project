"""LlamaIndex pipeline: the same retrieval and prompt as the LangChain one."""
from llama_index.core import VectorStoreIndex

from src.config import get_setting
from src.explain.pinecone_index import EMBEDDING_MODEL, TEXT_KEY, open_index, upsert_cases
from src.explain.prompts import ANALYST_PROMPT


class LlamaIndexRAG:
    def __init__(self, vector_store, llm, embed_model, k: int = 5):
        index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)
        self.retriever = index.as_retriever(similarity_top_k=k)
        self.llm = llm

    @classmethod
    def from_settings(cls, data, namespace: str) -> "LlamaIndexRAG":
        """Connect to Pinecone and Gemini with the keys from .env."""
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        from llama_index.llms.google_genai import GoogleGenAI
        from llama_index.vector_stores.pinecone import PineconeVectorStore

        llm = GoogleGenAI(
            model=get_setting("GEMINI_MODEL", "gemini-2.5-flash"),
            api_key=get_setting("GOOGLE_API_KEY"),
            temperature=0,
        )
        index = open_index()
        embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
        upsert_cases(index, embed_model.get_text_embedding_batch, data, namespace)
        store = PineconeVectorStore(
            pinecone_index=index, text_key=TEXT_KEY, namespace=namespace
        )
        return cls(store, llm, embed_model)

    def explain(self, description: str, evidence: str) -> str:
        cases = self.retriever.retrieve(description)
        prompt = ANALYST_PROMPT.format(
            context="\n\n".join(case.get_content() for case in cases),
            transaction=description,
            evidence=evidence,
        )
        return str(self.llm.complete(prompt))
