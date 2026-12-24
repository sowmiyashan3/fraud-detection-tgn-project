"""LangChain pipeline: retrieve similar fraud cases, then ask Gemini for an analysis."""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate

from src.config import get_setting
from src.explain.pinecone_index import EMBEDDING_MODEL, TEXT_KEY, open_index, upsert_cases
from src.explain.prompts import ANALYST_PROMPT


class LangChainRAG:
    def __init__(self, vectorstore, llm, k: int = 5):
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": k})
        self.chain = PromptTemplate.from_template(ANALYST_PROMPT) | llm | StrOutputParser()

    @classmethod
    def from_settings(cls, data, namespace: str) -> "LangChainRAG":
        """Connect to Pinecone and Gemini with the keys from .env."""
        from langchain_google_genai import ChatGoogleGenerativeAI
        from langchain_huggingface import HuggingFaceEmbeddings
        from langchain_pinecone import PineconeVectorStore

        llm = ChatGoogleGenerativeAI(
            model=get_setting("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=get_setting("GOOGLE_API_KEY"),
            temperature=0,
        )
        index = open_index()
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        upsert_cases(index, embeddings.embed_documents, data, namespace)
        store = PineconeVectorStore(
            index=index, embedding=embeddings, text_key=TEXT_KEY, namespace=namespace
        )
        return cls(store, llm)

    def explain(self, description: str, evidence: str) -> str:
        cases = self.retriever.invoke(description)
        return self.chain.invoke({
            "context": "\n\n".join(case.page_content for case in cases),
            "transaction": description,
            "evidence": evidence,
        })
