"""
FAQ Chatbot using a retrieval approach with LlamaIndex.

The user's question is embedded and matched against the FAQ questions; the answer of the closest question is returned
when its cosine similarity clears the threshold. No LLM call is needed to answer. Settings.llm is still set to the
local OpenAI-compatible server (LM Studio by default: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL) so no LlamaIndex
component falls back to the paid OpenAI default.

The vector store is FAISS (persisted in storage/) when faiss imports cleanly, else an in-memory index.
"""

import os
import pandas as pd
import logging
from llama_index.core import Document, VectorStoreIndex, Settings, StorageContext, load_index_from_storage
from llama_index.core.node_parser import SimpleNodeParser
from llama_index.core.retrievers import VectorIndexRetriever

try:  # a faiss build that does not match the installed numpy fails here; fall back to in-memory
    import faiss
    from llama_index.vector_stores.faiss import FaissVectorStore
except Exception:  # pragma: no cover - depends on the environment
    faiss = None
    FaissVectorStore = None

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def l2_to_cosine(distance: float) -> float:
    """FAISS IndexFlatL2 returns squared L2 distance; for unit vectors cosine = 1 - d/2."""
    return 1.0 - distance / 2.0

# Configure logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


class FAQChatbot:
    """
    A RAG-based FAQ chatbot that uses vector similarity to match user queries
    with FAQ questions and returns corresponding answers.
    """
    
    def __init__(self, csv_file_path: str, similarity_threshold: float = 0.7, embed_model=None,
                 index_path: str = "storage", use_faiss: bool = True):
        """
        Initialize the FAQ chatbot with CSV data.

        Args:
            csv_file_path (str): Path to the CSV file containing FAQ data
            similarity_threshold (float): Minimum cosine similarity for answer retrieval
            embed_model: a LlamaIndex embedding model (default: HuggingFace all-MiniLM-L6-v2; tests pass a mock)
            index_path (str): folder of the persisted FAISS index
            use_faiss (bool): False keeps the index in memory and never touches index_path
        """
        self.csv_file_path = csv_file_path
        self.similarity_threshold = similarity_threshold
        self.index_path = index_path
        self.use_faiss = use_faiss and faiss is not None
        self.faq_data = None
        self.index = None
        self.retriever = None

        # Configure LlamaIndex settings
        self._setup_llm_and_embeddings(embed_model)
        
        # Load and process FAQ data
        self._load_faq_data()
        # self._create_vector_index()
        
    def _setup_llm_and_embeddings(self, embed_model=None):
        """Configure LLM and embedding models for LlamaIndex."""
        try:
            from llama_index.llms.openai_like import OpenAILike

            # Local OpenAI-compatible server (LM Studio); built lazily, no call is made here
            llm = OpenAILike(
                model=os.environ.get("LLM_MODEL", "qwen/qwen3-1.7b"),
                api_base=os.environ.get("LLM_BASE_URL", "http://localhost:1234/v1"),
                api_key=os.environ.get("LLM_API_KEY", "lm-studio"),
                is_chat_model=True,
                context_window=8192,
            )
            if embed_model is None:
                from llama_index.embeddings.huggingface import HuggingFaceEmbedding

                embed_model = HuggingFaceEmbedding(model_name=EMBED_MODEL)

            # Set global settings
            Settings.llm = llm
            Settings.embed_model = embed_model
            
            logger.info("LLM and embedding models configured successfully")
            
        except Exception as e:
            logger.error(f"Error setting up LLM and embeddings: {e}")
            raise
        
    def _load_faq_data(self):
        """Load FAQ data from CSV file."""
        try:
            self.faq_data = pd.read_csv(self.csv_file_path)
            
            # Validate CSV structure
            if len(self.faq_data.columns) < 2:
                raise ValueError("CSV file must have at least 2 columns (Question and Answer)")
            
            # Use first two columns as questions and answers
            self.faq_data.columns = ['Question', 'Answer'] + list(self.faq_data.columns[2:])
            
            # Remove rows with empty questions or answers
            self.faq_data = self.faq_data.dropna(subset=['Question', 'Answer'])
            
            logger.info(f"Loaded {len(self.faq_data)} FAQ pairs from {self.csv_file_path}")
            
        except Exception as e:
            logger.error(f"Error loading FAQ data: {e}")
            raise
    
    def _build_documents(self):
        """One Document per FAQ: the question is embedded, the answer travels in metadata."""
        documents = []
        for idx, row in self.faq_data.iterrows():
            answer = str(row['Answer'])
            if len(answer) > 800:  # keep metadata within the node parser limits
                answer = answer[:800] + "..."
            documents.append(Document(
                text=row['Question'],
                metadata={'answer': answer, 'question_id': idx, 'original_question': row['Question']},
            ))
        return documents

    def _create_vector_index(self):
        """Create or load the vector index: persisted FAISS when available, else in memory."""
        node_parser = SimpleNodeParser.from_defaults(chunk_size=2048, chunk_overlap=20)
        if not self.use_faiss:
            self.index = VectorStoreIndex.from_documents(self._build_documents(), transformations=[node_parser])
            self.retriever = VectorIndexRetriever(index=self.index, similarity_top_k=1)
            logger.info("In-memory vector index created")
            return

        index_path = self.index_path
        faiss_index_file = os.path.join(index_path, "faiss_index.index")
        try:
            if os.path.exists(faiss_index_file):
                vector_store = FaissVectorStore(faiss_index=faiss.read_index(faiss_index_file))
                storage_context = StorageContext.from_defaults(vector_store=vector_store, persist_dir=index_path)
                self.index = load_index_from_storage(storage_context)
                self.retriever = VectorIndexRetriever(index=self.index, similarity_top_k=1)
                logger.info(f"FAISS vector index loaded from {index_path}")
                return
        except Exception as e:
            logger.warning(f"Failed to load existing FAISS index: {e}. Creating new index.")

        embedding_dim = 384  # all-MiniLM-L6-v2
        vector_store = FaissVectorStore(faiss_index=faiss.IndexFlatL2(embedding_dim))
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        self.index = VectorStoreIndex.from_documents(
            self._build_documents(), storage_context=storage_context, transformations=[node_parser]
        )
        os.makedirs(index_path, exist_ok=True)
        faiss.write_index(vector_store.client, faiss_index_file)
        self.index.storage_context.persist(persist_dir=index_path)
        self.retriever = VectorIndexRetriever(index=self.index, similarity_top_k=1)
        logger.info(f"FAISS vector index created and saved to {index_path}")

    def _similarity(self, score: float) -> float:
        """Cosine similarity of a retrieved node: FAISS L2 distances are converted, in-memory scores are cosine."""
        return l2_to_cosine(score) if self.use_faiss else score

    def query(self, user_question: str) -> str:
        """
        Process user query and return the most relevant answer.
        
        Args:
            user_question (str): User's question
            
        Returns:
            str: Answer from FAQ or fallback message
        """
        try:
            if not user_question.strip():
                return "Please provide a valid question."
            
            # # Query the vector index
            # retriever = VectorIndexRetriever(
            #     index=self.index,
            #     similarity_top_k=1
            # )
            
            # Create or load index if not already done
            if self.retriever is None:
                logger.info("Retriever not initialized, creating vector index...")
                self._create_vector_index()
                        
            # Double check retriever was created successfully
            if self.retriever is None:
                logger.error("Failed to create retriever")
                return "Sorry, the FAQ system is not properly initialized. Please try again later."
            
            # Use the retriever that was created with the index
            nodes = self.retriever.retrieve(user_question)
            
            if nodes and len(nodes) > 0:
                # Get the most similar node
                best_node = nodes[0]
                
                # Check the cosine similarity against the threshold
                if self._similarity(best_node.score) >= self.similarity_threshold:
                    answer = best_node.node.metadata.get('answer', 'No answer found.')
                    return answer
                else:
                    return f"I couldn't find a relevant answer to your question. Please try rephrasing or contact support for assistance."
            else:
                return "I couldn't find a relevant answer to your question. Please try rephrasing or contact support for assistance."
                
        except Exception as e:
            logger.error(f"Error processing query: {e}", exc_info=True)
            return "Sorry, I encountered an error while processing your question. Please try again."
    
    def get_faq_stats(self) -> dict:
        """
        Get statistics about the loaded FAQ data.
        
        Returns:
            dict: Statistics about FAQ data
        """
        if self.faq_data is not None:
            return {
                'total_faqs': len(self.faq_data),
                'avg_question_length': self.faq_data['Question'].str.len().mean(),
                'avg_answer_length': self.faq_data['Answer'].str.len().mean(),
                'similarity_threshold': self.similarity_threshold
            }
        return {}


def main():
    """Test the FAQ chatbot with sample questions."""

    faqs_file_path = "data/BankFAQs.csv"
    
    try:
        # Initialize chatbot
        print("Initializing FAQ Chatbot...")
        chatbot = FAQChatbot(faqs_file_path, similarity_threshold=0.6)
        
        # Display FAQ stats
        stats = chatbot.get_faq_stats()
        print(f"\nFAQ Statistics: {stats}")
        
        # Test queries
        test_questions = [
            "What is the validity of the OTP?",             # Similar to existing question
            "What is a Personal Greeting?",                 # Similar to greetings question
            "How do I repay my Business Loan?",             # Similar to customer support question
            "What is RTGS?",                                # Similar to NEFT question
            "Do I need a co-applicant for a Housing Loan?"  # Unrelated question
        ]
        
        print("\n" + "="*50)
        print("TESTING FAQ CHATBOT")
        print("="*50)
        
        for question in test_questions:
            print(f"\nQ: {question}")
            answer = chatbot.query(question)
            print(f"A: {answer}")
            print("-" * 50)
    
    except Exception as e:
        print(f"Error: {e}")
        print("Check that data/BankFAQs.csv exists and the embedding model can load.")


if __name__ == "__main__":
    main()