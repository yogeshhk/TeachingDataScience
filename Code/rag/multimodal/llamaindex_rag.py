"""
Multi-modal RAG System using LlamaIndex

This module implements a Retrieval Augmented Generation system that can handle
text, table, image, and code content. It uses LlamaIndex for vector storage and retrieval,
and integrates with specialized agents for different content types.
"""

import logging
from typing import List, Dict, Any, Optional, Union, Tuple
import json
import base64
from io import BytesIO
import sqlite3
import tempfile
import os

from llama_index.core import VectorStoreIndex, Document, Settings
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.vector_stores import SimpleVectorStore
from llama_index.core.storage.storage_context import StorageContext
from llama_index.core.retrievers import VectorIndexRetriever
from llama_index.core.query_engine import RetrieverQueryEngine
from llama_index.core.schema import NodeWithScore

import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from docling_parsing import BaseChunk, TextChunk, TableChunk, ImageChunk, CodeChunk, ChunkType
from llm_config import clean_reply, make_llamaindex_llm
from table_agent import TableQueryAgent

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultiModalRAG:
    """
    Multi-modal Retrieval Augmented Generation system using LlamaIndex.
    
    Handles different content types (text, tables, images, code) with specialized
    processing and uses embedding-based retrieval for finding relevant content.
    """
    
    def __init__(self, 
                 embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 llm_model_name: Optional[str] = None,
                 device: str = "auto",
                 llm=None):
        """
        Initialize the Multi-modal RAG system.
        
        Args:
            embedding_model_name: HuggingFace model name for embeddings
            llm_model_name: chat model id on the OpenAI-compatible server (default: LLM_MODEL, LM Studio)
            llm: an already built LlamaIndex LLM (tests pass a mock)
            device: Device to run models on
        """
        self.device = self._get_device(device)
        
        # Initialize embedding model
        self.embedding_model = HuggingFaceEmbedding(
            model_name=embedding_model_name,
            device=self.device
        )
        
        # Set global embedding model for LlamaIndex
        Settings.embed_model = self.embedding_model
        
        # LLM for response generation and table SQL: OpenAI-compatible server (LM Studio by default)
        self.llm = llm or make_llamaindex_llm(model=llm_model_name, temperature=0.3, max_tokens=1000)
        Settings.llm = self.llm

        # Specialized agents
        self.table_agent = TableQueryAgent(generate=lambda prompt: self.llm.complete(prompt).text)

        # Storage for chunks and index
        self.chunks: List[BaseChunk] = []
        self.vector_index: Optional[VectorStoreIndex] = None
        self.retriever: Optional[VectorIndexRetriever] = None
        
        logger.info("Multi-modal RAG system initialized")
    
    def _get_device(self, device: str) -> str:
        """Determine the appropriate device for model inference."""
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device
    
    def ingest_chunks(self, chunks: List[BaseChunk]):
        """
        Ingest chunks into the RAG system and create vector index.
        
        Args:
            chunks: List of parsed chunks from document
        """
        logger.info(f"Ingesting {len(chunks)} chunks into RAG system")
        
        self.chunks = chunks
        
        # Create LlamaIndex documents from chunk descriptions
        documents = []
        for chunk in chunks:
            # Use description as the main text for embedding
            document = Document(
                text=chunk.description,
                metadata={
                    'chunk_id': chunk.chunk_id,
                    'chunk_type': chunk.chunk_type.value,
                    'source_page': chunk.source_page,
                    # 'bbox': chunk.bbox,
                    # Store actual content based on chunk type
                    'content': self._serialize_chunk_content(chunk)
                }
            )
            documents.append(document)
        
        # Create vector store and index
        vector_store = SimpleVectorStore()
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        self.vector_index = VectorStoreIndex.from_documents(
            documents, 
            storage_context=storage_context
        )
        
        # Create retriever
        self.retriever = VectorIndexRetriever(
            index=self.vector_index,
            similarity_top_k=3
        )
        
        logger.info("Chunks successfully ingested and indexed")
    
    def _serialize_chunk_content(self, chunk: BaseChunk) -> Dict[str, Any]:
        """Serialize chunk content for metadata storage."""
        if isinstance(chunk, TextChunk):
            return {'text_content': chunk.text_content}
        elif isinstance(chunk, TableChunk):
            return {
                'table_data': chunk.table_data,
                'headers': chunk.headers,
                'table_html': chunk.table_html
            }
        elif isinstance(chunk, ImageChunk):
            return {
                'image_base64': chunk.image_base64,
                'image_format': chunk.image_format,
                'width': chunk.width,
                'height': chunk.height
            }
        elif isinstance(chunk, CodeChunk):
            return {
                'code_content': chunk.code_content,
                'programming_language': chunk.programming_language
            }
        else:
            return {}
    
    def query(self, query_text: str) -> str:
        """
        Process a query and return the generated response.
        
        Args:
            query_text: Natural language query
            
        Returns:
            Generated response based on retrieved context
        """
        if not self.retriever:
            raise ValueError("No chunks have been ingested. Call ingest_chunks() first.")
        
        logger.info(f"Processing query: {query_text}")
        
        # Retrieve relevant chunks
        retrieved_nodes = self.retriever.retrieve(query_text)
        
        # Process retrieved content based on chunk types
        context_parts = []
        for node_with_score in retrieved_nodes:
            context = self._process_retrieved_node(node_with_score, query_text)
            if context:
                context_parts.append(context)
        
        # Combine all context
        full_context = "\n\n".join(context_parts)
        
        # Generate response using LLM
        response = self._generate_response(query_text, full_context)
        
        logger.info("Query processing completed")
        return response
    
    def _process_retrieved_node(self, node_with_score: NodeWithScore, query: str) -> str:
        """
        Process a retrieved node based on its chunk type.
        
        Args:
            node_with_score: Retrieved node with similarity score
            query: Original query text
            
        Returns:
            Processed content as context string
        """
        node = node_with_score.node
        metadata = node.metadata
        chunk_type = metadata.get('chunk_type')
        content = metadata.get('content', {})
        
        logger.debug(f"Processing {chunk_type} chunk with score: {node_with_score.score}")
        
        try:
            if chunk_type == ChunkType.TEXT.value:
                # For text chunks, return the actual text content
                return f"Text Content:\n{content.get('text_content', '')}"
            
            elif chunk_type == ChunkType.TABLE.value:
                # For table chunks, use table query agent
                table_chunk = self._reconstruct_table_chunk(metadata, content)
                table_result = self.table_agent.query_table(table_chunk, query)
                return f"Table Data:\n{table_result}"
            
            elif chunk_type == ChunkType.IMAGE.value:
                # For image chunks, return description and metadata
                image_info = f"Image Description: {node.text}\n"
                if content.get('width') and content.get('height'):
                    image_info += f"Dimensions: {content['width']}x{content['height']}\n"
                if content.get('image_format'):
                    image_info += f"Format: {content['image_format']}\n"
                return f"Image Content:\n{image_info}"
            
            elif chunk_type == ChunkType.CODE.value:
                # For code chunks, return the actual code
                code_content = content.get('code_content', '')
                language = content.get('programming_language', 'unknown')
                return f"Code Content ({language}):\n```{language}\n{code_content}\n```"
            
        except Exception as e:
            logger.warning(f"Error processing {chunk_type} chunk: {e}")
            return f"Content Description: {node.text}"
        
        return f"Content Description: {node.text}"
    
    def _reconstruct_table_chunk(self, metadata: Dict, content: Dict) -> TableChunk:
        """Reconstruct TableChunk from metadata and content."""
        return TableChunk(
            chunk_id=metadata['chunk_id'],
            table_data=content.get('table_data', []),
            headers=content.get('headers', []),
            table_html=content.get('table_html'),
            num_rows=len(content.get('table_data', [])),
            num_cols=len(content.get('headers', [])),
            source_page=metadata.get('source_page'),
            # bbox=metadata.get('bbox')
        )
    
    def _generate_response(self, query: str, context: str) -> str:
        """
        Generate response using LLM with retrieved context.
        
        Args:
            query: Original user query
            context: Retrieved and processed context
            
        Returns:
            Generated response
        """
        # Create prompt for response generation
        prompt = f"""Based on the following context, answer the user's question comprehensively and accurately.

Context:
{context}

Question: {query}

Answer:"""

        try:
            response = clean_reply(self.llm.complete(prompt + " /no_think").text)
            if not response or len(response) < 10:
                response = self._generate_fallback_response(query, context)
            return response
        except Exception as e:
            logger.error(f"Response generation failed: {e}")
            return self._generate_fallback_response(query, context)

    def _generate_fallback_response(self, query: str, context: str) -> str:
        """Generate fallback response when LLM fails."""
        if not context.strip():
            return "I couldn't find relevant information to answer your question."
        
        # Simple extractive summary
        context_lines = context.split('\n')
        relevant_lines = [line for line in context_lines if line.strip()][:5]
        
        response = f"Based on the available information:\n\n"
        response += '\n'.join(relevant_lines)
        
        return response
    
    def get_chunk_by_id(self, chunk_id: str) -> Optional[BaseChunk]:
        """Retrieve a specific chunk by its ID."""
        for chunk in self.chunks:
            if chunk.chunk_id == chunk_id:
                return chunk
        return None
    
    def get_chunks_by_type(self, chunk_type: ChunkType) -> List[BaseChunk]:
        """Retrieve all chunks of a specific type."""
        return [chunk for chunk in self.chunks if chunk.chunk_type == chunk_type]
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about ingested chunks."""
        if not self.chunks:
            return {"total_chunks": 0}
        
        type_counts = {}
        for chunk in self.chunks:
            chunk_type = chunk.chunk_type.value
            type_counts[chunk_type] = type_counts.get(chunk_type, 0) + 1
        
        return {
            "total_chunks": len(self.chunks),
            "chunk_types": type_counts,
            "indexed": self.vector_index is not None
        }


class RAGPipeline:
    """
    Complete RAG pipeline that combines document parsing and retrieval.
    """
    
    def __init__(self, 
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 llm_model: Optional[str] = None):
        """
        Initialize the complete RAG pipeline.
        
        Args:
            embedding_model: Model name for embeddings
            llm_model: chat model id (default: LLM_MODEL, LM Studio)
        """
        from docling_parsing import DoclingParser
        
        self.parser = DoclingParser()
        self.rag_system = MultiModalRAG(
            embedding_model_name=embedding_model,
            llm_model_name=llm_model
        )
        
        logger.info("RAG Pipeline initialized")
    
    def process_document(self, document_path: str) -> Dict[str, Any]:
        """
        Process a document end-to-end: parse, ingest, and prepare for querying.
        
        Args:
            document_path: Path to document file
            
        Returns:
            Processing statistics
        """
        logger.info(f"Processing document: {document_path}")
        
        # Parse document
        chunks = self.parser.parse_document(document_path)
        
        # Ingest into RAG system
        self.rag_system.ingest_chunks(chunks)
        
        # Return statistics
        stats = self.rag_system.get_statistics()
        logger.info(f"Document processing completed: {stats}")
        
        return stats
    
    def query_document(self, query: str) -> str:
        """
        Query the processed document.
        
        Args:
            query: Natural language query
            
        Returns:
            Generated response
        """
        return self.rag_system.query(query)
    
    def get_document_info(self) -> Dict[str, Any]:
        """Get information about the processed document."""
        return self.rag_system.get_statistics()


if __name__ == "__main__":
    # Example usage
    try:
        # Initialize RAG pipeline
        pipeline = RAGPipeline()
        
        # Process a document
        document_path = "data/SampleReport.pdf"
        if os.path.exists(document_path):
            stats = pipeline.process_document(document_path)
            print(f"Document processed successfully: {stats}")
            
            # Example queries
            queries = [
                "What is this document about?",
                "Show me any tables in the document",
                "What images are included?",
                "Is there any code in the document?"
            ]
            
            for query in queries:
                print(f"\nQuery: {query}")
                response = pipeline.query_document(query)
                print(f"Response: {response}")
                
        else:
            print("Please provide a valid document path for testing.")
            
            # Demonstrate with mock data
            from docling_parsing import TextChunk, TableChunk
            
            mock_chunks = [
                TextChunk(
                    chunk_id="text_1",
                    text_content="This is a sample text about machine learning.",
                    description="Text discussing machine learning concepts and applications."
                ),
                TableChunk(
                    chunk_id="table_1",
                    table_data=[["Alice", 25], ["Bob", 30]],
                    headers=["Name", "Age"],
                    description="Table containing person names and their ages."
                )
            ]
            
            # Test RAG system directly
            rag = MultiModalRAG()
            rag.ingest_chunks(mock_chunks)
            
            response = rag.query("Tell me about the people in the data")
            print(f"Mock data response: {response}")
            
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        print(f"Error: {e}")
