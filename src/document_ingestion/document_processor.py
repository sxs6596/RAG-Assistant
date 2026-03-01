
import os 
from pathlib import Path
from dotenv import load_dotenv 
from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader, PyPDFDirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from typing import List, Dict, Union
from langchain_core.documents import Document

load_dotenv()

class DocumentProcessor: 
    """
    A processor class for handling document ingestion from various sources.

    This class provides functionality to load documents from PDFs, directories,
    web URLs, and text files, and prepares them for further processing in a RAG pipeline.
    """

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize the DocumentProcessor with chunking parameters.

        Args:
            chunk_size (int): The maximum size of each text chunk.
            chunk_overlap (int): The number of characters to overlap between chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap
        )

    def load_pdf(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load a single PDF document.

        Args:
            file_path (Union[str, Path]): The path to the PDF file.

        Returns:
            List[Document]: A list of loaded Document objects.
        """
        loader = PyPDFLoader(str(file_path))
        return loader.load()

    def load_directory(self, directory_path: Union[str, Path]) -> List[Document]:
        """
        Load all PDF documents from a specified directory.

        Args:
            directory_path (Union[str, Path]): The path to the directory.

        Returns:
            List[Document]: A list of Document objects from all PDFs in the directory.
        """
        loader = PyPDFDirectoryLoader(str(directory_path))
        return loader.load()
    
    def load_url(self, url: str) -> List[Document]:
        """
        Load content from a web URL.

        Args:
            url (str): The URL to load.

        Returns:
            List[Document]: A list containing the loaded web content as a Document.
        """
        loader = WebBaseLoader(url)
        return loader.load()

    def load_txt(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load content from a text file.

        Args:
            file_path (Union[str, Path]): The path to the text file.

        Returns:
            List[Document]: A list containing the text file content as a Document.
        """
        loader = TextLoader(str(file_path))
        return loader.load()

    def load_documents(self, sources: List[str]) -> List[Document]:
        """
        Load documents from a list of various sources.

        This method identifies if a source is a directory, PDF, text file, or URL
        and uses the appropriate loader.

        Args:
            sources (List[str]): A list of file paths, directory paths, or URLs.

        Returns:
            List[Document]: A combined list of all loaded Document objects.

        Raises:
            ValueError: If an unsupported file type is encountered.
        """
        documents = [] 
        for source in sources:
            if Path(source).is_dir():
                documents.extend(self.load_directory(source))
            elif source.endswith(".pdf"):
                documents.extend(self.load_pdf(source))
            elif source.endswith(".txt"):
                documents.extend(self.load_txt(source))
            elif source.startswith(("http://", "https://")):
                documents.extend(self.load_url(source))
            elif source.endswith(".url"):
                documents.extend(self.load_url(source))
            else:
                raise ValueError(f"Unsupported file type: {source}")
        return documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.

        Args:
            documents (List[Document]): A list of Document objects.

        Returns:
            List[Document]: A list of chunked Document objects.
        """
        return self.text_splitter.split_documents(documents)

    def process_url(self, urls: List[str]) -> List[Document]:
        """ 
        Process a list of URLs and return the content as a Document.

        Args:
            urls (List[str]): A list of URLs to process.

        Returns:
            List[Document]: A list of chunked Document objects.
        """
        documents = []
        documents = self.load_documents(urls)
        return self.split_documents(documents)
       