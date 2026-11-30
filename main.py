from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
import hashlib

# Initialize the embedding model
model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    encode_kwargs={"normalize_embeddings": True},
)

# Initialize the Chroma vector database
vectorDB = Chroma(
    collection_name='security_data',
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)


def generate_id(docs):
    """
    Generates a unique MD5 hash ID for each document chunk based on its content
    and index to ensure uniqueness.

    Args:
        docs (list): A list of Document objects.

    Returns:
        list: A list of hexadecimal string IDs.
    """
    return [
        hashlib.md5(f"{doc.page_content}_{i}".encode()).hexdigest()
        for i, doc in enumerate(docs)
    ]


def read_pdf(path):
    """
    Reads a PDF file and extracts text page by page into LangChain Document objects.

    Args:
        path (str): The file path to the PDF.

    Returns:
        list: A list of Document objects containing page content and metadata.
    """
    docs = []
    reader = PdfReader(path)

    # Iterate through each page and create a Document object
    for i, page in enumerate(reader.pages):
        doc = Document(
            page_content=page.extract_text() or '',
            metadata={'source': path, 'page': i + 1}
        )
        docs.append(doc)
    return docs


def main():
    # 1. Load and inspect documents
    docs = read_pdf("iso27001.pdf")
    print(f"Total pages loaded: {len(docs)}")
    print(f"First page preview: {docs[0]}")

    # 2. Split documents into smaller chunks
    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        chunk_size=110,
        chunk_overlap=10
    )
    chunks = splitter.split_documents(docs)
    ids = generate_id(chunks)

    print(f"Total chunks generated: {len(chunks)}")
    print(f"Total IDs generated: {len(ids)}")

    # 3. Add chunks to the vector database
    vectorDB.add_documents(chunks, ids=ids)

    # Verify storage
    stored_docs = vectorDB.get()
    print(f"Documents stored in DB: {len(stored_docs['documents'])}")
    print(f"First stored document: {stored_docs['documents'][0]}")

    # 4. Interactive query loop
    while True:
        user_input = input(
            'Ask something: (type "q" to terminate): '
        ).strip().lower()

        # Exit condition
        if user_input == 'q':
            print('Good luck')
            break

        # Perform similarity search
        retrieved_chunks = vectorDB.similarity_search_with_score(user_input, k=3)

        # Display results
        for i, chunk in enumerate(retrieved_chunks):
            print(f'----- chunk {i} ----- \n')
            print(f'Score: {chunk[1]:.3f}')
            print(f'Metadata: source: {chunk[0].metadata["source"]}')
            print(f'page: {chunk[0].metadata["page"]}')
            print(f'Content: {chunk[0].page_content[:200]}\n')


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    main()