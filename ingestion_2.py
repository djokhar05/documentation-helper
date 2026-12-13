import asyncio
import os
import re
import ssl
from typing import Any, Dict, List


import certifi
import requests
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilyCrawl, TavilyExtract, TavilyMap

from logger import (Colors, log_error, log_header, log_info, log_success, log_warning)

load_dotenv()

# Configure SSL context to use certifi certificates
ssl_context = ssl.create_default_context(cafile=certifi.where())
os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where() 

embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    output_dimensionality=1536,
)

#chroma = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
vector_store = PineconeVectorStore(index_name=os.environ["INDEX_NAME"], embedding=embeddings)
tavily_extract = TavilyExtract()
tavily_map = TavilyMap(map_depth=5, max_breadth=20, max_pages=1000)
tavily_crawl = TavilyCrawl()

LLMS_TXT = "https://docs.langchain.com/llms.txt"

def chunk_urls(urls: List[str], chunk_size: int = 20) -> List[List[str]]:
    """Split URLs into chunks of specified size."""
    chunks = []
    for i in range(0, len(urls), chunk_size):
        chunk = urls[i : i + chunk_size]
        chunks.append(chunk)
    return chunks

async def extract_batch(urls: List[str], batch_num: int) -> Dict[str, Any]:
    """Extract documents from a batch of URLs."""
    try:
        log_info(f"🔄 TavilyExtract: Processing batch {batch_num} with {len(urls)} URLs", Colors.BLUE)
        docs = await tavily_extract.ainvoke(input={"urls": urls})
        log_success(f"TavilyExtract: Completed batch {batch_num} - extracted {len(docs.get('results', []))} documents")
        return docs
    except Exception as e:
        log_error(f"TavilyExtract: Failed to extract batch {batch_num} - {e}")
        return {"results": []}


async def async_extract(url_batches: List[List[str]]) -> List[Document]:
    """Extract concurrently all documents from a list of batches of URLs."""
    log_header("DOCUMENT EXTRACTION PHASE")
    log_info(f"🔧 TavilyExtract: Starting concurrent extraction of {len(url_batches)} batches", Colors.DARKCYAN)

    tasks = [extract_batch(batch, i + 1) for i, batch in enumerate(url_batches)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    all_pages = []
    failed_batches = 0

    for result in results:
        if isinstance(result, Exception):
            log_error(f"TavilyExtract: Batch failed with exception - {result}")
            failed_batches += 1
        else:
            for extracted_page in result.get("results", []):
                if not extracted_page.get("raw_content"):
                    continue
                document = Document(
                    page_content=extracted_page["raw_content"],
                    metadata={"source": extracted_page["url"]},
                )
                all_pages.append(document)

    log_success(f"TavilyExtract: Extraction complete: Total pages extracted: {len(all_pages)}")
    if failed_batches > 0:
        log_warning(f"TavilyExtract: {failed_batches} batches failed during extraction")
    return all_pages


async def main():  
    """Main async function to orchestrate the entire process"""
    log_header("DOCUMENTATION INGESTION PIPELINE")

    log_info(f"📝 TavilyMap: Starting to map documentation structure from https://docs.langchain.com/oss/python/langchain/overview", Colors.PURPLE)

    site_map = tavily_map.invoke("https://docs.langchain.com/oss/python/langchain/overview")
    log_success(f"TavilyMap: Successfully mapped {len(site_map['results'])} URLs from documentation site.")

    # Split URLs into batches of 20
    url_batches = chunk_urls(list(site_map["results"]), chunk_size=20)
    log_info(f"📝 URL Processing: Split {len(site_map['results'])} URLs into {len(url_batches)} batches", Colors.BLUE)

    # Extract documents from URLs
    all_docs = await async_extract(url_batches)
    print()

if __name__ == "__main__":
    asyncio.run(main())