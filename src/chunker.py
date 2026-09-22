"""
Code-aware chunking for repository files.

Uses language-specific separators to split code intelligently,
preserving function and class boundaries where possible.
"""

import logging
from dataclasses import dataclass
from typing import Optional

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)

from .gitlab_client import RepoFile

logger = logging.getLogger(__name__)


# Map our language identifiers to LangChain Language enum
LANGUAGE_MAP = {
    "python": Language.PYTHON,
    "javascript": Language.JS,
    "typescript": Language.TS,
    "java": Language.JAVA,
    "go": Language.GO,
    "rust": Language.RUST,
    "ruby": Language.RUBY,
    "php": Language.PHP,
    "c": Language.C,
    "cpp": Language.CPP,
    "csharp": Language.CSHARP,
    "swift": Language.SWIFT,
    "kotlin": Language.KOTLIN,
    "scala": Language.SCALA,
    "html": Language.HTML,
    "markdown": Language.MARKDOWN,
    "rst": Language.RST,
    "latex": Language.LATEX,
}

# Default chunk settings
DEFAULT_CHUNK_SIZE = 1500  # characters
DEFAULT_CHUNK_OVERLAP = 200  # ~20-30 lines worth of overlap
MIN_CHUNK_SIZE = 100  # Don't create tiny chunks

# Special settings for documentation files (README, etc.)
DOC_CHUNK_SIZE = 3000  # Larger chunks for docs to preserve context
DOC_CHUNK_OVERLAP = 400  # More overlap for better continuity


@dataclass
class CodeChunk:
    """Represents a chunk of code with metadata."""
    content: str
    file_path: str
    language: str
    start_line: int
    end_line: int
    chunk_index: int  # Index within the file
    
    def to_dict(self) -> dict:
        """Convert to dictionary for storage."""
        return {
            "content": self.content,
            "file_path": self.file_path,
            "language": self.language,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "chunk_index": self.chunk_index,
        }


def get_splitter_for_language(
    language: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> RecursiveCharacterTextSplitter:
    """
    Get an appropriate text splitter for the given language.
    
    Args:
        language: Programming language identifier
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks in characters
    
    Returns:
        Configured RecursiveCharacterTextSplitter
    """
    langchain_lang = LANGUAGE_MAP.get(language)
    
    if langchain_lang:
        # Use language-specific separators
        return RecursiveCharacterTextSplitter.from_language(
            language=langchain_lang,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    else:
        # Fallback to generic separators
        return RecursiveCharacterTextSplitter(
            separators=[
                "\n\n\n",  # Multiple blank lines (section breaks)
                "\n\n",    # Paragraph breaks
                "\n",      # Line breaks
                " ",       # Word breaks
                "",        # Character breaks (last resort)
            ],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )


def calculate_line_numbers(
    original_content: str,
    chunk_content: str,
    search_start: int = 0
) -> tuple[int, int]:
    """
    Calculate the start and end line numbers for a chunk.
    
    Args:
        original_content: The full file content
        chunk_content: The chunk content to find
        search_start: Character position to start searching from
    
    Returns:
        Tuple of (start_line, end_line) - 1-indexed
    """
    # Find where this chunk appears in the original content
    chunk_start = original_content.find(chunk_content, search_start)
    
    if chunk_start == -1:
        # Fallback: try to find a significant portion
        first_line = chunk_content.split("\n")[0]
        chunk_start = original_content.find(first_line, search_start)
        if chunk_start == -1:
            chunk_start = search_start
    
    chunk_end = chunk_start + len(chunk_content)
    
    # Count newlines to get line numbers
    start_line = original_content[:chunk_start].count("\n") + 1
    end_line = original_content[:chunk_end].count("\n") + 1
    
    return start_line, end_line


def chunk_file(
    repo_file: RepoFile,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
) -> list[CodeChunk]:
    """
    Split a repository file into chunks with metadata.
    
    Args:
        repo_file: The RepoFile to chunk
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks in characters
    
    Returns:
        List of CodeChunk objects
    """
    # Skip empty files
    if not repo_file.content.strip():
        return []
    
    # Use larger chunks for documentation and metadata files
    path_lower = repo_file.path.lower()
    is_doc_file = any(doc in path_lower for doc in 
                      ["readme", "contributing", "changelog", "docs/", "documentation"])
    is_metadata_file = any(meta in path_lower for meta in
                           ["package.json", "setup.py", "pyproject.toml", "cargo.toml", 
                            "composer.json", "pom.xml", "build.gradle"])
    
    if is_doc_file or is_metadata_file:
        chunk_size = DOC_CHUNK_SIZE
        chunk_overlap = DOC_CHUNK_OVERLAP
    
    # Get appropriate splitter
    splitter = get_splitter_for_language(
        repo_file.language,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    # Split the content
    chunks_text = splitter.split_text(repo_file.content)
    
    # Filter out tiny chunks
    chunks_text = [c for c in chunks_text if len(c.strip()) >= MIN_CHUNK_SIZE]
    
    # Create CodeChunk objects with metadata
    chunks = []
    search_pos = 0
    
    for idx, chunk_text in enumerate(chunks_text):
        start_line, end_line = calculate_line_numbers(
            repo_file.content,
            chunk_text,
            search_start=search_pos
        )
        
        # Update search position for next chunk (accounting for overlap)
        chunk_pos = repo_file.content.find(chunk_text, search_pos)
        if chunk_pos != -1:
            search_pos = chunk_pos + len(chunk_text) - chunk_overlap
        
        chunk = CodeChunk(
            content=chunk_text,
            file_path=repo_file.path,
            language=repo_file.language,
            start_line=start_line,
            end_line=end_line,
            chunk_index=idx
        )
        chunks.append(chunk)
    
    return chunks


def chunk_repository(
    repo_files: list[RepoFile],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    progress_callback=None
) -> list[CodeChunk]:
    """
    Chunk all files in a repository.
    
    Args:
        repo_files: List of RepoFile objects
        chunk_size: Target chunk size in characters
        chunk_overlap: Overlap between chunks in characters
        progress_callback: Optional callback for progress updates
    
    Returns:
        List of all CodeChunk objects
    """
    all_chunks = []
    
    print("\n" + "="*80)
    print("📦 CHUNKING STAGE (Character-Based - NOT AST)")
    print("="*80)
    print(f"   Total files to chunk: {len(repo_files)}")
    print(f"   Default chunk size: {chunk_size} chars")
    print(f"   Default overlap: {chunk_overlap} chars")
    print("="*80)
    
    for i, repo_file in enumerate(repo_files):
        file_chunks = chunk_file(
            repo_file,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        all_chunks.extend(file_chunks)
        
        if file_chunks:
            print(f"   [{i+1}/{len(repo_files)}] {repo_file.path}: {len(file_chunks)} chunks (lang: {repo_file.language})")
        
        if progress_callback:
            progress_callback(
                f"Chunked {i + 1}/{len(repo_files)}: {repo_file.path} ({len(file_chunks)} chunks)"
            )
    
    print("="*80)
    print(f"✅ CHUNKING COMPLETE: {len(all_chunks)} total chunks from {len(repo_files)} files")
    print("="*80 + "\n")
    
    return all_chunks


def format_chunk_for_context(chunk: CodeChunk) -> str:
    """
    Format a chunk for inclusion in the LLM context.
    
    Args:
        chunk: The CodeChunk to format
    
    Returns:
        Formatted string with file path, lines, and content
    """
    return f"""--- File: {chunk.file_path} (Lines {chunk.start_line}-{chunk.end_line}) ---
```{chunk.language}
{chunk.content}
```
"""
