# 🎓 Repo Map Architecture: A Deep Dive for Aspiring AI Engineers

## Complete Line-by-Line Guide to Building a Two-Stage Code Understanding System

> **Note:** This guide describes the architectural concepts. While early versions used PostgreSQL/pgvector, the current implementation uses **Qdrant** for vector storage and retrieval. See `src/vector_store.py` for the latest implementation.

---

## Table of Contents

1. [The Problem: Why Pure RAG Fails for Code](#1-the-problem-why-pure-rag-fails-for-code)
2. [The Solution: Two-Stage Reasoning with Repo Maps](#2-the-solution-two-stage-reasoning-with-repo-maps)
3. [Core Concept 1: Abstract Syntax Trees (AST)](#3-core-concept-1-abstract-syntax-trees-ast)
4. [Core Concept 2: Tree-sitter for Multi-Language Parsing](#4-core-concept-2-tree-sitter-for-multi-language-parsing)
5. [Deep Dive: The AST Parser Module](#5-deep-dive-the-ast-parser-module)
6. [Deep Dive: The Repo Map Builder](#6-deep-dive-the-repo-map-builder)
7. [Deep Dive: Two-Stage Hybrid RAG](#7-deep-dive-two-stage-hybrid-rag)
8. [Database Design for Code Intelligence](#8-database-design-for-code-intelligence)
9. [Putting It All Together](#9-putting-it-all-together)
10. [Advanced Topics & Future Improvements](#10-advanced-topics--future-improvements)
11. [Enhanced RAG Architecture (New!)](#11-enhanced-rag-architecture-new)

---

## 1. The Problem: Why Pure RAG Fails for Code

### Traditional RAG Approach

```
User Query → Embed → Vector Search → Top-K Chunks → LLM → Answer
```

**Why this works for documents:**
- Documents are self-contained
- Paragraphs have semantic meaning in isolation
- Similarity search finds relevant content

**Why this FAILS for code:**

```python
# Chunk 1 (from auth.py)
def validate_token(token):
    return jwt.decode(token, SECRET_KEY)

# Chunk 2 (from user.py)  
def get_current_user(request):
    token = request.headers.get("Authorization")
    return validate_token(token)  # ← WHERE IS THIS DEFINED?
```

The LLM sees Chunk 2 but doesn't know:
- Where `validate_token` is defined
- What file it's in
- What other functions call it
- The full authentication flow

### The "Blind Search" Problem

| Query | What RAG Returns | What User Needs |
|-------|------------------|-----------------|
| "How does auth work?" | Random chunks with "auth" keyword | Full auth flow across files |
| "Where is login defined?" | Chunks mentioning "login" | Exact file + line number |
| "What calls the DB?" | Chunks with DB code | Call graph showing relationships |

---

## 2. The Solution: Two-Stage Reasoning with Repo Maps

### The Navigation Analogy

**Old Way (Pure RAG):** 
> "Find me all pages in this book that mention 'Paris'"

**New Way (Repo Map):**
> "Here's the table of contents. Which chapters should I read to understand French history?"

### Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                    INDEXING PIPELINE                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  Source Code                                                 │
│      │                                                       │
│      ▼                                                       │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐      │
│  │ AST Parser  │───►│ Repo Map    │───►│  Database   │      │
│  │(tree-sitter)│    │  Builder    │    │ (Qdrant)    │      │
│  └─────────────┘    └─────────────┘    └─────────────┘      │
│         │                                     │              │
│         ▼                                     ▼              │
│  Symbols, Types              Vector Embeddings + Map JSON    │
│  Signatures                                                  │
│                                                              │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                   INFERENCE PIPELINE                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  User Query: "How does authentication work?"                 │
│      │                                                       │
│      ▼                                                       │
│  ┌─────────────────────────────────────────┐                │
│  │        STAGE 1: NAVIGATION              │                │
│  │  ┌───────────────────────────────────┐  │                │
│  │  │ LLM sees: Repo Map (structure)    │  │                │
│  │  │                                   │  │                │
│  │  │ ## src/auth.py                    │  │                │
│  │  │   │class AuthService              │  │                │
│  │  │   │  def login(user, password)    │  │                │
│  │  │   │  def validate_token(token)    │  │                │
│  │  │                                   │  │                │
│  │  │ LLM outputs: ["src/auth.py",      │  │                │
│  │  │               "src/middleware.py"] │  │                │
│  │  └───────────────────────────────────┘  │                │
│  └─────────────────────────────────────────┘                │
│      │                                                       │
│      ▼                                                       │
│  ┌─────────────────────────────────────────┐                │
│  │        STAGE 2: READING                 │                │
│  │  Vector search WITHIN selected files    │                │
│  │  → Full code content retrieved          │                │
│  │  → LLM generates detailed answer        │                │
│  └─────────────────────────────────────────┘                │
│      │                                                       │
│      ▼                                                       │
│  Answer with precise file:line citations                     │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

---

## 3. Core Concept 1: Abstract Syntax Trees (AST)

### What is an AST?

An AST is a tree representation of source code that captures its **structure**, not its **text**.

```python
# Source code
def greet(name):
    return f"Hello, {name}"
```

```
# AST Representation
function_definition
├── name: "greet"
├── parameters
│   └── identifier: "name"
└── body
    └── return_statement
        └── formatted_string
            ├── string_content: "Hello, "
            └── expression: name
```

### Why ASTs Matter for AI

1. **Language-Agnostic Structure**: Python classes, JavaScript classes, and Java classes all become "class_definition" nodes
2. **Scope Understanding**: AST knows that `login` inside `class Auth` is a method, not a function
3. **Error Tolerance**: Unlike regex, AST parsers handle malformed code gracefully
4. **Relationship Extraction**: AST shows that `import utils` creates a dependency

### AST vs. Regex: The Critical Difference

**Regex approach (FRAGILE):**
```python
# Trying to find functions with regex
pattern = r"def\s+(\w+)\s*\("
# FAILS on: decorated functions, async def, multiline signatures
```

**AST approach (ROBUST):**
```python
# Tree-sitter query
if node.type == "function_definition":
    name = node.child_by_field_name("name")
# Works on ALL valid Python, even with syntax errors elsewhere
```

---

## 4. Core Concept 2: Tree-sitter for Multi-Language Parsing

### What is Tree-sitter?

Tree-sitter is an incremental parsing library used by:
- GitHub (syntax highlighting)
- Neovim (code navigation)
- VS Code (some extensions)
- Zed editor (core functionality)

### Why Tree-sitter for AI Code Understanding?

| Feature | Benefit for AI |
|---------|----------------|
| **Incremental** | Fast re-parsing when code changes |
| **Error-tolerant** | Parses broken code without crashing |
| **Multi-language** | One API for Python, JS, Go, Rust, etc. |
| **Queryable** | Find patterns across entire codebase |

### Tree-sitter Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Source Code   │────►│  Tree-sitter    │────►│   Syntax Tree   │
│   (bytes)       │     │  Parser         │     │   (nodes)       │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                              │
                              │ Uses
                              ▼
                        ┌─────────────────┐
                        │ Language Grammar│
                        │ (tree-sitter-   │
                        │  python, etc.)  │
                        └─────────────────┘
```

---

## 5. Deep Dive: The AST Parser Module

Let's go through `src/ast_parser.py` line by line.

### Imports and Setup

```python
"""
AST Parser Module - Multi-language code parsing using tree-sitter.

Extracts structural symbols (functions, classes, imports) from source code
to build a "Repo Map" for LLM-based code navigation.
"""
```
**Purpose**: Module docstring explaining what this file does.

```python
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Tuple
from enum import Enum
import logging

logger = logging.getLogger(__name__)
```

**Explanation**:
- `dataclass`: Python decorator that auto-generates `__init__`, `__repr__`, etc.
- `field`: Used for mutable default values in dataclasses
- `Enum`: Type-safe constants (better than strings)
- `logging`: Production-grade logging (not print statements)

### The SymbolType Enum

```python
class SymbolType(Enum):
    """Types of symbols that can be extracted from code."""
    FUNCTION = "function"
    CLASS = "class"
    METHOD = "method"
    INTERFACE = "interface"
    STRUCT = "struct"
    IMPORT = "import"
    MODULE = "module"
    TRAIT = "trait"
    ENUM = "enum"
```

**Why an Enum?**
```python
# BAD: Using strings
symbol_type = "function"  # Typo: "fucntion" would silently fail

# GOOD: Using Enum
symbol_type = SymbolType.FUNCTION  # IDE autocomplete, typos caught by linter
```

### The Symbol Dataclass

```python
@dataclass
class Symbol:
    """Represents a code symbol extracted from AST."""
    name: str                           # e.g., "login", "UserService"
    symbol_type: SymbolType             # FUNCTION, CLASS, METHOD, etc.
    file_path: str                      # e.g., "src/auth.py"
    line_start: int                     # 1-indexed line number
    line_end: int                       # End line of the symbol
    signature: str = ""                 # e.g., "login(user: str, password: str) -> bool"
    docstring: str = ""                 # First docstring/comment
    parent: Optional[str] = None        # Parent class name for methods
    children: List[str] = field(default_factory=list)  # Nested symbols
    imports: List[str] = field(default_factory=list)   # Dependencies
```

**Key Design Decisions**:

1. **`line_start` and `line_end`**: Enable precise citations like `[File: auth.py (Lines 10-25)]`

2. **`signature`**: The LLM sees `login(user: str, password: str) -> bool` without needing the full function body

3. **`parent`**: Links methods to their classes:
   ```
   class Auth:          # parent = None
       def login():     # parent = "Auth"
   ```

4. **`field(default_factory=list)`**: CRITICAL for dataclasses!
   ```python
   # WRONG: Mutable default shared between instances
   children: List[str] = []
   
   # CORRECT: New list created for each instance
   children: List[str] = field(default_factory=list)
   ```

### Node Type Mapping

```python
NODE_TYPE_MAPPING: Dict[str, Dict[str, List[str]]] = {
    "python": {
        "function": ["function_definition"],
        "class": ["class_definition"],
        "import": ["import_statement", "import_from_statement"],
    },
    "javascript": {
        "function": ["function_declaration", "function_expression", "arrow_function", "method_definition"],
        "class": ["class_declaration", "class"],
        "import": ["import_statement"],
    },
    # ... more languages
}
```

**What This Solves**:

Each language uses different node type names in tree-sitter:

| Concept | Python | JavaScript | Java |
|---------|--------|------------|------|
| Function | `function_definition` | `function_declaration` | `method_declaration` |
| Class | `class_definition` | `class_declaration` | `class_declaration` |
| Import | `import_statement` | `import_statement` | `import_declaration` |

This mapping lets us write language-agnostic extraction logic.

### The MultiLanguageParser Class

```python
class MultiLanguageParser:
    """
    Multi-language AST parser using tree-sitter.
    
    Lazily loads language grammars on demand to minimize memory usage.
    """
    
    def __init__(self):
        self._parsers: Dict[str, Any] = {}    # Cached Parser instances
        self._languages: Dict[str, Any] = {}   # Cached Language instances
```

**Lazy Loading Pattern**:
```python
# EAGER (bad for 13 languages):
def __init__(self):
    self.python_parser = load_python()   # All loaded at startup
    self.js_parser = load_javascript()   # Memory wasted if not used
    # ... 11 more

# LAZY (what we do):
def __init__(self):
    self._parsers = {}  # Empty initially

def _get_parser(self, language):
    if language not in self._parsers:
        self._parsers[language] = load_parser(language)  # Load on first use
    return self._parsers[language]
```

### Dynamic Grammar Loading

```python
def _get_parser(self, language: str) -> Optional[Any]:
    """Lazily load and cache parser for a language."""
    if language in self._parsers:
        return self._parsers[language]  # Return cached
    
    try:
        from tree_sitter import Language, Parser
        
        # Mapping from our language name to package/function
        lang_module_map = {
            "python": ("tree_sitter_python", "language"),
            "typescript": ("tree_sitter_typescript", "language_typescript"),
            # Note: TypeScript has TWO languages (ts and tsx)
        }
        
        module_name, func_name = lang_module_map[language]
        
        # Dynamic import: import tree_sitter_python
        import importlib
        lang_module = importlib.import_module(module_name)
        
        # Get the language() function from the module
        lang_func = getattr(lang_module, func_name)
        
        # Create the Language and Parser
        lang = Language(lang_func())
        parser = Parser(lang)
        
        # Cache for future use
        self._parsers[language] = parser
        return parser
```

**Why Dynamic Import?**

Static imports would require all packages installed:
```python
import tree_sitter_python    # Fails if not installed
import tree_sitter_kotlin    # Even if user only parses Python
```

Dynamic imports only load what's needed:
```python
importlib.import_module("tree_sitter_python")  # Only when parsing Python
```

### Parsing a File

```python
def parse_file(self, file_path: str, content: str, language: str) -> FileSymbols:
    """Parse a file and extract all symbols."""
    
    # Get the appropriate parser
    parser = self._get_parser(language)
    
    if parser is None:
        return FileSymbols(
            file_path=file_path,
            language=language,
            parse_error=f"No parser available for {language}"
        )
    
    try:
        # CRITICAL: tree-sitter works with bytes, not strings!
        code_bytes = content.encode('utf-8')
        
        # Parse the code into an AST
        tree = parser.parse(code_bytes)
        
        # Extract symbols by walking the tree
        symbols = []
        imports = []
        
        self._extract_symbols(
            node=tree.root_node,     # Start at the root
            code_bytes=code_bytes,    # Needed to get text from nodes
            language=language,
            file_path=file_path,
            symbols=symbols,          # Output: found symbols
            imports=imports,          # Output: found imports
            parent_name=None,         # Top level has no parent
            depth=0                   # Prevent infinite recursion
        )
        
        return FileSymbols(
            file_path=file_path,
            language=language,
            symbols=symbols,
            imports=imports
        )
```

### Tree Traversal Algorithm

```python
def _extract_symbols(
    self,
    node: Any,           # Current AST node
    code_bytes: bytes,   # Original code (to extract text)
    language: str,
    file_path: str,
    symbols: List[Symbol],
    imports: List[str],
    parent_name: Optional[str],
    depth: int
) -> None:
    """Recursively extract symbols from AST nodes."""
    
    # Safety: prevent stack overflow on malformed code
    if depth > 50:
        return
    
    # Get the node types for this language
    node_types = NODE_TYPE_MAPPING.get(language, {})
    
    # Check if this node is a FUNCTION
    if node.type in node_types.get("function", []):
        symbol = self._extract_function_symbol(node, code_bytes, language, file_path, parent_name)
        if symbol:
            symbols.append(symbol)
            return  # Don't recurse into function body (we have what we need)
    
    # Check if this node is a CLASS
    if node.type in node_types.get("class", []):
        symbol = self._extract_class_symbol(node, code_bytes, language, file_path, parent_name)
        if symbol:
            symbols.append(symbol)
            # IMPORTANT: Recurse into class body to find methods
            for child in node.children:
                self._extract_symbols(
                    child, code_bytes, language, file_path,
                    symbols, imports,
                    parent_name=symbol.name,  # Methods know their parent class
                    depth=depth + 1
                )
            return
    
    # Check if this node is an IMPORT
    if node.type in node_types.get("import", []):
        import_text = self._extract_import_text(node, code_bytes, language)
        if import_text:
            imports.append(import_text)
        return
    
    # Default: recurse into all children
    for child in node.children:
        self._extract_symbols(child, code_bytes, language, file_path, 
                              symbols, imports, parent_name, depth + 1)
```

**Tree Traversal Visualization**:

```
                    module
                   /      \
                  /        \
        function_def    class_definition
        (name=greet)    (name=Auth)
                            |
                       class_body
                      /    |    \
                    def   def   def
                 __init__ login logout
```

The algorithm:
1. Visit root `module` → not a function/class/import → recurse into children
2. Visit `function_def` → IS a function → extract symbol, DON'T recurse (function body is implementation detail)
3. Visit `class_definition` → IS a class → extract symbol, DO recurse (need to find methods)
4. Visit `def login` → IS a function, has parent="Auth" → extract as METHOD

### Extracting Function Signatures

```python
def _extract_signature(self, node: Any, code_bytes: bytes, language: str) -> str:
    """Extract function signature (parameters and return type)."""
    parts = []
    
    # Get function name
    name = self._get_node_name(node, language, "function", code_bytes)
    if name:
        parts.append(name)
    
    # Get parameters
    params_node = node.child_by_field_name("parameters")
    if params_node:
        # Extract the actual text: "(self, user: str, password: str)"
        params_text = code_bytes[params_node.start_byte:params_node.end_byte].decode('utf-8')
        parts.append(params_text)
    
    # Get return type (Python)
    return_type = node.child_by_field_name("return_type")
    if return_type:
        return_text = code_bytes[return_type.start_byte:return_type.end_byte].decode('utf-8')
        parts.append(f"-> {return_text}")
    
    return " ".join(parts)  # "login (self, user: str) -> bool"
```

**How `start_byte` and `end_byte` Work**:

```python
code = "def greet(name): pass"
#       ^   ^     ^   ^
#       0   4     10  16

# node.start_byte = 10 (where "(name)" starts)
# node.end_byte = 16 (where "(name)" ends)
# code_bytes[10:16] = b"(name)"
```

---

## 6. Deep Dive: The Repo Map Builder

Now let's examine `src/repo_map.py`.

### The FileNode Dataclass

```python
@dataclass
class FileNode:
    """Represents a file in the repo map with its symbols and relationships."""
    path: str                                    # "src/auth.py"
    language: str                                # "python"
    symbols: List[Symbol] = field(default_factory=list)
    imports: List[str] = field(default_factory=list)      # ["from utils import helper"]
    imported_by: List[str] = field(default_factory=list)  # ["src/main.py"] (reverse lookup)
    centrality_score: float = 0.0                         # 0.0 to 1.0 importance
    size_bytes: int = 0
```

**The `imported_by` Field**:

This is the inverse of imports. If `main.py` imports `auth.py`:
- `main.py.imports = ["from auth import login"]`
- `auth.py.imported_by = ["main.py"]`

Used for centrality scoring: files imported by many others are more "central".

### Building the Import Graph

```python
def _build_import_graph(self, repo_map: RepoMap) -> None:
    """Analyze imports to build dependency graph."""
    
    # Create lookup table: "utils" -> ["src/utils.py", "lib/utils.py"]
    path_lookup = self._build_path_lookup(list(repo_map.files.keys()))
    
    for file_path, file_node in repo_map.files.items():
        imported_files = []
        
        for import_stmt in file_node.imports:
            # "from auth import login" -> try to find "auth.py"
            resolved = self._resolve_import(
                import_stmt,
                file_node.language,
                file_path,
                path_lookup
            )
            imported_files.extend(resolved)
        
        # Store forward edges
        repo_map.import_graph[file_path] = imported_files
        
        # Store reverse edges
        for imported in imported_files:
            if imported in repo_map.files:
                repo_map.files[imported].imported_by.append(file_path)
```

**Import Resolution Example**:

```python
# main.py contains: "from utils import helper"

# path_lookup:
{
    "utils": ["src/utils.py", "tests/utils.py"],
    "src/utils.py": ["src/utils.py"],
    "src.utils": ["src/utils.py"],
}

# Resolution tries:
# 1. "utils" found in lookup → ["src/utils.py", "tests/utils.py"]
# 2. Filter to most likely match
```

### PageRank-Style Centrality Scoring

```python
def _compute_centrality(self, repo_map: RepoMap) -> None:
    """
    Compute file importance using PageRank-style algorithm.
    
    Files that are imported by many other files get higher scores.
    """
    file_paths = list(repo_map.files.keys())
    n = len(file_paths)
    
    # Initialize: all files equally important
    scores = {path: 1.0 / n for path in file_paths}
    
    damping = 0.85  # Classic PageRank damping factor
    iterations = 10  # Convergence usually in 5-10 iterations
    
    for _ in range(iterations):
        new_scores = {}
        
        for path in file_paths:
            # Base score: "random jump" probability
            score = (1 - damping) / n
            
            # Add contributions from files that import this file
            for importer in repo_map.files[path].imported_by:
                if importer in scores:
                    # How many files does the importer link to?
                    out_links = len(repo_map.import_graph.get(importer, []))
                    if out_links > 0:
                        # Importer shares its score among all imports
                        score += damping * scores[importer] / out_links
            
            new_scores[path] = score
        
        scores = new_scores
    
    # Normalize to 0-1 range
    max_score = max(scores.values())
    for path in file_paths:
        repo_map.files[path].centrality_score = scores[path] / max_score
```

**PageRank Intuition**:

Imagine a random developer browsing the codebase:
- 15% chance: Jump to a random file
- 85% chance: Follow an import link

Files that are reachable from many paths get higher scores.

**Example**:
```
main.py → imports → auth.py → imports → utils.py
       → imports → db.py   → imports → utils.py
       → imports → api.py  → imports → utils.py
```

`utils.py` has the highest centrality because it's imported by 3 files.

### Query-Aware Filtering

```python
def _rank_files(self, repo_map: RepoMap, query: Optional[str]) -> List[Tuple[str, float]]:
    """Rank files by relevance to query and centrality."""
    
    # Extract query terms
    query_terms = set()
    if query:
        query_lower = query.lower()
        query_terms = set(re.findall(r'[a-z_][a-z0-9_]*', query_lower))
        # "How does authentication work?" → {"how", "does", "authentication", "work"}
    
    for path, file_node in repo_map.files.items():
        score = 0.0
        
        # Base: centrality (important files rank higher)
        score += file_node.centrality_score * 0.3
        
        # Bonus: file has symbols
        if file_node.symbols:
            score += 0.1
        
        # Query matching
        if query_terms:
            filename = path.split("/")[-1].lower()
            
            # FILENAME MATCH: "auth" in "auth.py"
            for term in query_terms:
                if term in filename:
                    score += 0.4  # Strong signal
            
            # SYMBOL MATCH: "login" function matches "login" query
            for symbol in file_node.symbols:
                for term in query_terms:
                    if term in symbol.name.lower():
                        score += 0.3
            
            # DOCSTRING MATCH: "authentication" in docstring
            for symbol in file_node.symbols:
                if symbol.docstring:
                    for term in query_terms:
                        if term in symbol.docstring.lower():
                            score += 0.1
        
        scores[path] = score
    
    # Sort by score descending
    return sorted(scores.items(), key=lambda x: -x[1])
```

**Scoring Example**:

Query: "How does user authentication work?"
Query terms: {"how", "does", "user", "authentication", "work"}

| File | Centrality | Filename Match | Symbol Match | Docstring Match | **Total** |
|------|------------|----------------|--------------|-----------------|-----------|
| auth.py | 0.8×0.3=0.24 | "auth"→0.4 | login()→0.3 | "authenticates user"→0.1 | **1.14** |
| user.py | 0.6×0.3=0.18 | "user"→0.4 | get_user()→0.3 | - | **0.98** |
| utils.py | 0.9×0.3=0.27 | - | helper()→0 | - | **0.37** |

Result: `auth.py` ranks first despite `utils.py` having higher centrality.

---

## 7. Deep Dive: Two-Stage Hybrid RAG

Now let's examine `src/rag_chain.py` modifications.

### Stage 1: The Planning Prompt

```python
PLANNING_PROMPT_TEMPLATE = """You are an expert code navigator. Your task is to identify which files are most relevant to answer the user's question.

# REPOSITORY STRUCTURE (Code Map)
This shows the repository's file structure with function and class signatures:

{repo_map}

# USER QUESTION
{query}

# INSTRUCTIONS
1. Analyze the repository structure above.
2. Identify the files that are MOST LIKELY to contain the answer to the user's question.
3. Consider:
   - File names that match query terms
   - Functions/classes whose names or signatures are relevant
   - Import relationships (if file A imports file B, and A is relevant, B might be too)
4. Return a JSON array of file paths, ordered by relevance (most relevant first).
5. Include 3-7 files maximum.

# RESPONSE FORMAT
Respond with ONLY a JSON array of file paths. No explanation, no markdown.

Example:
["src/auth/login.py", "src/models/user.py", "src/utils/tokens.py"]

Your response:"""
```

**Why This Prompt Works**:

1. **Clear Role**: "expert code navigator" frames the task
2. **Structured Input**: Map is clearly labeled, query is separated
3. **Explicit Reasoning**: Lists what to consider
4. **Constrained Output**: JSON array only, no prose
5. **Example**: Shows exact expected format

### The Planning Function

```python
async def plan_with_map(self, query: str, repo_map_text: str) -> List[str]:
    """Stage 1: Use LLM to identify relevant files from repo map."""
    
    # Build the prompt
    prompt = PLANNING_PROMPT_TEMPLATE.format(
        repo_map=repo_map_text,
        query=query
    )
    
    messages = [HumanMessage(content=prompt)]
    
    try:
        # Use NON-STREAMING model for planning (need complete response)
        response = await self.planning_model.ainvoke(messages)
        response_text = response.content.strip()
        
        # Handle LLM wrapping response in markdown code blocks
        if "```" in response_text:
            match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', response_text, re.DOTALL)
            if match:
                response_text = match.group(1)
        
        # Parse the JSON array
        file_paths = json.loads(response_text)
        
        if isinstance(file_paths, list):
            return [p.strip() for p in file_paths if isinstance(p, str)]
        
        return []
        
    except json.JSONDecodeError:
        # Fallback: extract paths with regex
        paths = re.findall(r'["\']([^"\']+\.[a-zA-Z]+)["\']', response_text)
        return paths[:7]
```

**Robustness Features**:

1. **Markdown Unwrapping**: LLMs often wrap JSON in ```json blocks
2. **JSON Parsing**: First try proper parsing
3. **Regex Fallback**: If JSON fails, extract anything that looks like a file path
4. **Type Validation**: Ensure result is a list of strings

### Hybrid Retrieval

```python
async def retrieve_hybrid(
    self,
    query: str,
    repo_url: str,
    repo_map: Optional[RepoMap] = None,
    repo_map_text: Optional[str] = None,
    top_k: int = 8
) -> list[dict]:
    """Two-stage hybrid retrieval."""
    
    planned_files = []
    use_map = False
    
    # DECISION: Should we use the map?
    if (repo_map or repo_map_text) and self._is_structural_query(query):
        use_map = True
        
        # Format map if we have object but not text
        if not repo_map_text and repo_map:
            repo_map_text = format_repo_map(repo_map, query=query, max_tokens=4000)
        
        if repo_map_text:
            # STAGE 1: LLM selects files
            planned_files = await self.plan_with_map(query, repo_map_text)
    
    # STAGE 2: Vector search
    query_embedding = await self.embed_text(query)
    
    if planned_files:
        # SCOPED SEARCH: Only search within planned files
        chunks = self.vector_store.search_similar_in_files(
            query_embedding=query_embedding,
            repo_url=repo_url,
            file_paths=planned_files,
            top_k=top_k,
            similarity_threshold=0.15
        )
        
        # FALLBACK: If scoped search returns too few, supplement with full search
        if len(chunks) < 3:
            additional = self.vector_store.search_similar(
                query_embedding=query_embedding,
                repo_url=repo_url,
                top_k=top_k - len(chunks),
                similarity_threshold=0.2
            )
            # Deduplicate
            existing = {(c['file_path'], c['start_line']) for c in chunks}
            for chunk in additional:
                if (chunk['file_path'], chunk['start_line']) not in existing:
                    chunks.append(chunk)
    else:
        # NO MAP: Fall back to pure vector search
        chunks = await self.retrieve(query, repo_url, top_k)
    
    return chunks
```

**The Hybrid Decision Tree**:

```
                  User Query
                      │
                      ▼
        ┌─────────────────────────┐
        │ Has repo map available? │
        └─────────────────────────┘
                 │
         Yes ────┴──── No
          │              │
          ▼              ▼
    ┌──────────┐   ┌──────────────┐
    │Structural│   │Pure Vector   │
    │ query?   │   │Search        │
    └──────────┘   └──────────────┘
         │
   Yes ──┴── No
    │        │
    ▼        ▼
┌────────┐ ┌──────────────┐
│Stage 1 │ │Pure Vector   │
│Planning│ │Search        │
└────────┘ └──────────────┘
    │
    ▼
┌────────────────────┐
│Stage 2: Scoped     │
│Vector Search       │
└────────────────────┘
    │
    ▼
┌────────────────────┐
│Results < 3?        │
│  → Supplement with │
│    full search     │
└────────────────────┘
```

---

## 8. Database Design for Code Intelligence

### The `repo_maps` Table

```sql
CREATE TABLE IF NOT EXISTS repo_maps (
    id SERIAL PRIMARY KEY,
    repo_id VARCHAR(255) UNIQUE NOT NULL,
    map_json TEXT NOT NULL,      -- Full structured data
    map_text TEXT,               -- Pre-formatted for LLM
    total_files INTEGER,
    total_symbols INTEGER,
    languages TEXT[],            -- PostgreSQL array type
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (repo_id) REFERENCES repositories(repo_id) ON DELETE CASCADE
);
```

**Design Decisions**:

1. **`map_json` vs `map_text`**: Store both because:
   - JSON: For programmatic access, rebuilding, updates
   - Text: Pre-formatted, saves LLM token generation time

2. **`languages TEXT[]`**: PostgreSQL array for efficient querying:
   ```sql
   SELECT * FROM repo_maps WHERE 'python' = ANY(languages);
   ```

3. **`ON DELETE CASCADE`**: When a repo is deleted, its map is automatically deleted

### Scoped Vector Search

```python
def search_similar_in_files(
    self,
    query_embedding: list[float],
    repo_url: str,
    file_paths: list[str],
    top_k: int = 10,
    similarity_threshold: float = 0.2
) -> list[dict]:
    """Search within specific files only."""
    
    cur.execute("""
        SELECT 
            file_path,
            language,
            start_line,
            end_line,
            content,
            1 - (embedding <=> %s::vector) as similarity
        FROM code_chunks
        WHERE repo_id = %s
            AND file_path = ANY(%s)  -- PostgreSQL array containment
            AND 1 - (embedding <=> %s::vector) > %s
        ORDER BY embedding <=> %s::vector
        LIMIT %s
    """, (query_embedding, repo_id, file_paths, query_embedding, 
          similarity_threshold, query_embedding, top_k))
```

**The `ANY` Operator**:

```sql
-- file_paths = ['src/auth.py', 'src/user.py']
WHERE file_path = ANY(ARRAY['src/auth.py', 'src/user.py'])

-- Equivalent to:
WHERE file_path IN ('src/auth.py', 'src/user.py')

-- But works with parameterized queries in psycopg2
```

---

## 9. Putting It All Together

### The Complete Indexing Flow

```python
async def handle_index_command(repo_url: str):
    # 1. FETCH: Get files from GitLab API
    repo_files, stats = await fetch_repo_step(repo_url)
    
    # 2. PARSE: Build AST-based repo map
    repo_map = await build_repo_map_step(repo_files)
    
    if repo_map:
        # 3. STORE MAP: Save structured representation
        map_json = repo_map.to_json()
        map_text = format_repo_map(repo_map, max_tokens=6000)
        vector_store.store_repo_map(repo_url, map_json, map_text, ...)
    
    # 4. ANALYZE: Generate LLM summaries (existing feature)
    summaries = await analyze_code_step(repo_files, project_name)
    
    # 5. CHUNK: Split code into chunks
    chunks = await chunk_code_step(repo_files)
    all_chunks = summary_chunks + chunks
    
    # 6. EMBED: Generate vector embeddings
    embeddings = await embed_chunks_step(all_chunks)
    
    # 7. STORE: Save to PostgreSQL + pgvector
    await store_chunks_step(repo_url, all_chunks, embeddings)
```

### The Complete Query Flow

```python
async def on_message(message):
    query = message.content
    
    # 1. GET CONTEXT
    repo_map = cl.user_session.get("current_repo_map")
    
    # 2. HYBRID RETRIEVAL
    #    - If structural query + map available: Stage 1 + Stage 2
    #    - Otherwise: Pure vector search
    chunks, planned_files = await retrieve_step(query, repo_url, repo_map)
    
    # 3. SHOW NAVIGATION INFO
    if planned_files:
        display(f"🗺️ LLM identified relevant files: {planned_files}")
    
    # 4. GENERATE ANSWER
    context = format_chunks_for_context(chunks)
    answer = await llm.generate(query, context)
    
    # 5. DISPLAY WITH CITATIONS
    display(answer)
    display_sources(chunks)
```

---

## 10. Advanced Topics & Future Improvements

### 1. Incremental Indexing

**Current**: Full re-index on every change
**Improvement**: Only update changed files

```python
def incremental_update(old_map: RepoMap, changed_files: List[RepoFile]):
    for file in changed_files:
        # Re-parse only this file
        new_symbols = parser.parse_file(file.path, file.content, file.language)
        
        # Update map in place
        old_map.files[file.path] = FileNode(
            path=file.path,
            symbols=new_symbols.symbols,
            ...
        )
    
    # Recompute centrality (fast, no parsing needed)
    _compute_centrality(old_map)
```

### 2. Call Graph Analysis

**Current**: Only import relationships
**Improvement**: Track which functions call which

```python
# AST analysis during parsing
if node.type == "call":
    caller = current_function_name
    callee = node.child_by_field_name("function").text
    call_graph.add_edge(caller, callee)
```

**Use Case**: "Show me all functions that call `validate_token`"

### 3. Type-Aware Retrieval

**Current**: Match by name only
**Improvement**: Understand types

```python
# If user asks about "User model"
# Prioritize files where:
#   - class User is defined
#   - functions return User
#   - functions accept User as parameter
```

### 4. Cross-Repository Understanding

**Current**: Single repo per query
**Improvement**: Understand microservices

```python
# If user asks "How does auth work?"
# And auth-service and user-service are both indexed:
#   - auth-service/src/login.py
#   - user-service/src/validate.py  (called via API)
```

### 5. Semantic Code Search

**Current**: Vector similarity on raw code
**Improvement**: Search by meaning

```python
# Query: "Find code that validates email addresses"
# Should find:
def check_email(email: str) -> bool:
    return re.match(r'^[\w\.-]+@[\w\.-]+\.\w+$', email)

# Even though "validate" doesn't appear in the code
```

---

## 11. Enhanced RAG Architecture (New!)

The original two-stage RAG with repo maps has been enhanced with a more sophisticated multi-stage pipeline that includes:

- **AST-aware chunking** for better code boundary detection
- **Knowledge graphs** for structural code relationships
- **Framework-specific extraction** for routes, roles, models, etc.
- **File category classification** for semantic file type awareness
- **Query intent classification** for dynamic retrieval weighting
- **Multi-stage retrieval** with intent-aware category boosting and cross-encoder reranking
- **Context enrichment** for building richer LLM prompts

### 11.1 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                    ENHANCED INDEXING PIPELINE                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Source Code                                                         │
│      │                                                               │
│      ├─────────────► AST Chunker ──────────► Symbol-Aware Chunks    │
│      │                    │                                          │
│      │                    └──► File Classifier ──► Category Metadata │
│      │                         (controller, view, model, etc.)       │
│      │                                                               │
│      ├─────────────► Knowledge Graph Builder ──► Code Relationships │
│      │                   (NetworkX)                                  │
│      │                                                               │
│      └─────────────► Framework Detector ──► Framework Symbols        │
│                          │                                           │
│                          ▼                                           │
│                   Framework Extractors                               │
│                   (Laravel, Django, FastAPI, Spring, Rails, etc.)   │
│                                                                      │
│      All ───────────► Embeddings ───────────► Vector Store (Qdrant) │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                  ENHANCED RETRIEVAL PIPELINE                         │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  User Query: "How does authentication work?"                         │
│      │                                                               │
│      ▼                                                               │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ STAGE 0: Query Intent Classification (Fast)                 │    │
│  │   • Keyword pattern matching                                 │    │
│  │   • Classify: LOGIC, PRESENTATION, CONFIG, DATA, TEST, DOCS │    │
│  │   • Determine dynamic file category weights                  │    │
│  └─────────────────────────────────────────────────────────────┘    │
│      │                                                               │
│      ▼                                                               │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ STAGE 1: Vector Search (Fast, Broad Recall)                 │    │
│  │   • Embed query                                              │    │
│  │   • Find top-k similar chunks                               │    │
│  │   • Score threshold filtering                               │    │
│  └─────────────────────────────────────────────────────────────┘    │
│      │                                                               │
│      ▼                                                               │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ STAGE 1.5: Category Boosting (Intent-Aware)                 │    │
│  │   • Apply dynamic weights based on query intent             │    │
│  │   • LOGIC query: boost controllers, demote views            │    │
│  │   • UI query: boost views/templates, demote backend         │    │
│  │   • Re-sort by adjusted scores                              │    │
│  └─────────────────────────────────────────────────────────────┘    │
│      │                                                               │
│      ▼                                                               │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ STAGE 2: Graph Expansion (Structural Context)               │    │
│  │   • Get callers/callees of retrieved symbols                │    │
│  │   • Follow IMPORTS, BELONGS_TO, CALLS edges                 │    │
│  │   • Rank by centrality score                                │    │
│  └─────────────────────────────────────────────────────────────┘    │
│      │                                                               │
│      ▼                                                               │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ STAGE 3: Cross-Encoder Reranking (Precision)                │    │
│  │   • Score query-document pairs with cross-encoder           │    │
│  │   • Uses ms-marco-MiniLM-L-6-v2 model                       │    │
│  │   • Return top-k most relevant                              │    │
│  └─────────────────────────────────────────────────────────────┘    │
│      │                                                               │
│      ▼                                                               │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │ STAGE 4: Context Enrichment                                 │    │
│  │   • Add file headers, imports, parent class                 │    │
│  │   • Token budget management                                 │    │
│  │   • Deduplication                                           │    │
│  └─────────────────────────────────────────────────────────────┘    │
│      │                                                               │
│      ▼                                                               │
│  Enriched context for LLM answer generation                          │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### 11.2 AST-Aware Chunking

Traditional chunkers split code by line count or character count, often cutting in the middle of functions. The AST chunker respects code boundaries:

```python
# src/ast_chunker.py

class ASTChunker:
    """
    Chunks code at symbol boundaries (functions, classes, methods).
    
    Strategy:
    1. Parse file with tree-sitter to get symbols
    2. Create chunks at symbol boundaries  
    3. Handle header content (imports, globals) separately
    4. Split oversized symbols at logical points
    """
    
    def chunk_file(self, repo_file: RepoFile) -> List[ASTCodeChunk]:
        # Parse to get symbols
        file_symbols = self.parser.parse_file(
            file_path=repo_file.path,
            content=repo_file.content,
            language=repo_file.language
        )
        
        # Create chunks per symbol
        return self._chunk_with_symbols(repo_file, file_symbols)
```

**ASTCodeChunk** extends the basic chunk with:
- `node_id`: Unique identifier for knowledge graph linkage
- `symbol_name`: Name of the function/class/method
- `symbol_type`: "function", "class", "method", etc.
- `parent_symbol`: For methods, the containing class
- `file_category`: Semantic category ("controller", "view", "model", etc.)
- `file_priority`: Priority score for retrieval boosting (0.0-1.0)

### 11.3 File Category Classification (New!)

Files are classified into semantic categories during indexing to enable intelligent retrieval boosting:

```python
# src/frameworks/file_classifier.py

class FileCategory(Enum):
    """Semantic categories for code files."""
    CONTROLLER = "controller"  # High priority for logic questions
    SERVICE = "service"
    REPOSITORY = "repository"
    MODEL = "model"
    ROUTE = "route"
    MIDDLEWARE = "middleware"
    AUTH = "auth"
    POLICY = "policy"
    CONFIG = "config"
    MIGRATION = "migration"
    VIEW = "view"              # Lower priority for logic questions
    TEMPLATE = "template"
    COMPONENT = "component"
    ASSET = "asset"
    JOB = "job"
    EVENT = "event"
    LISTENER = "listener"
    TEST = "test"
    DOC = "doc"
    OTHER = "other"
```

**Framework-Specific Path Patterns:**

The classifier uses framework-aware path patterns:

```python
# Laravel
"app/Http/Controllers/**/*.php" → CONTROLLER
"resources/views/**/*.blade.php" → VIEW
"app/Models/**/*.php" → MODEL

# Django
"*/views.py" → CONTROLLER
"*/templates/**/*.html" → TEMPLATE
"*/models.py" → MODEL

# FastAPI
"*/routers/*.py" → ROUTE
"*/services/*.py" → SERVICE
```

**Usage:**

```python
from src.frameworks.file_classifier import FileClassifier

classifier = FileClassifier(detected_frameworks=["laravel"])

# Get category and priority
category, priority = classifier.get_category_and_priority(
    "app/Http/Controllers/Auth/LoginController.php"
)
# Returns: (FileCategory.CONTROLLER, 1.0)

category, priority = classifier.get_category_and_priority(
    "resources/views/emails/welcome.blade.php"
)
# Returns: (FileCategory.VIEW, 0.25)
```

### 11.4 Query Intent Classification (New!)

The system classifies user queries to dynamically adjust retrieval weights:

```python
# src/query_intent.py

class QueryIntent(Enum):
    """Types of query intent."""
    LOGIC = "logic"           # How does X work? API, flow, backend
    PRESENTATION = "presentation"  # UI, CSS, HTML, frontend, styling
    CONFIG = "config"         # Configuration, environment, settings
    DATA = "data"            # Database, schema, models, migrations
    TEST = "test"            # Testing, specs, fixtures
    DOCS = "docs"            # Documentation, README
    GENERAL = "general"      # Ambiguous or mixed
```

**Keyword Pattern Matching:**

```python
INTENT_PATTERNS = {
    QueryIntent.LOGIC: [
        (r"\bhow\s+(does|do|is|are)\b", 1.5),
        (r"\bhandle[sd]?\b", 1.2),
        (r"\bcontroller\b", 1.2),
        (r"\bapi\b", 1.2),
        # ...
    ],
    QueryIntent.PRESENTATION: [
        (r"\b(css|scss|sass)\b", 2.0),
        (r"\bstyl(e|ing)\b", 1.5),
        (r"\bbutton\b", 1.5),
        (r"\bcolor\b", 1.5),
        # ...
    ],
}
```

**Dynamic Weight Maps:**

Each intent has its own weight map for file categories:

```python
INTENT_WEIGHTS = {
    QueryIntent.LOGIC: {
        "controller": 1.0,   # Full weight
        "service": 1.0,
        "model": 0.85,
        "view": 0.25,        # Demoted for logic questions
        "template": 0.25,
    },
    QueryIntent.PRESENTATION: {
        "view": 1.0,         # Full weight for UI questions
        "template": 1.0,
        "component": 1.0,
        "controller": 0.5,   # Demoted for UI questions
        "service": 0.3,
    },
}
```

**Why This Matters:**

Without intent classification:
```
Query: "Why is the submit button misaligned?"
Vector Search finds: login.html (0.9), AuthController.py (0.5)
Static boost demotes login.html → AuthController.py wins
Result: "I don't see any styling code in the controller" ❌
```

With intent classification:
```
Query: "Why is the submit button misaligned?"
Intent: PRESENTATION (detected via "button", "misaligned")
Dynamic weights: view=1.0, controller=0.5
login.html boosted → correctly returned
Result: "The button has margin-left: 10px causing misalignment" ✅
```

### 11.5 Knowledge Graph

The knowledge graph represents code relationships as a directed graph using NetworkX:

```python
# src/knowledge_graph.py

class CodeGraph:
    """NetworkX-based code relationship graph."""
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self._nodes: Dict[str, GraphNode] = {}
```

**Node Types:**
- `FILE`: A source file
- `CLASS`: Class definition
- `FUNCTION`: Top-level function
- `METHOD`: Class method
- `ROUTE`: API endpoint (from framework extraction)
- `VARIABLE`: Constants, globals, roles

**Edge Types:**
- `IMPORTS` / `IMPORTED_BY`: Import relationships
- `BELONGS_TO`: Method → Class
- `CALLS` / `CALLED_BY`: Function call graph
- `EXTENDS` / `EXTENDED_BY`: Inheritance
- `CONTAINS` / `DEFINED_IN`: File contains symbol

**Graph Operations:**

```python
# Get all callers of a function
callers = graph.get_callers("METHOD:auth.py:validate_token")

# Get neighbors within 2 hops
neighbors = graph.get_neighbors(node_id, max_hops=2)

# Expand for retrieval (get related context)
expanded = graph.expand_nodes_for_retrieval(
    node_ids=["METHOD:auth.py:login"],
    include_callers=True,
    include_callees=True
)

# Centrality scoring (PageRank)
scores = graph.compute_centrality()
```

### 11.6 Framework Detection & Extraction

The system automatically detects frameworks and extracts domain-specific symbols:

**Supported Frameworks:**
| Framework | Extracted Symbols |
|-----------|------------------|
| Laravel | Routes, Controllers, Middleware, Models, Roles |
| Django | URL patterns, Views, Models, Serializers |
| FastAPI | Routes, Dependencies, Pydantic schemas |
| Spring | Controllers, Services, Repositories, Roles |
| Rails | Routes, Controllers, Models, Callbacks |
| Express | Routes, Middleware |
| Flask | Routes, Blueprints |

```python
# Detection
detector = FrameworkDetector()
frameworks = detector.detect(file_paths, file_contents)
# Returns: [FrameworkInfo(name="laravel", confidence=0.95, ...)]

# Extraction
registry = FrameworkRegistry()
extractor = registry.get_extractor("laravel")

for file_path, content in repo_files.items():
    if extractor.should_process(file_path):
        symbols = extractor.extract(file_path, content, framework_info)
        # Returns: [FrameworkSymbol(name="/api/users", symbol_type=ROUTE, ...)]
```

### 11.7 Multi-Stage Retriever

The retriever combines query intent classification, vector search, category boosting, graph expansion, and reranking:

```python
# src/multi_stage_retriever.py

class MultiStageRetriever:
    def __init__(self, vector_adapter, graph, config):
        self.vector_adapter = vector_adapter
        self.graph = graph
        self.config = config
        self._intent_classifier = QueryIntentClassifier()  # NEW
    
    def retrieve(self, query: str, filter_dict: Dict) -> List[RetrievalResult]:
        # Stage 0: Classify query intent (fast, keyword-based)
        intent, confidence, scores = self._intent_classifier.classify_with_confidence(query)
        
        # Stage 1: Vector search
        vector_results = self._stage_vector_search(query, filter_dict)
        
        # Stage 1.5: Apply intent-aware category boosting (BEFORE graph expansion)
        # This ensures the right files survive to later stages
        if self.config.use_category_boost:
            boosted_results = self._apply_category_boost(vector_results, intent)
        
        # Stage 2: Graph expansion (if graph available)
        if self.graph:
            expanded_results = self._stage_graph_expansion(boosted_results)
        
        # Stage 3: Cross-encoder reranking (optional)
        if self.config.use_reranker:
            final_results = self._stage_rerank(query, expanded_results)
        
        return final_results
```

**Category Boosting Logic:**

```python
def _apply_category_boost(self, results: List[RetrievalResult], intent: QueryIntent):
    """Apply query-intent-aware category boosting."""
    
    # Get weights for this intent
    weights = INTENT_WEIGHTS.get(intent, INTENT_WEIGHTS[QueryIntent.GENERAL])
    weight_factor = self.config.category_boost_weight  # default: 0.3
    
    for result in results:
        file_category = result.metadata.get('file_category', 'other')
        category_multiplier = weights.get(file_category, 0.5)
        
        # Blend original score with category-adjusted score
        original_score = result.score
        adjusted_score = original_score * (1 - weight_factor) + \
                        original_score * category_multiplier * weight_factor
        
        result.score = adjusted_score
    
    # Re-sort by adjusted score
    results.sort(key=lambda x: -x.score)
    return results
```

**Configuration Options:**

```python
@dataclass
class RetrievalConfig:
    # Vector search
    vector_top_k: int = 20
    vector_score_threshold: float = 0.2
    
    # Category boosting (NEW)
    use_category_boost: bool = True
    category_boost_weight: float = 0.3  # How much category affects score
    boosted_top_k: int = 30  # Keep top N after boosting for graph expansion
    
    # Graph expansion
    expand_with_graph: bool = True
    max_graph_hops: int = 1
    include_callers: bool = True
    include_callees: bool = True
    
    # Reranking
    use_reranker: bool = True
    rerank_top_k: int = 10
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
```

**Why Stage 1.5 Placement Matters:**

```
❌ WRONG: Boosting at Stage 4 (after reranking)
   
   Vector Search → returns 20 results including login.html (#15)
   Reranker → keeps top 10, login.html is cut
   Boost → too late, login.html is already gone!

✅ CORRECT: Boosting at Stage 1.5 (before graph expansion)
   
   Vector Search → returns 20 results including login.html (#15)
   Boost → login.html promoted to #3 for UI queries
   Graph Expansion → login.html survives, related CSS files added
   Reranker → login.html confirmed as relevant
```

### 11.6 Context Enrichment

Before sending to the LLM, chunks are enriched with additional context:

```python
# src/context_enricher.py

class ContextEnricher:
    """Enrich code chunks with contextual information."""
    
    def enrich_chunks(
        self, 
        chunks: List[ASTCodeChunk], 
        query: str
    ) -> List[EnrichedChunk]:
        # Add file headers (docstrings, module description)
        # Add imports for context
        # Add parent class signature for methods
        # Add sibling methods for class context
        # Deduplicate overlapping content
        # Manage token budget
```

**Enrichment Types:**
- `FILE_HEADER`: Module docstring, file description
- `IMPORTS`: Import statements for dependency context
- `PARENT_CLASS`: Class signature for methods
- `SIBLINGS`: Related methods in same class
- `CALLERS`: Functions that call this code
- `CALLEES`: Functions this code calls

### 11.7 Using the Enhanced Pipeline

```python
from src.enhanced_rag import EnhancedRAGPipeline
from src.vector_store import VectorStore
from langchain_openai import OpenAIEmbeddings

# Initialize
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = VectorStore()

pipeline = EnhancedRAGPipeline(
    embeddings=embeddings,
    vector_store=vector_store,
    use_cross_encoder=True,  # Enable reranking
    max_context_tokens=8000
)

# Index a repository
result = await pipeline.index_repository(
    repo_url="https://gitlab.com/my/repo",
    repo_files=repo_files  # Dict[str, str]
)
print(f"Indexed {result.total_chunks} chunks")
print(f"Graph: {result.total_nodes} nodes, {result.total_edges} edges")
print(f"Frameworks: {result.frameworks_detected}")

# Query
output = pipeline.retrieve(
    query="How does authentication work?",
    repo_url="https://gitlab.com/my/repo",
    top_k=10,
    enrich_context=True
)

# Use enriched results for LLM
for result in output.results:
    print(f"{result.original_chunk.file_path}:{result.original_chunk.start_line}")
    print(result.original_chunk.content)
```

### 11.8 New File Structure

```
src/
    # Original modules
    ast_parser.py       # Tree-sitter parsing
    repo_map.py         # Repo map generation
    chunker.py          # Basic chunking
    vector_store.py     # Qdrant integration
    rag_chain.py        # LLM chain
    
    # New enhanced modules
    ast_chunker.py      # AST-aware chunking
    knowledge_graph.py  # NetworkX graph
    context_enricher.py # Context enrichment
    multi_stage_retriever.py  # 5-stage retrieval (intent, vector, boost, graph, rerank)
    enhanced_rag.py     # Unified pipeline
    query_intent.py     # NEW: Query intent classification
    
    frameworks/
        __init__.py
        detector.py     # Framework detection
        symbols.py      # FrameworkSymbol types
        registry.py     # Extractor registry
        file_classifier.py  # NEW: Framework-aware file category classification
        extractors/
            __init__.py
            base.py     # BaseExtractor
            laravel.py
            django.py
            fastapi.py
            spring.py
            rails.py
            express.py
            flask.py
```

### 11.9 Testing the Enhanced Pipeline

Run the comprehensive test suite:

```bash
# Component tests (no LLM calls)
python tests/test_enhanced_rag.py

# End-to-end test with real indexing and LLM
python tests/test_e2e_flow.py
```

**Test Coverage:**
- AST chunking for Python/JavaScript
- Knowledge graph construction and traversal
- Framework detection (Laravel, Django, FastAPI, Flask)
- Framework symbol extraction
- File category classification (controller, view, model, etc.)
- Query intent classification (LOGIC, PRESENTATION, CONFIG, DATA, etc.)
- Multi-stage retrieval with intent-aware category boosting
- Context enrichment
- Token counting

**Manual Testing Examples:**

```python
# Test file classification
from src.frameworks.file_classifier import FileClassifier

classifier = FileClassifier(framework="laravel")
category, priority = classifier.classify("app/Http/Controllers/AuthController.php")
# (CONTROLLER, 1.0)

category, priority = classifier.classify("resources/views/emails/welcome.blade.php")
# (VIEW, 0.25)

# Test query intent
from src.query_intent import QueryIntentClassifier

intent_classifier = QueryIntentClassifier()
intent, confidence, scores = intent_classifier.classify_with_confidence(
    "how is forgot password handled?"
)
# (LOGIC, 0.85, {...})

intent, confidence, scores = intent_classifier.classify_with_confidence(
    "why is the submit button misaligned?"
)
# (PRESENTATION, 0.90, {...})
```

---

## Key Takeaways for AI Engineers

1. **AST > Regex**: Always use proper parsers for code analysis. Tree-sitter is the industry standard.

2. **Two-Stage Reasoning**: For complex tasks, let the LLM first "plan" (identify scope) then "execute" (detailed analysis).

3. **Graph Algorithms Matter**: PageRank, centrality scoring, and graph traversal are directly applicable to code understanding.

4. **Hybrid Approaches Win**: Don't abandon vector search—combine it with structured approaches.

5. **Graceful Degradation**: Always have fallbacks (if map fails -> use vector search, if JSON fails -> use regex).

6. **Token Efficiency**: Pre-compute and cache expensive operations (like map formatting).

7. **Multi-Language Support**: Design for extensibility from day one.

8. **Multi-Stage Retrieval**: Vector search alone isn't enough. Graph expansion + reranking dramatically improves precision.

9. **Framework Awareness**: Extracting domain-specific symbols (routes, roles, models) provides valuable context for code questions.

10. **Context Enrichment**: Adding file headers, imports, and parent class info helps the LLM understand code in context.

11. **Query Intent Matters**: Static file priorities break for different query types. A LOGIC query should boost controllers; a PRESENTATION query should boost views. Always make weights dynamic based on query intent.

12. **Stage Placement is Critical**: Apply category boosting BEFORE graph expansion and reranking—if relevant files are filtered out early, they can't be recovered later.

13. **File Classification**: Framework-aware file classification (controller, view, model, config, etc.) enables intelligent retrieval boosting without hard-coding file paths.

---

## Exercises

1. **Add a new language**: Implement tree-sitter parsing for a language not currently supported (e.g., Swift, Haskell).

2. **Improve call graph**: Modify the parser to track which functions call which, and update centrality scoring.

3. **Build a code search UI**: Create a web interface that visualizes the repo map as an interactive graph.

4. **Implement cross-file type tracking**: When a function returns `User`, link it to the `User` class definition.

5. **Add test coverage analysis**: Parse test files and link them to the functions they test.

---

*This guide was created for the RepoChat project. For questions or contributions, see the project repository.*
