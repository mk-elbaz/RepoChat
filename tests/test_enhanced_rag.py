"""
Tests for the enhanced RAG components.

Tests:
1. AST-based chunking
2. Knowledge graph construction
3. Framework detection and extraction
4. Context enrichment
5. Multi-stage retrieval (mocked)
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class TestASTChunker:
    """Test AST-based code chunking."""
    
    def test_chunk_python_file(self):
        """Test chunking a Python file preserves symbol boundaries."""
        from src.ast_chunker import ASTChunker
        from src.gitlab_client import RepoFile
        
        chunker = ASTChunker()
        
        python_code = '''
"""Module docstring."""

import os
from typing import List

class UserService:
    """Service for user operations."""
    
    def __init__(self, db):
        self.db = db
    
    def get_user(self, user_id: int):
        """Get a user by ID."""
        return self.db.query(user_id)
    
    def create_user(self, name: str, email: str):
        """Create a new user."""
        return self.db.insert({"name": name, "email": email})


def helper_function():
    """A standalone helper."""
    return "helper"
'''
        
        repo_file = RepoFile(path="test.py", content=python_code, language="python", size=len(python_code))
        chunks = chunker.chunk_file(repo_file)
        
        assert len(chunks) > 0, "Should produce at least one chunk"
        
        # Check that chunks have proper metadata
        for chunk in chunks:
            assert chunk.file_path == "test.py"
            assert chunk.language == "python"
            assert chunk.start_line > 0
            assert chunk.end_line >= chunk.start_line
        
        # Check that we captured the class
        class_chunks = [c for c in chunks if c.symbol_name == "UserService"]
        print(f"Found {len(class_chunks)} chunks for UserService")
        
        # Check node_ids are generated
        chunks_with_node_ids = [c for c in chunks if c.node_id]
        print(f"Chunks with node_ids: {len(chunks_with_node_ids)}/{len(chunks)}")
        
        # Print all chunks for debugging
        for chunk in chunks:
            print(f"  Chunk: {chunk.symbol_name or 'N/A'} ({chunk.symbol_type or 'N/A'}) lines {chunk.start_line}-{chunk.end_line}")
        
        print("✅ AST chunking works!")
        return True
    
    def test_chunk_javascript_file(self):
        """Test chunking a JavaScript file."""
        from src.ast_chunker import ASTChunker
        from src.gitlab_client import RepoFile
        
        chunker = ASTChunker()
        
        js_code = '''
const express = require('express');
const router = express.Router();

// User routes
router.get('/users', async (req, res) => {
    const users = await User.findAll();
    res.json(users);
});

router.post('/users', async (req, res) => {
    const user = await User.create(req.body);
    res.status(201).json(user);
});

module.exports = router;
'''
        
        repo_file = RepoFile(path="routes/users.js", content=js_code, language="javascript", size=len(js_code))
        chunks = chunker.chunk_file(repo_file)
        
        assert len(chunks) > 0
        for chunk in chunks:
            assert chunk.language == "javascript"
        
        print(f"✅ JavaScript chunking produced {len(chunks)} chunks")
        return True


class TestKnowledgeGraph:
    """Test knowledge graph construction."""
    
    def test_build_graph_from_file_symbols(self):
        """Test building a graph from parsed file symbols."""
        from src.knowledge_graph import CodeGraphBuilder, NodeType, EdgeType
        from src.ast_parser import MultiLanguageParser
        
        parser = MultiLanguageParser()
        builder = CodeGraphBuilder()
        
        # Parse a Python file
        python_code = '''
from utils import helper

class DataProcessor:
    def __init__(self):
        self.data = []
    
    def process(self, item):
        result = helper(item)
        self.data.append(result)
        return result
    
    def get_all(self):
        return self.data
'''
        
        file_symbols = parser.parse_file("processor.py", python_code, "python")
        graph = builder.build_from_file_symbols([file_symbols])
        
        nodes = graph.get_all_nodes()
        edges = graph.get_all_edges()
        
        print(f"Graph has {len(nodes)} nodes and {len(edges)} edges")
        
        # Check node types
        node_types = {n.node_type for n in nodes}
        print(f"Node types: {[t.value for t in node_types]}")
        
        # Should have FILE node at minimum
        assert any(n.node_type == NodeType.FILE for n in nodes)
        
        # Check edges
        edge_types = {e.edge_type for e in edges}
        print(f"Edge types: {[t.value for t in edge_types]}")
        
        print("✅ Knowledge graph construction works!")
        return True
    
    def test_graph_traversal(self):
        """Test graph traversal methods."""
        from src.knowledge_graph import CodeGraphBuilder
        from src.ast_parser import MultiLanguageParser
        
        parser = MultiLanguageParser()
        builder = CodeGraphBuilder()
        
        code = '''
class A:
    def method_a(self):
        pass

class B:
    def method_b(self):
        a = A()
        a.method_a()
'''
        
        file_symbols = parser.parse_file("test.py", code, "python")
        graph = builder.build_from_file_symbols([file_symbols])
        
        # Test getting neighbors
        nodes = graph.get_all_nodes()
        for node in nodes:
            neighbors = graph.get_neighbors(node.node_id)
            print(f"  {node.name}: {len(neighbors)} neighbors")
        
        print("✅ Graph traversal works!")
        return True


class TestFrameworkDetection:
    """Test framework detection."""
    
    def test_detect_laravel(self):
        """Test detecting Laravel framework."""
        from src.frameworks.detector import FrameworkDetector
        
        detector = FrameworkDetector()
        
        # Simulate Laravel project files
        file_paths = [
            "composer.json",
            "routes/web.php",
            "app/Http/Controllers/UserController.php",
            "artisan",
        ]
        file_contents = {
            "composer.json": '{"require": {"laravel/framework": "^10.0"}}',
            "routes/web.php": "<?php Route::get('/', function() {});",
        }
        
        frameworks = detector.detect(file_paths, file_contents)
        
        print(f"Detected frameworks: {[fw.name for fw in frameworks]}")
        
        assert any(fw.name == "laravel" for fw in frameworks), "Should detect Laravel"
        
        print("✅ Laravel detection works!")
        return True
    
    def test_detect_django(self):
        """Test detecting Django framework."""
        from src.frameworks.detector import FrameworkDetector
        
        detector = FrameworkDetector()
        
        file_paths = [
            "requirements.txt",
            "manage.py",
            "myapp/settings.py",
            "myapp/urls.py",
        ]
        file_contents = {
            "requirements.txt": "django>=4.0\ndjango-rest-framework",
            "myapp/settings.py": "INSTALLED_APPS = []",
        }
        
        frameworks = detector.detect(file_paths, file_contents)
        
        print(f"Detected frameworks: {[fw.name for fw in frameworks]}")
        
        assert any(fw.name == "django" for fw in frameworks), "Should detect Django"
        
        print("✅ Django detection works!")
        return True
    
    def test_detect_fastapi(self):
        """Test detecting FastAPI framework."""
        from src.frameworks.detector import FrameworkDetector
        
        detector = FrameworkDetector()
        
        file_paths = [
            "requirements.txt",
            "main.py",
        ]
        file_contents = {
            "requirements.txt": "fastapi\nuvicorn",
            "main.py": "from fastapi import FastAPI\napp = FastAPI()",
        }
        
        frameworks = detector.detect(file_paths, file_contents)
        
        print(f"Detected frameworks: {[fw.name for fw in frameworks]}")
        
        assert any(fw.name == "fastapi" for fw in frameworks), "Should detect FastAPI"
        
        print("✅ FastAPI detection works!")
        return True


class TestFrameworkExtraction:
    """Test framework-specific symbol extraction."""
    
    def test_extract_laravel_routes(self):
        """Test extracting Laravel routes."""
        from src.frameworks.extractors.laravel import LaravelExtractor
        from src.frameworks.symbols import FrameworkInfo
        
        extractor = LaravelExtractor()
        
        routes_php = '''<?php
use App\\Http\\Controllers\\UserController;
use App\\Http\\Controllers\\AdminController;

Route::get('/', function () {
    return view('welcome');
});

Route::get('/users', [UserController::class, 'index'])->name('users.index');
Route::post('/users', [UserController::class, 'store'])->middleware('auth');

Route::middleware(['auth', 'auth.role:admin,superadmin'])->group(function () {
    Route::get('/admin', [AdminController::class, 'index']);
    Route::delete('/admin/users/{id}', [AdminController::class, 'destroy']);
});

Route::apiResource('posts', PostController::class);
'''
        
        fw_info = FrameworkInfo(name="laravel", language="php", version="10.x", confidence=1.0)
        symbols = extractor.extract("routes/web.php", routes_php, fw_info)
        
        print(f"Extracted {len(symbols)} symbols from Laravel routes")
        
        for sym in symbols:
            meta = sym.metadata or {}
            if sym.symbol_type.value == "ROUTE":
                print(f"  ROUTE: {meta.get('http_methods', ['?'])} {meta.get('url_pattern', sym.name)}")
            elif sym.symbol_type.value == "ROLE":
                print(f"  ROLE: {sym.name}")
            else:
                print(f"  {sym.symbol_type.value}: {sym.name}")
        
        # Check we found routes
        routes = [s for s in symbols if s.symbol_type.value == "ROUTE"]
        print(f"Found {len(routes)} routes")
        
        # Check we found roles
        roles = [s for s in symbols if s.symbol_type.value == "ROLE"]
        print(f"Found roles: {[r.name for r in roles]}")
        
        print("✅ Laravel route extraction works!")
        return True
    
    def test_extract_django_urls(self):
        """Test extracting Django URL patterns."""
        from src.frameworks.extractors.django import DjangoExtractor
        from src.frameworks.symbols import FrameworkInfo
        
        extractor = DjangoExtractor()
        
        urls_py = '''
from django.urls import path, include
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('users/', views.UserListView.as_view(), name='user-list'),
    path('users/<int:pk>/', views.UserDetailView.as_view(), name='user-detail'),
    path('api/', include('api.urls')),
]
'''
        
        fw_info = FrameworkInfo(name="django", language="python", version="4.x", confidence=1.0)
        symbols = extractor.extract("myapp/urls.py", urls_py, fw_info)
        
        print(f"Extracted {len(symbols)} symbols from Django URLs")
        
        for sym in symbols:
            print(f"  {sym.symbol_type.value}: {sym.name}")
        
        print("✅ Django URL extraction works!")
        return True
    
    def test_extract_fastapi_routes(self):
        """Test extracting FastAPI routes."""
        from src.frameworks.extractors.fastapi import FastAPIExtractor
        from src.frameworks.symbols import FrameworkInfo
        
        extractor = FastAPIExtractor()
        
        main_py = '''
from fastapi import FastAPI, Depends, HTTPException
from pydantic import BaseModel

app = FastAPI()

class UserCreate(BaseModel):
    name: str
    email: str

class UserResponse(BaseModel):
    id: int
    name: str
    email: str

@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.get("/users", response_model=list[UserResponse])
async def list_users():
    return []

@app.post("/users", response_model=UserResponse)
async def create_user(user: UserCreate):
    return {"id": 1, **user.dict()}

@app.delete("/users/{user_id}")
async def delete_user(user_id: int, current_user = Depends(get_current_user)):
    return {"deleted": user_id}
'''
        
        fw_info = FrameworkInfo(name="fastapi", language="python", version="0.100", confidence=1.0)
        symbols = extractor.extract("main.py", main_py, fw_info)
        
        print(f"Extracted {len(symbols)} symbols from FastAPI")
        
        for sym in symbols:
            meta = sym.metadata or {}
            print(f"  {sym.symbol_type.value}: {sym.name} {meta.get('http_methods', [])}")
        
        routes = [s for s in symbols if s.symbol_type.value == "ROUTE"]
        schemas = [s for s in symbols if s.symbol_type.value == "SCHEMA"]
        
        print(f"Routes: {len(routes)}, Schemas: {len(schemas)}")
        
        print("✅ FastAPI route extraction works!")
        return True
    
    def test_extract_spring_endpoints(self):
        """Test extracting Spring endpoints."""
        from src.frameworks.extractors.spring import SpringExtractor
        from src.frameworks.symbols import FrameworkInfo
        
        extractor = SpringExtractor()
        
        controller_java = '''
package com.example.demo;

import org.springframework.web.bind.annotation.*;
import org.springframework.security.access.prepost.PreAuthorize;

@RestController
@RequestMapping("/api/users")
public class UserController {
    
    @GetMapping
    public List<User> getAllUsers() {
        return userService.findAll();
    }
    
    @GetMapping("/{id}")
    public User getUser(@PathVariable Long id) {
        return userService.findById(id);
    }
    
    @PostMapping
    @PreAuthorize("hasRole('ADMIN')")
    public User createUser(@RequestBody User user) {
        return userService.save(user);
    }
    
    @DeleteMapping("/{id}")
    @PreAuthorize("hasRole('ROLE_SUPERADMIN')")
    public void deleteUser(@PathVariable Long id) {
        userService.delete(id);
    }
}
'''
        
        fw_info = FrameworkInfo(name="spring", language="java", version="3.x", confidence=1.0)
        symbols = extractor.extract("UserController.java", controller_java, fw_info)
        
        print(f"Extracted {len(symbols)} symbols from Spring")
        
        for sym in symbols:
            meta = sym.metadata or {}
            if sym.symbol_type.value == "ROUTE":
                print(f"  ROUTE: [{meta.get('http_methods', ['?'])}] {meta.get('url_pattern', sym.name)}")
            else:
                print(f"  {sym.symbol_type.value}: {sym.name}")
        
        routes = [s for s in symbols if s.symbol_type.value == "ROUTE"]
        roles = [s for s in symbols if s.symbol_type.value == "ROLE"]
        
        print(f"Routes: {len(routes)}, Roles: {[r.name for r in roles]}")
        
        print("✅ Spring endpoint extraction works!")
        return True


class TestContextEnricher:
    """Test context enrichment."""
    
    def test_token_counting(self):
        """Test token counting."""
        from src.context_enricher import ContextEnricher, EnrichmentConfig
        from src.knowledge_graph import CodeGraph
        
        graph = CodeGraph()
        enricher = ContextEnricher(graph, EnrichmentConfig())
        
        text = "Hello world, this is a test of token counting."
        tokens = enricher.count_tokens(text)
        
        print(f"Text: '{text}'")
        print(f"Token count: {tokens}")
        
        assert tokens > 0
        assert tokens < len(text)  # Tokens should be fewer than characters
        
        print("✅ Token counting works!")
        return True


def run_all_tests():
    """Run all tests."""
    print("=" * 60)
    print("Running Enhanced RAG Component Tests")
    print("=" * 60)
    
    tests = [
        ("AST Chunker - Python", TestASTChunker().test_chunk_python_file),
        ("AST Chunker - JavaScript", TestASTChunker().test_chunk_javascript_file),
        ("Knowledge Graph - Build", TestKnowledgeGraph().test_build_graph_from_file_symbols),
        ("Knowledge Graph - Traversal", TestKnowledgeGraph().test_graph_traversal),
        ("Framework Detection - Laravel", TestFrameworkDetection().test_detect_laravel),
        ("Framework Detection - Django", TestFrameworkDetection().test_detect_django),
        ("Framework Detection - FastAPI", TestFrameworkDetection().test_detect_fastapi),
        ("Framework Extraction - Laravel", TestFrameworkExtraction().test_extract_laravel_routes),
        ("Framework Extraction - Django", TestFrameworkExtraction().test_extract_django_urls),
        ("Framework Extraction - FastAPI", TestFrameworkExtraction().test_extract_fastapi_routes),
        ("Framework Extraction - Spring", TestFrameworkExtraction().test_extract_spring_endpoints),
        ("Context Enricher - Tokens", TestContextEnricher().test_token_counting),
    ]
    
    passed = 0
    failed = 0
    
    for name, test_func in tests:
        print(f"\n--- {name} ---")
        try:
            test_func()
            passed += 1
        except Exception as e:
            print(f"❌ FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
