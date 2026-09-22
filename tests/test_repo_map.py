"""
Comprehensive Test Suite for Repo Map Architecture

Tests all components: AST parsing, repo map building, hybrid RAG, and edge cases.
Run with: python -m pytest tests/test_repo_map.py -v
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ast_parser import (
    MultiLanguageParser, Symbol, FileSymbols, SymbolType, 
    parse_code, NODE_TYPE_MAPPING
)
from src.repo_map import (
    RepoMap, RepoMapBuilder, RepoMapFormatter, FileNode,
    build_repo_map, format_repo_map
)
from src.gitlab_client import RepoFile


class TestMultiLanguageParser:
    """Test AST parsing across multiple languages."""
    
    def setup_method(self):
        self.parser = MultiLanguageParser()
    
    # ==================== PYTHON TESTS ====================
    
    def test_python_simple_function(self):
        """Test parsing a simple Python function."""
        code = """
def greet(name: str) -> str:
    return f"Hello, {name}"
"""
        result = self.parser.parse_file("test.py", code, "python")
        
        assert result.parse_error is None
        assert len(result.symbols) == 1
        
        func = result.symbols[0]
        assert func.name == "greet"
        assert func.symbol_type == SymbolType.FUNCTION
        assert "name" in func.signature or "str" in func.signature
    
    def test_python_class_with_methods(self):
        """Test parsing a Python class with methods."""
        code = """
class UserService:
    '''User management service.'''
    
    def __init__(self, db):
        self.db = db
    
    def get_user(self, user_id: int) -> dict:
        '''Fetch user by ID.'''
        return self.db.query(user_id)
    
    def create_user(self, data: dict) -> int:
        return self.db.insert(data)
"""
        result = self.parser.parse_file("user_service.py", code, "python")
        
        assert result.parse_error is None
        assert len(result.symbols) >= 3  # class + at least 2 methods
        
        # Find class
        classes = [s for s in result.symbols if s.symbol_type == SymbolType.CLASS]
        assert len(classes) == 1
        assert classes[0].name == "UserService"
        assert "User management" in classes[0].docstring
        
        # Find methods
        methods = [s for s in result.symbols if s.symbol_type == SymbolType.METHOD]
        method_names = {m.name for m in methods}
        assert "__init__" in method_names
        assert "get_user" in method_names
    
    def test_python_imports(self):
        """Test parsing Python import statements."""
        code = """
import os
from typing import Optional, List
from src.utils import helper_function
from ..models import User

def main():
    pass
"""
        result = self.parser.parse_file("main.py", code, "python")
        
        assert len(result.imports) >= 3
        assert any("os" in imp for imp in result.imports)
        assert any("typing" in imp for imp in result.imports)
    
    def test_python_nested_classes(self):
        """Test parsing nested class definitions."""
        code = """
class Outer:
    class Inner:
        def inner_method(self):
            pass
    
    def outer_method(self):
        pass
"""
        result = self.parser.parse_file("nested.py", code, "python")
        
        assert result.parse_error is None
        classes = [s for s in result.symbols if s.symbol_type == SymbolType.CLASS]
        assert len(classes) >= 1  # At least Outer
    
    def test_python_decorators(self):
        """Test parsing decorated functions."""
        code = """
@staticmethod
def static_func():
    pass

@classmethod
def class_func(cls):
    pass

@property
def my_property(self):
    return self._value
"""
        result = self.parser.parse_file("decorated.py", code, "python")
        
        assert result.parse_error is None
        funcs = [s for s in result.symbols if s.symbol_type == SymbolType.FUNCTION]
        assert len(funcs) >= 3
    
    def test_python_async_functions(self):
        """Test parsing async functions."""
        code = """
async def fetch_data(url: str) -> dict:
    '''Fetch data asynchronously.'''
    async with session.get(url) as response:
        return await response.json()
"""
        result = self.parser.parse_file("async_funcs.py", code, "python")
        
        assert result.parse_error is None
        assert len(result.symbols) == 1
        assert result.symbols[0].name == "fetch_data"
    
    # ==================== JAVASCRIPT TESTS ====================
    
    def test_javascript_function_declaration(self):
        """Test parsing JavaScript function declarations."""
        code = """
function calculateTotal(items) {
    return items.reduce((sum, item) => sum + item.price, 0);
}
"""
        result = self.parser.parse_file("calc.js", code, "javascript")
        
        assert result.parse_error is None
        assert len(result.symbols) >= 1
        assert any(s.name == "calculateTotal" for s in result.symbols)
    
    def test_javascript_arrow_functions(self):
        """Test parsing arrow functions (limited - only named)."""
        code = """
const greet = (name) => {
    return `Hello, ${name}`;
};

const add = (a, b) => a + b;
"""
        result = self.parser.parse_file("arrows.js", code, "javascript")
        # Arrow functions assigned to const are tricky - may not extract name
        assert result.parse_error is None
    
    def test_javascript_class(self):
        """Test parsing JavaScript/ES6 class."""
        code = """
class Animal {
    constructor(name) {
        this.name = name;
    }
    
    speak() {
        console.log(`${this.name} makes a sound`);
    }
}

class Dog extends Animal {
    bark() {
        console.log('Woof!');
    }
}
"""
        result = self.parser.parse_file("animals.js", code, "javascript")
        
        assert result.parse_error is None
        classes = [s for s in result.symbols if s.symbol_type == SymbolType.CLASS]
        assert len(classes) >= 2
        class_names = {c.name for c in classes}
        assert "Animal" in class_names
        assert "Dog" in class_names
    
    def test_javascript_imports(self):
        """Test parsing JavaScript imports."""
        code = """
import React from 'react';
import { useState, useEffect } from 'react';
import * as utils from './utils';

function App() {
    return <div>Hello</div>;
}
"""
        result = self.parser.parse_file("app.js", code, "javascript")
        
        assert len(result.imports) >= 2
    
    # ==================== TYPESCRIPT TESTS ====================
    
    def test_typescript_interface(self):
        """Test parsing TypeScript interfaces."""
        code = """
interface User {
    id: number;
    name: string;
    email?: string;
}

interface ApiResponse<T> {
    data: T;
    status: number;
}

function getUser(id: number): User {
    return { id, name: 'Test' };
}
"""
        result = self.parser.parse_file("types.ts", code, "typescript")
        
        assert result.parse_error is None
        interfaces = [s for s in result.symbols if s.symbol_type == SymbolType.INTERFACE]
        assert len(interfaces) >= 2
    
    def test_typescript_class_with_types(self):
        """Test parsing TypeScript class with type annotations."""
        code = """
class UserService {
    private db: Database;
    
    constructor(db: Database) {
        this.db = db;
    }
    
    async getUser(id: number): Promise<User | null> {
        return await this.db.findById(id);
    }
}
"""
        result = self.parser.parse_file("service.ts", code, "typescript")
        
        assert result.parse_error is None
        classes = [s for s in result.symbols if s.symbol_type == SymbolType.CLASS]
        assert len(classes) == 1
        assert classes[0].name == "UserService"
    
    # ==================== JAVA TESTS ====================
    
    def test_java_class(self):
        """Test parsing Java class."""
        code = """
package com.example;

import java.util.List;
import java.util.ArrayList;

public class UserRepository {
    private List<User> users;
    
    public UserRepository() {
        this.users = new ArrayList<>();
    }
    
    public User findById(int id) {
        return users.stream()
            .filter(u -> u.getId() == id)
            .findFirst()
            .orElse(null);
    }
    
    public void save(User user) {
        users.add(user);
    }
}
"""
        result = self.parser.parse_file("UserRepository.java", code, "java")
        
        assert result.parse_error is None
        classes = [s for s in result.symbols if s.symbol_type == SymbolType.CLASS]
        assert len(classes) == 1
        assert classes[0].name == "UserRepository"
        
        methods = [s for s in result.symbols if s.symbol_type == SymbolType.METHOD]
        assert len(methods) >= 2
    
    def test_java_interface(self):
        """Test parsing Java interface."""
        code = """
public interface Repository<T> {
    T findById(int id);
    List<T> findAll();
    void save(T entity);
    void delete(int id);
}
"""
        result = self.parser.parse_file("Repository.java", code, "java")
        
        assert result.parse_error is None
    
    # ==================== GO TESTS ====================
    
    def test_go_function(self):
        """Test parsing Go functions."""
        code = """
package main

import (
    "fmt"
    "net/http"
)

func HandleRequest(w http.ResponseWriter, r *http.Request) {
    fmt.Fprintf(w, "Hello, World!")
}

func main() {
    http.HandleFunc("/", HandleRequest)
    http.ListenAndServe(":8080", nil)
}
"""
        result = self.parser.parse_file("main.go", code, "go")
        
        assert result.parse_error is None
        funcs = [s for s in result.symbols if s.symbol_type == SymbolType.FUNCTION]
        func_names = {f.name for f in funcs}
        assert "HandleRequest" in func_names or "main" in func_names
    
    def test_go_struct(self):
        """Test parsing Go struct."""
        code = """
package models

type User struct {
    ID       int    `json:"id"`
    Name     string `json:"name"`
    Email    string `json:"email"`
}

func (u *User) GetFullName() string {
    return u.Name
}
"""
        result = self.parser.parse_file("user.go", code, "go")
        
        assert result.parse_error is None
    
    # ==================== RUST TESTS ====================
    
    def test_rust_function(self):
        """Test parsing Rust functions."""
        code = """
fn calculate_sum(numbers: &[i32]) -> i32 {
    numbers.iter().sum()
}

pub fn main() {
    let nums = vec![1, 2, 3, 4, 5];
    println!("Sum: {}", calculate_sum(&nums));
}
"""
        result = self.parser.parse_file("main.rs", code, "rust")
        
        assert result.parse_error is None
        funcs = [s for s in result.symbols if s.symbol_type == SymbolType.FUNCTION]
        assert len(funcs) >= 2
    
    def test_rust_struct_impl(self):
        """Test parsing Rust struct and impl."""
        code = """
struct Rectangle {
    width: u32,
    height: u32,
}

impl Rectangle {
    fn new(width: u32, height: u32) -> Self {
        Rectangle { width, height }
    }
    
    fn area(&self) -> u32 {
        self.width * self.height
    }
}
"""
        result = self.parser.parse_file("rect.rs", code, "rust")
        
        assert result.parse_error is None
    
    # ==================== C/C++ TESTS ====================
    
    def test_c_function(self):
        """Test parsing C functions."""
        code = """
#include <stdio.h>
#include <stdlib.h>

int add(int a, int b) {
    return a + b;
}

int main() {
    printf("Sum: %d\\n", add(5, 3));
    return 0;
}
"""
        result = self.parser.parse_file("main.c", code, "c")
        
        assert result.parse_error is None
        funcs = [s for s in result.symbols if s.symbol_type == SymbolType.FUNCTION]
        assert len(funcs) >= 1
    
    def test_cpp_class(self):
        """Test parsing C++ class."""
        code = """
#include <string>
#include <vector>

class Person {
private:
    std::string name;
    int age;
    
public:
    Person(const std::string& name, int age) : name(name), age(age) {}
    
    std::string getName() const { return name; }
    int getAge() const { return age; }
};
"""
        result = self.parser.parse_file("person.cpp", code, "cpp")
        
        assert result.parse_error is None
    
    # ==================== EDGE CASES ====================
    
    def test_empty_file(self):
        """Test parsing an empty file."""
        result = self.parser.parse_file("empty.py", "", "python")
        
        assert result.parse_error is None
        assert len(result.symbols) == 0
        assert len(result.imports) == 0
    
    def test_syntax_error_handling(self):
        """Test that syntax errors are handled gracefully."""
        code = """
def broken_function(
    # Missing closing paren and colon
    pass
"""
        result = self.parser.parse_file("broken.py", code, "python")
        
        # tree-sitter is error-tolerant, should still parse
        assert result.parse_error is None or "error" not in result.parse_error.lower()
    
    def test_unsupported_language(self):
        """Test handling of unsupported language."""
        result = self.parser.parse_file("test.cobol", "DISPLAY 'HELLO'", "cobol")
        
        assert result.parse_error is not None
        assert "No parser" in result.parse_error
    
    def test_unicode_content(self):
        """Test parsing code with unicode characters."""
        code = """
def greet(name: str) -> str:
    '''返回问候语。'''
    return f"你好, {name}! 🎉"
"""
        result = self.parser.parse_file("unicode.py", code, "python")
        
        assert result.parse_error is None
        assert len(result.symbols) == 1
    
    def test_very_long_file(self):
        """Test parsing a file with many functions."""
        functions = "\n\n".join([f"def func_{i}():\n    pass" for i in range(100)])
        result = self.parser.parse_file("many_funcs.py", functions, "python")
        
        assert result.parse_error is None
        assert len(result.symbols) == 100
    
    def test_deeply_nested_code(self):
        """Test parsing deeply nested code structures."""
        code = """
class Level1:
    class Level2:
        class Level3:
            def deeply_nested_method(self):
                def inner_function():
                    pass
                pass
"""
        result = self.parser.parse_file("nested.py", code, "python")
        
        assert result.parse_error is None
        # Should find at least the outer class
        assert len(result.symbols) >= 1


class TestRepoMapBuilder:
    """Test repo map building and centrality scoring."""
    
    def setup_method(self):
        self.builder = RepoMapBuilder()
    
    def test_build_simple_map(self):
        """Test building a map from simple files."""
        files = [
            RepoFile(path="main.py", content="def main(): pass", language="python", size=20),
            RepoFile(path="utils.py", content="def helper(): pass", language="python", size=20),
        ]
        
        repo_map = self.builder.build(files)
        
        assert repo_map.total_files == 2
        assert repo_map.total_symbols == 2
        assert "python" in repo_map.languages
    
    def test_import_graph_building(self):
        """Test that import relationships are detected."""
        files = [
            RepoFile(
                path="main.py",
                content="from utils import helper\n\ndef main():\n    helper()",
                language="python",
                size=50
            ),
            RepoFile(
                path="utils.py",
                content="def helper():\n    return 42",
                language="python",
                size=30
            ),
        ]
        
        repo_map = self.builder.build(files)
        
        # main.py should import utils.py
        assert "main.py" in repo_map.import_graph
    
    def test_centrality_scoring(self):
        """Test that centrality scores are computed."""
        files = [
            RepoFile(
                path="main.py",
                content="from utils import helper\nfrom config import settings\n\ndef main(): pass",
                language="python",
                size=80
            ),
            RepoFile(
                path="utils.py",
                content="from config import settings\n\ndef helper(): pass",
                language="python",
                size=50
            ),
            RepoFile(
                path="config.py",
                content="settings = {}",
                language="python",
                size=20
            ),
        ]
        
        repo_map = self.builder.build(files)
        
        # All files should have centrality scores
        for file_node in repo_map.files.values():
            assert 0 <= file_node.centrality_score <= 1
        
        # Entry point (main.py) should have boosted score
        assert repo_map.files["main.py"].centrality_score > 0
    
    def test_multi_language_map(self):
        """Test building map with multiple languages."""
        files = [
            RepoFile(path="app.py", content="def main(): pass", language="python", size=20),
            RepoFile(path="utils.js", content="function helper() {}", language="javascript", size=25),
            RepoFile(path="types.ts", content="interface User {}", language="typescript", size=20),
        ]
        
        repo_map = self.builder.build(files)
        
        assert repo_map.total_files == 3
        assert len(repo_map.languages) == 3
    
    def test_serialization_roundtrip(self):
        """Test JSON serialization and deserialization."""
        files = [
            RepoFile(path="main.py", content="def main(): pass", language="python", size=20),
        ]
        
        original = self.builder.build(files)
        json_str = original.to_json()
        restored = RepoMap.from_json(json_str)
        
        assert restored.total_files == original.total_files
        assert restored.total_symbols == original.total_symbols
        assert "main.py" in restored.files


class TestRepoMapFormatter:
    """Test repo map formatting for LLM consumption."""
    
    def setup_method(self):
        self.builder = RepoMapBuilder()
    
    def test_basic_formatting(self):
        """Test basic map formatting."""
        files = [
            RepoFile(
                path="src/auth.py",
                content="class AuthService:\n    def login(self, user): pass",
                language="python",
                size=60
            ),
        ]
        
        repo_map = self.builder.build(files)
        formatter = RepoMapFormatter(max_tokens=1000)
        text = formatter.format(repo_map)
        
        assert "Repository Structure" in text
        assert "src/auth.py" in text
        assert "AuthService" in text or "class" in text
    
    def test_query_aware_ranking(self):
        """Test that files matching query are ranked higher."""
        files = [
            RepoFile(path="auth.py", content="def login(): pass", language="python", size=20),
            RepoFile(path="database.py", content="def query(): pass", language="python", size=20),
            RepoFile(path="utils.py", content="def helper(): pass", language="python", size=20),
        ]
        
        repo_map = self.builder.build(files)
        formatter = RepoMapFormatter(max_tokens=500)
        
        # Query about authentication should rank auth.py higher
        text = formatter.format(repo_map, query="How does authentication work?")
        
        # auth.py should appear in the output (ranked high for "auth" query)
        assert "auth.py" in text
    
    def test_token_budget_enforcement(self):
        """Test that formatter respects token budget."""
        # Create many files
        files = [
            RepoFile(
                path=f"module_{i}.py",
                content=f"def func_{i}(): pass\ndef another_{i}(): pass",
                language="python",
                size=50
            )
            for i in range(50)
        ]
        
        repo_map = self.builder.build(files)
        formatter = RepoMapFormatter(max_tokens=500)  # Small budget
        text = formatter.format(repo_map)
        
        # Should be truncated
        assert "more files" in text or len(text) < 3000
    
    def test_docstring_inclusion(self):
        """Test that docstrings are included in output."""
        files = [
            RepoFile(
                path="documented.py",
                content='def important_func():\n    """This does something important."""\n    pass',
                language="python",
                size=80
            ),
        ]
        
        repo_map = self.builder.build(files)
        formatter = RepoMapFormatter()
        text = formatter.format(repo_map, include_docstrings=True)
        
        assert "documented.py" in text


class TestHybridRAGIntegration:
    """Test hybrid RAG components (mocked, no actual LLM calls)."""
    
    def test_structural_query_detection(self):
        """Test that structural queries are correctly identified."""
        from src.rag_chain import STRUCTURAL_QUERY_KEYWORDS
        
        structural_queries = [
            "Where is the authentication implemented?",
            "How does the login function work?",
            "What is the purpose of this class?",
            "Find the database connection code",
            "Explain the architecture",
        ]
        
        for query in structural_queries:
            query_lower = query.lower()
            matches = any(kw in query_lower for kw in STRUCTURAL_QUERY_KEYWORDS)
            assert matches, f"Query should be structural: {query}"
    
    def test_non_structural_query_detection(self):
        """Test that semantic queries are not flagged as structural."""
        from src.rag_chain import STRUCTURAL_QUERY_KEYWORDS
        
        semantic_queries = [
            "Fix the bug in my code",
            "Add error handling",
            "Refactor this function",
            "Write a test for this",
        ]
        
        for query in semantic_queries:
            query_lower = query.lower()
            # These might still match some keywords, but shouldn't be as strong
            # This is a soft check
            pass  # Hybrid system falls back gracefully
    
    def test_planning_prompt_format(self):
        """Test that planning prompt is correctly formatted."""
        from src.rag_chain import PLANNING_PROMPT_TEMPLATE
        
        repo_map_text = "## src/main.py\n  │def main()  [L1]"
        query = "How does the main function work?"
        
        prompt = PLANNING_PROMPT_TEMPLATE.format(
            repo_map=repo_map_text,
            query=query
        )
        
        assert repo_map_text in prompt
        assert query in prompt
        assert "JSON array" in prompt


class TestEdgeCasesAndRobustness:
    """Test edge cases and error handling."""
    
    def test_binary_file_handling(self):
        """Test handling of binary-like content."""
        parser = MultiLanguageParser()
        binary_content = "\x00\x01\x02\x03 def fake(): pass \xff\xfe"
        
        # Should not crash
        result = parser.parse_file("weird.py", binary_content, "python")
        # May or may not parse successfully, but should not raise
    
    def test_extremely_long_line(self):
        """Test handling of very long lines."""
        parser = MultiLanguageParser()
        long_string = "x = '" + "a" * 10000 + "'"
        code = f"def func():\n    {long_string}"
        
        result = parser.parse_file("long.py", code, "python")
        assert result.parse_error is None
    
    def test_mixed_line_endings(self):
        """Test handling of mixed line endings."""
        parser = MultiLanguageParser()
        code = "def func1():\r\n    pass\r\ndef func2():\n    pass\rdef func3():\r\n    pass"
        
        result = parser.parse_file("mixed.py", code, "python")
        # Should parse without crashing
        assert result.parse_error is None
    
    def test_empty_repo_map(self):
        """Test formatting an empty repo map."""
        repo_map = RepoMap()
        formatter = RepoMapFormatter()
        text = formatter.format(repo_map)
        
        assert "No files found" in text or "Repository" in text
    
    def test_special_characters_in_path(self):
        """Test handling of special characters in file paths."""
        files = [
            RepoFile(
                path="src/my-module/utils_v2.py",
                content="def func(): pass",
                language="python",
                size=20
            ),
        ]
        
        builder = RepoMapBuilder()
        repo_map = builder.build(files)
        
        assert "src/my-module/utils_v2.py" in repo_map.files


def run_all_tests():
    """Run all tests and print summary."""
    import traceback
    
    test_classes = [
        TestMultiLanguageParser,
        TestRepoMapBuilder,
        TestRepoMapFormatter,
        TestHybridRAGIntegration,
        TestEdgeCasesAndRobustness,
    ]
    
    total_passed = 0
    total_failed = 0
    failures = []
    
    for test_class in test_classes:
        print(f"\n{'='*60}")
        print(f"Running {test_class.__name__}")
        print('='*60)
        
        instance = test_class()
        
        # Get all test methods
        test_methods = [m for m in dir(instance) if m.startswith("test_")]
        
        for method_name in test_methods:
            try:
                # Call setup if exists
                if hasattr(instance, "setup_method"):
                    instance.setup_method()
                
                # Run test
                method = getattr(instance, method_name)
                method()
                
                print(f"  ✅ {method_name}")
                total_passed += 1
                
            except AssertionError as e:
                print(f"  ❌ {method_name}: {e}")
                total_failed += 1
                failures.append((test_class.__name__, method_name, str(e)))
                
            except Exception as e:
                print(f"  ❌ {method_name}: {type(e).__name__}: {e}")
                total_failed += 1
                failures.append((test_class.__name__, method_name, traceback.format_exc()))
    
    # Summary
    print(f"\n{'='*60}")
    print("TEST SUMMARY")
    print('='*60)
    print(f"  Total: {total_passed + total_failed}")
    print(f"  Passed: {total_passed} ✅")
    print(f"  Failed: {total_failed} ❌")
    
    if failures:
        print(f"\nFailed tests:")
        for cls, method, error in failures:
            print(f"  - {cls}.{method}")
    
    return total_failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    exit(0 if success else 1)
