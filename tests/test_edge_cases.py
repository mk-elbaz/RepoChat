"""
Advanced Edge Case Tests for Repo Map Architecture

Tests unusual, extreme, and boundary conditions.
Run with: python tests/test_edge_cases.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ast_parser import MultiLanguageParser, SymbolType
from src.repo_map import RepoMapBuilder, RepoMapFormatter, build_repo_map
from src.gitlab_client import RepoFile


def print_test(name, passed, details=""):
    status = "✅" if passed else "❌"
    print(f"  {status} {name}")
    if details and not passed:
        print(f"     Details: {details}")


def run_tests():
    parser = MultiLanguageParser()
    builder = RepoMapBuilder()
    formatter = RepoMapFormatter()
    
    passed_count = 0
    failed_count = 0
    
    # ==================== PARSER EDGE CASES ====================
    print("\n" + "=" * 60)
    print("PARSER EDGE CASES")
    print("=" * 60)
    
    # Test 1: Extremely long single line
    test_name = "Extremely long single line (10KB)"
    try:
        long_var = "x" * 10000
        code = f"def long_func({long_var}=None): pass"
        result = parser.parse_file("long.py", code, "python")
        passed = result.parse_error is None and len(result.symbols) >= 1
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 2: Unicode in function names (emoji)
    test_name = "Unicode emoji in identifiers"
    try:
        code = """
def 计算(数字):
    return 数字 * 2
"""
        result = parser.parse_file("unicode.py", code, "python")
        passed = result.parse_error is None and len(result.symbols) >= 1
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 3: Only comments, no code
    test_name = "File with only comments"
    try:
        code = """
# This is a comment
# Another comment
'''
A big docstring that is not a class or function
'''
# More comments
"""
        result = parser.parse_file("comments.py", code, "python")
        passed = result.parse_error is None and len(result.symbols) == 0
        print_test(test_name, passed, f"Got {len(result.symbols)} symbols")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 4: Deeply nested structures
    test_name = "Deeply nested structures (10 levels)"
    try:
        code = """
def level1():
    def level2():
        def level3():
            class Level4:
                def level5(self):
                    def level6():
                        def level7():
                            def level8():
                                def level9():
                                    def level10():
                                        return "deep"
"""
        result = parser.parse_file("deep.py", code, "python")
        # Should parse without crashing
        passed = result.parse_error is None
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 5: Malformed/invalid syntax
    test_name = "Malformed Python syntax"
    try:
        code = """
def broken_function(
    # Missing closing paren and colon
class AlsoBroken
    def method(self)
        return oops no colon
"""
        result = parser.parse_file("broken.py", code, "python")
        # Should not crash, may or may not extract symbols
        passed = True  # No exception = pass
        print_test(test_name, passed, "Parser handled gracefully")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 6: Mixed language in file (HTML with JS)
    test_name = "Embedded code (parse as detected language)"
    try:
        code = """
<script>
function handleClick() {
    console.log("clicked");
}
</script>
"""
        # Parse as JavaScript (not HTML)
        result = parser.parse_file("script.js", code, "javascript")
        # May or may not extract function depending on parser
        passed = result.parse_error is None
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 7: Empty file
    test_name = "Empty file"
    try:
        result = parser.parse_file("empty.py", "", "python")
        passed = result.parse_error is None and len(result.symbols) == 0
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 8: Whitespace only
    test_name = "Whitespace only file"
    try:
        result = parser.parse_file("spaces.py", "   \n\n\t\t\n   ", "python")
        passed = result.parse_error is None and len(result.symbols) == 0
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 9: Binary content masquerading as code
    test_name = "Binary content (null bytes)"
    try:
        code = "def test():\n    pass\x00\x01\x02\x03"
        result = parser.parse_file("binary.py", code, "python")
        # Should handle gracefully
        passed = True
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 10: Very large file
    test_name = "Large file (1000 functions)"
    try:
        code_parts = []
        for i in range(1000):
            code_parts.append(f"""
def function_{i}(arg1, arg2):
    '''Function {i} docstring.'''
    return arg1 + arg2 + {i}
""")
        code = "\n".join(code_parts)
        result = parser.parse_file("large.py", code, "python")
        passed = result.parse_error is None and len(result.symbols) >= 900
        print_test(test_name, passed, f"Extracted {len(result.symbols)} symbols")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # ==================== REPO MAP BUILDER EDGE CASES ====================
    print("\n" + "=" * 60)
    print("REPO MAP BUILDER EDGE CASES")
    print("=" * 60)
    
    # Test 11: Circular imports
    test_name = "Circular imports (A→B→A)"
    try:
        files = [
            RepoFile(path="a.py", content="from b import funcB\ndef funcA(): pass", language="python", size=100),
            RepoFile(path="b.py", content="from a import funcA\ndef funcB(): pass", language="python", size=100),
        ]
        repo_map = build_repo_map(files)
        # Should not infinite loop
        passed = repo_map is not None and len(repo_map.files) == 2
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 12: Self-import
    test_name = "Self-import (module imports itself)"
    try:
        files = [
            RepoFile(path="recursive.py", content="from recursive import myself\ndef myself(): pass", language="python", size=100),
        ]
        repo_map = build_repo_map(files)
        passed = repo_map is not None
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 13: Ambiguous import resolution
    test_name = "Ambiguous imports (multiple utils.py)"
    try:
        files = [
            RepoFile(path="main.py", content="from utils import helper\ndef main(): pass", language="python", size=100),
            RepoFile(path="src/utils.py", content="def helper(): pass", language="python", size=50),
            RepoFile(path="tests/utils.py", content="def helper(): pass", language="python", size=50),
            RepoFile(path="lib/utils.py", content="def helper(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        passed = repo_map is not None and len(repo_map.files) == 4
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 14: No imports at all
    test_name = "No imports (isolated files)"
    try:
        files = [
            RepoFile(path="a.py", content="def funcA(): pass", language="python", size=50),
            RepoFile(path="b.py", content="def funcB(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        # Centrality should be equal
        passed = (repo_map is not None and 
                  abs(repo_map.files["a.py"].centrality_score - 
                      repo_map.files["b.py"].centrality_score) < 0.01)
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 15: Single highly-imported file
    test_name = "Hub-and-spoke import pattern"
    try:
        files = [
            RepoFile(path="hub.py", content="def shared(): pass", language="python", size=50),
            RepoFile(path="spoke1.py", content="from hub import shared\ndef s1(): pass", language="python", size=50),
            RepoFile(path="spoke2.py", content="from hub import shared\ndef s2(): pass", language="python", size=50),
            RepoFile(path="spoke3.py", content="from hub import shared\ndef s3(): pass", language="python", size=50),
            RepoFile(path="spoke4.py", content="from hub import shared\ndef s4(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        # Hub should have highest centrality
        hub_score = repo_map.files["hub.py"].centrality_score
        spoke_score = repo_map.files["spoke1.py"].centrality_score
        passed = hub_score > spoke_score
        print_test(test_name, passed, f"hub={hub_score:.3f}, spoke={spoke_score:.3f}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # ==================== FORMATTER EDGE CASES ====================
    print("\n" + "=" * 60)
    print("FORMATTER EDGE CASES")
    print("=" * 60)
    
    # Test 16: Token budget = 0
    test_name = "Token budget of 0"
    try:
        files = [
            RepoFile(path="a.py", content="def funcA(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        small_formatter = RepoMapFormatter(max_tokens=0)
        formatted = small_formatter.format(repo_map)
        # Should return empty or minimal
        passed = formatted is not None and len(formatted) < 100
        print_test(test_name, passed, f"Length: {len(formatted)}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 17: Token budget = 1
    test_name = "Token budget of 1"
    try:
        files = [
            RepoFile(path="a.py", content="def funcA(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        tiny_formatter = RepoMapFormatter(max_tokens=1)
        formatted = tiny_formatter.format(repo_map)
        passed = formatted is not None
        print_test(test_name, passed, f"Length: {len(formatted)}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 18: Very large token budget
    test_name = "Token budget of 1 million"
    try:
        files = [
            RepoFile(path="a.py", content="def funcA(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        large_formatter = RepoMapFormatter(max_tokens=1000000)
        formatted = large_formatter.format(repo_map)
        passed = formatted is not None and "funcA" in formatted
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 19: Query with special regex characters
    test_name = "Query with regex special chars"
    try:
        files = [
            RepoFile(path="main.py", content="def main(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        # Should not crash on special regex characters
        formatted = formatter.format(repo_map, query="test.*[a-z]+?(pattern|regex)")
        passed = formatted is not None
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 20: Empty query
    test_name = "Empty query string"
    try:
        files = [
            RepoFile(path="main.py", content="def main(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        formatted = formatter.format(repo_map, query="")
        passed = formatted is not None
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 21: None query
    test_name = "None query"
    try:
        files = [
            RepoFile(path="main.py", content="def main(): pass", language="python", size=50),
        ]
        repo_map = build_repo_map(files)
        formatted = formatter.format(repo_map, query=None)
        passed = formatted is not None
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # ==================== LANGUAGE-SPECIFIC EDGE CASES ====================
    print("\n" + "=" * 60)
    print("LANGUAGE-SPECIFIC EDGE CASES")
    print("=" * 60)
    
    # Test 22: JavaScript destructuring
    test_name = "JavaScript destructuring imports"
    try:
        code = """
import { useState, useEffect } from 'react';
const { data, error } = require('./utils');

function App() {
    const [state, setState] = useState(null);
    return state;
}
"""
        result = parser.parse_file("app.js", code, "javascript")
        passed = result.parse_error is None
        print_test(test_name, passed, f"Symbols: {len(result.symbols)}, Imports: {len(result.imports)}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 23: TypeScript generics
    test_name = "TypeScript complex generics"
    try:
        code = """
interface Response<T extends object = Record<string, unknown>> {
    data: T;
    status: number;
}

function fetch<T extends object>(url: string): Promise<Response<T>> {
    return {} as Promise<Response<T>>;
}

class Repository<Entity extends { id: number }> {
    find(id: number): Promise<Entity | null> {
        return Promise.resolve(null);
    }
}
"""
        result = parser.parse_file("api.ts", code, "typescript")
        passed = result.parse_error is None and len(result.symbols) >= 2
        print_test(test_name, passed, f"Symbols: {len(result.symbols)}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 24: Python decorators (multiple)
    test_name = "Python multiple decorators"
    try:
        code = """
@app.route('/api/users')
@auth_required
@cache(timeout=300)
@log_requests
def get_users():
    '''Get all users with caching and auth.'''
    return users
"""
        result = parser.parse_file("routes.py", code, "python")
        passed = (result.parse_error is None and 
                  len(result.symbols) >= 1 and 
                  result.symbols[0].name == "get_users")
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 25: Go interfaces
    test_name = "Go interface and struct"
    try:
        code = """
package main

import "fmt"

type Reader interface {
    Read(p []byte) (n int, err error)
}

type Writer interface {
    Write(p []byte) (n int, err error)
}

type ReadWriter interface {
    Reader
    Writer
}

type FileHandler struct {
    path string
}

func (f *FileHandler) Read(p []byte) (int, error) {
    return 0, nil
}
"""
        result = parser.parse_file("io.go", code, "go")
        passed = result.parse_error is None
        print_test(test_name, passed, f"Symbols: {len(result.symbols)}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 26: Rust macros and attributes
    test_name = "Rust macros and attributes"
    try:
        code = """
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub struct Config {
    settings: HashMap<String, String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_config() {
        let config = Config { settings: HashMap::new() };
        assert!(config.settings.is_empty());
    }
}

macro_rules! create_function {
    ($name:ident) => {
        fn $name() {
            println!("Function called");
        }
    };
}
"""
        result = parser.parse_file("config.rs", code, "rust")
        passed = result.parse_error is None
        print_test(test_name, passed, f"Symbols: {len(result.symbols)}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 27: Java annotations
    test_name = "Java annotations and generics"
    try:
        code = """
package com.example;

import java.util.List;
import java.util.Optional;

@Entity
@Table(name = "users")
public class User {
    
    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;
    
    @Column(nullable = false)
    private String name;
    
    @OneToMany(mappedBy = "user", cascade = CascadeType.ALL)
    private List<Order> orders;
    
    public Optional<Order> getLatestOrder() {
        return orders.stream()
            .max(Comparator.comparing(Order::getCreatedAt));
    }
}
"""
        result = parser.parse_file("User.java", code, "java")
        passed = result.parse_error is None and len(result.symbols) >= 1
        print_test(test_name, passed, f"Symbols: {len(result.symbols)}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 28: C preprocessor macros
    test_name = "C preprocessor macros"
    try:
        code = """
#ifndef HEADER_H
#define HEADER_H

#ifdef DEBUG
    #define LOG(msg) printf("DEBUG: %s\\n", msg)
#else
    #define LOG(msg)
#endif

typedef struct {
    int x;
    int y;
} Point;

static inline int add(int a, int b) {
    return a + b;
}

#endif
"""
        result = parser.parse_file("header.h", code, "c")
        passed = result.parse_error is None
        print_test(test_name, passed, f"Symbols: {len(result.symbols)}")
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 29: Mixed encodings
    test_name = "Mixed encodings (UTF-8 with BOM)"
    try:
        # UTF-8 BOM + content
        code = "\ufeffdef test():\n    '''Unicode: 日本語, émoji 🎉'''\n    pass"
        result = parser.parse_file("bom.py", code, "python")
        passed = result.parse_error is None
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # Test 30: Tab vs space indentation
    test_name = "Mixed tabs and spaces"
    try:
        code = "def test():\n\treturn 1\n\ndef test2():\n    return 2"
        result = parser.parse_file("mixed.py", code, "python")
        passed = result.parse_error is None and len(result.symbols) >= 2
        print_test(test_name, passed)
        if passed: passed_count += 1
        else: failed_count += 1
    except Exception as e:
        print_test(test_name, False, str(e))
        failed_count += 1
    
    # ==================== SUMMARY ====================
    print("\n" + "=" * 60)
    print("EDGE CASE TEST SUMMARY")
    print("=" * 60)
    total = passed_count + failed_count
    print(f"  Total: {total}")
    print(f"  Passed: {passed_count} ✅")
    print(f"  Failed: {failed_count} ❌")
    
    return failed_count == 0


if __name__ == "__main__":
    success = run_tests()
    sys.exit(0 if success else 1)
