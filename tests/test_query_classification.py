"""Test query classification for hybrid RAG."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.rag_chain import STRUCTURAL_QUERY_KEYWORDS

queries = [
    ('Where is the login function?', True),
    ('How does authentication work?', True),
    ('What is the purpose of this class?', True),
    ('Explain the architecture', True),
    ('Find the database connection', True),
    ('Show me the user model', True),
    ('What calls the API endpoint?', True),
    ('Fix this bug in my code', False),
    ('Add error handling here', False),
    ('Refactor this to be cleaner', False),
    ('Generate unit tests', False),
    ('Make this function faster', False),
]

print('Query Classification Test:')
print('='*70)
passed = 0
failed = 0
for query, expected_structural in queries:
    is_structural = any(kw in query.lower() for kw in STRUCTURAL_QUERY_KEYWORDS)
    status = 'PASS' if is_structural == expected_structural else 'FAIL'
    if status == 'PASS':
        passed += 1
    else:
        failed += 1
    expected_label = "Structural" if expected_structural else "Semantic"
    actual_label = "Structural" if is_structural else "Semantic"
    print(f'[{status}] "{query}"')
    print(f'       Expected: {expected_label}, Got: {actual_label}')

print('='*70)
print(f'Passed: {passed}/{passed+failed}')
