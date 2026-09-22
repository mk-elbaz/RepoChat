"""
Integration test for the complete repo map pipeline.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ast_parser import MultiLanguageParser
from src.repo_map import RepoMapBuilder, RepoMapFormatter
from src.gitlab_client import RepoFile


def test_full_pipeline():
    """Test the complete repo map pipeline with a realistic mock repository."""
    
    # Create a realistic mock repository
    files = [
        RepoFile(
            path='src/main.py',
            content='''from src.auth import AuthService
from src.database import Database

def main():
    db = Database()
    auth = AuthService(db)
    auth.start_server()

if __name__ == '__main__':
    main()
''',
            language='python',
            size=200
        ),
        RepoFile(
            path='src/auth.py',
            content='''from src.database import Database
from src.utils import hash_password

class AuthService:
    """Handles user authentication and session management."""
    
    def __init__(self, db: Database):
        self.db = db
    
    def login(self, username: str, password: str) -> bool:
        """Authenticate a user with username and password."""
        user = self.db.find_user(username)
        return hash_password(password) == user.password_hash
    
    def logout(self, session_id: str) -> None:
        self.db.invalidate_session(session_id)
''',
            language='python',
            size=500
        ),
        RepoFile(
            path='src/database.py',
            content='''class Database:
    """PostgreSQL database connection handler."""
    
    def __init__(self):
        self.connection = None
    
    def connect(self) -> bool:
        pass
    
    def find_user(self, username: str) -> dict:
        pass
''',
            language='python',
            size=300
        ),
        RepoFile(
            path='src/utils.py',
            content='''import hashlib

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()
''',
            language='python',
            size=100
        ),
    ]

    # Build the repo map
    builder = RepoMapBuilder()
    repo_map = builder.build(files)

    print('=== REPO MAP STATISTICS ===')
    print(f'Total files: {repo_map.total_files}')
    print(f'Total symbols: {repo_map.total_symbols}')
    print(f'Languages: {repo_map.languages}')
    print()

    print('=== CENTRALITY SCORES ===')
    for path, node in sorted(repo_map.files.items(), key=lambda x: -x[1].centrality_score):
        print(f'  {path}: {node.centrality_score:.3f}')
    print()

    print('=== IMPORT GRAPH ===')
    for path, imports in repo_map.import_graph.items():
        if imports:
            print(f'  {path} imports: {imports}')
    print()

    # Test query-aware formatting
    formatter = RepoMapFormatter(max_tokens=2000)
    
    print('=== MAP FOR "authentication" QUERY ===')
    text = formatter.format(repo_map, query='How does user authentication work?')
    print(text)
    print()
    
    print('=== MAP FOR "database" QUERY ===')
    text2 = formatter.format(repo_map, query='How does the database connection work?')
    print(text2)
    
    # Verify correctness
    print('\n=== VERIFICATION ===')
    
    # Check that auth.py has AuthService class
    auth_node = repo_map.files.get('src/auth.py')
    assert auth_node is not None, "auth.py should be in map"
    auth_classes = [s for s in auth_node.symbols if s.name == 'AuthService']
    assert len(auth_classes) == 1, "Should find AuthService class"
    assert 'authentication' in auth_classes[0].docstring.lower(), "Should have docstring"
    
    # Check import graph
    assert 'src/main.py' in repo_map.import_graph, "main.py should have imports"
    
    # Check centrality - utils should be imported by auth
    assert repo_map.files['src/utils.py'].imported_by, "utils.py should be imported by something"
    
    print('All verifications passed!')


if __name__ == '__main__':
    test_full_pipeline()
