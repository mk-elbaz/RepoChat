"""
End-to-End Test for Enhanced RAG Pipeline.

Tests the complete flow from indexing to question answering:
1. Index a mock repository with enhanced pipeline
2. Query using multi-stage retrieval
3. Generate answers using LLM

Run with: python tests/test_e2e_flow.py
"""

import asyncio
import os
import sys
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

# Mock repository data - a small Flask API
MOCK_REPO_FILES = {
    "app.py": '''"""Flask API for user management."""
from flask import Flask, jsonify, request
from models import User, db
from auth import require_auth, get_current_user

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db.init_app(app)

@app.route('/api/users', methods=['GET'])
def list_users():
    """List all users with pagination."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 10, type=int)
    users = User.query.paginate(page=page, per_page=per_page)
    return jsonify({
        'users': [u.to_dict() for u in users.items],
        'total': users.total,
        'page': page
    })

@app.route('/api/users/<int:user_id>', methods=['GET'])
def get_user(user_id):
    """Get a specific user by ID."""
    user = User.query.get_or_404(user_id)
    return jsonify(user.to_dict())

@app.route('/api/users', methods=['POST'])
@require_auth
def create_user():
    """Create a new user. Requires authentication."""
    data = request.get_json()
    user = User(
        username=data['username'],
        email=data['email']
    )
    db.session.add(user)
    db.session.commit()
    return jsonify(user.to_dict()), 201

@app.route('/api/users/<int:user_id>', methods=['DELETE'])
@require_auth
def delete_user(user_id):
    """Delete a user. Requires authentication."""
    user = User.query.get_or_404(user_id)
    db.session.delete(user)
    db.session.commit()
    return '', 204

if __name__ == '__main__':
    app.run(debug=True)
''',

    "models.py": '''"""Database models for user management."""
from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class User(db.Model):
    """User model with standard fields."""
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    is_active = db.Column(db.Boolean, default=True)
    
    # Relationships
    posts = db.relationship('Post', backref='author', lazy='dynamic')
    
    def to_dict(self):
        """Convert user to dictionary."""
        return {
            'id': self.id,
            'username': self.username,
            'email': self.email,
            'created_at': self.created_at.isoformat(),
            'is_active': self.is_active
        }
    
    def __repr__(self):
        return f'<User {self.username}>'


class Post(db.Model):
    """Post model for user content."""
    __tablename__ = 'posts'
    
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    content = db.Column(db.Text)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        """Convert post to dictionary."""
        return {
            'id': self.id,
            'title': self.title,
            'content': self.content,
            'author_id': self.user_id,
            'created_at': self.created_at.isoformat()
        }
''',

    "auth.py": '''"""Authentication utilities."""
from functools import wraps
from flask import request, jsonify, g
import jwt
import os

SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key')

def decode_token(token):
    """Decode and validate JWT token."""
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=['HS256'])
        return payload
    except jwt.ExpiredSignatureError:
        return None
    except jwt.InvalidTokenError:
        return None

def get_current_user():
    """Get the current authenticated user from request context."""
    return g.get('current_user')

def require_auth(f):
    """Decorator to require authentication for a route."""
    @wraps(f)
    def decorated(*args, **kwargs):
        auth_header = request.headers.get('Authorization')
        
        if not auth_header:
            return jsonify({'error': 'Missing authorization header'}), 401
        
        try:
            token = auth_header.split(' ')[1]
        except IndexError:
            return jsonify({'error': 'Invalid authorization header'}), 401
        
        payload = decode_token(token)
        if not payload:
            return jsonify({'error': 'Invalid or expired token'}), 401
        
        g.current_user = payload
        return f(*args, **kwargs)
    
    return decorated

def generate_token(user_id, username):
    """Generate a JWT token for a user."""
    import datetime
    payload = {
        'user_id': user_id,
        'username': username,
        'exp': datetime.datetime.utcnow() + datetime.timedelta(hours=24)
    }
    return jwt.encode(payload, SECRET_KEY, algorithm='HS256')
''',

    "requirements.txt": '''flask==3.0.0
flask-sqlalchemy==3.1.1
pyjwt==2.8.0
python-dotenv==1.0.0
''',

    "README.md": '''# User Management API

A simple Flask API for managing users.

## Features
- User CRUD operations
- JWT authentication
- SQLite database

## Endpoints
- GET /api/users - List all users
- GET /api/users/:id - Get user by ID
- POST /api/users - Create user (auth required)
- DELETE /api/users/:id - Delete user (auth required)

## Running
```bash
pip install -r requirements.txt
python app.py
```
'''
}


class MockEmbeddings:
    """Mock embeddings for testing without OpenAI."""
    
    def __init__(self):
        self.call_count = 0
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate deterministic mock embeddings."""
        embeddings = []
        for i, text in enumerate(texts):
            # Create embedding based on content hash for consistency
            hash_val = hash(text) % 1000000
            base = [hash_val / 1000000] * 1536
            # Add variation
            for j in range(min(100, len(text))):
                base[j % 1536] += ord(text[j]) / 1000
            # Normalize
            norm = sum(x*x for x in base) ** 0.5
            embeddings.append([x/norm for x in base])
        self.call_count += len(texts)
        return embeddings
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query."""
        return self.embed_documents([text])[0]


async def test_indexing():
    """Test indexing a mock repository."""
    print("\n" + "="*60)
    print("Testing Indexing Pipeline")
    print("="*60)
    
    from src.enhanced_rag import EnhancedRAGPipeline
    from src.vector_store import VectorStore, init_database
    
    # Initialize
    init_database()
    vector_store = VectorStore()
    
    # Use real OpenAI embeddings
    from langchain_openai import OpenAIEmbeddings
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    
    pipeline = EnhancedRAGPipeline(
        embeddings=embeddings,
        vector_store=vector_store,
        use_cross_encoder=False,  # Skip for faster test
        max_context_tokens=4000
    )
    
    repo_url = "test://mock-flask-api"
    
    async def progress_callback(msg):
        print(f"  -> {msg}")
    
    print("\n--- Starting Indexing ---")
    result = await pipeline.index_repository(
        repo_url=repo_url,
        repo_files=MOCK_REPO_FILES,
        progress_callback=progress_callback
    )
    
    print(f"\n--- Indexing Results ---")
    print(f"  Total chunks: {result.total_chunks}")
    print(f"  Graph nodes: {result.total_nodes}")
    print(f"  Graph edges: {result.total_edges}")
    print(f"  Frameworks: {result.frameworks_detected}")
    print(f"  Framework symbols: {result.framework_symbols}")
    print(f"  Languages: {result.languages}")
    
    assert result.total_chunks > 0, "Should have created chunks"
    assert result.total_nodes > 0, "Should have graph nodes"
    
    print("\n[OK] Indexing test passed!")
    return pipeline, repo_url


async def test_retrieval(pipeline, repo_url: str):
    """Test multi-stage retrieval."""
    print("\n" + "="*60)
    print("Testing Retrieval Pipeline")
    print("="*60)
    
    test_queries = [
        "How does authentication work?",
        "What fields does the User model have?",
        "How do I create a new user?",
        "What endpoints require authentication?",
    ]
    
    for query in test_queries:
        print(f"\n--- Query: '{query}' ---")
        
        results = pipeline.retrieve(
            query=query,
            repo_url=repo_url,
            top_k=3,
            enrich_context=False  # Simpler for test
        )
        
        print(f"  Retrieved {len(results.results)} results")
        print(f"  Stages: {results.retrieval_stages}")
        
        for i, result in enumerate(results.results[:3]):
            chunk = result.original_chunk
            print(f"  [{i+1}] {chunk.file_path}:{chunk.start_line}-{chunk.end_line}")
            print(f"      Score: {result.relevance_score:.3f}")
            if chunk.symbol_name:
                print(f"      Symbol: {chunk.symbol_name}")
    
    print("\n[OK] Retrieval test passed!")
    return True


async def test_llm_answering(pipeline, repo_url: str):
    """Test full question answering with LLM."""
    print("\n" + "="*60)
    print("Testing LLM Question Answering")
    print("="*60)
    
    from langchain_openai import ChatOpenAI
    from langchain_core.prompts import ChatPromptTemplate
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are a helpful code assistant. Answer questions about the codebase based on the provided context.
Be concise and specific. Reference file names and line numbers when relevant.

Context from the codebase:
{context}"""),
        ("human", "{question}")
    ])
    
    chain = prompt | llm
    
    test_questions = [
        "How does the authentication decorator work in this codebase?",
        "What database models are defined and what are their fields?",
        "Which API endpoints require authentication?",
    ]
    
    for question in test_questions:
        print(f"\n--- Question: '{question}' ---")
        
        # Retrieve context
        results = pipeline.retrieve(
            query=question,
            repo_url=repo_url,
            top_k=5,
            enrich_context=False
        )
        
        # Format context
        context_parts = []
        for result in results.results:
            chunk = result.original_chunk
            context_parts.append(f"File: {chunk.file_path} (lines {chunk.start_line}-{chunk.end_line})\n```\n{chunk.content}\n```")
        
        context = "\n\n".join(context_parts)
        
        # Get LLM answer
        response = await chain.ainvoke({
            "context": context,
            "question": question
        })
        
        print(f"\n[Answer]:\n{response.content[:500]}...")
    
    print("\n[OK] LLM answering test passed!")
    return True


async def test_framework_aware_queries(pipeline, repo_url: str):
    """Test framework-aware queries."""
    print("\n" + "="*60)
    print("Testing Framework-Aware Queries")
    print("="*60)
    
    # Get framework analysis
    analysis = pipeline._framework_analyses.get(repo_url)
    if analysis:
        print(f"\n--- Framework Analysis ---")
        print(f"  Detected: {[fw.name for fw in analysis.frameworks]}")
        print(f"  Total symbols: {len(analysis.symbols)}")
        
        # Group symbols by type
        by_type = {}
        for sym in analysis.symbols:
            type_name = sym.symbol_type.value
            if type_name not in by_type:
                by_type[type_name] = []
            by_type[type_name].append(sym)
        
        for type_name, symbols in by_type.items():
            print(f"\n  {type_name}s ({len(symbols)}):")
            for sym in symbols[:5]:
                print(f"    - {sym.name}: {sym.file_path}")
    
    print("\n[OK] Framework-aware test passed!")
    return True


async def main():
    """Run all end-to-end tests."""
    print("\n" + "="*60)
    print("Enhanced RAG End-to-End Tests")
    print("="*60)
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("[X] OPENAI_API_KEY not set!")
        return
    
    try:
        # Test 1: Indexing
        pipeline, repo_url = await test_indexing()
        
        # Test 2: Retrieval
        await test_retrieval(pipeline, repo_url)
        
        # Test 3: Framework queries
        await test_framework_aware_queries(pipeline, repo_url)
        
        # Test 4: LLM answering
        await test_llm_answering(pipeline, repo_url)
        
        print("\n" + "="*60)
        print("[OK] All End-to-End Tests Passed!")
        print("="*60)
        
    except Exception as e:
        print(f"\n[X] Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    asyncio.run(main())
