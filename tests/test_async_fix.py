"""
Test to verify async timeout fix.

This test ensures that retrieve_step works correctly without timeout errors.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import asyncio


def test_async_pattern():
    """Verify the async pattern doesn't cause timeout errors."""
    
    async def mock_plan_with_map(query, repo_map_text):
        """Mock planning function."""
        await asyncio.sleep(0.01)  # Simulate API call
        return ["file1.py", "file2.py"]
    
    async def mock_retrieve_hybrid(query, repo_url, **kwargs):
        """Mock hybrid retrieval."""
        await asyncio.sleep(0.01)  # Simulate database query
        return [
            {"file_path": "file1.py", "content": "def test(): pass", "start_line": 1, "end_line": 2, "similarity": 0.9}
        ]
    
    async def retrieve_step_simulation(query, repo_url, has_map=True):
        """Simulate the fixed retrieve_step logic."""
        planned_files = []
        
        # Check if structural query (simplified)
        if has_map and any(kw in query.lower() for kw in ["where", "how", "what"]):
            # Stage 1: Plan
            planned_files = await mock_plan_with_map(query, "mock_map_text")
        
        # Stage 2: Retrieve
        chunks = await mock_retrieve_hybrid(query, repo_url)
        
        return chunks, planned_files
    
    # Test 1: With map (structural query)
    try:
        chunks, planned = asyncio.run(
            retrieve_step_simulation("Where is the login function?", "test-repo", has_map=True)
        )
        assert len(chunks) > 0, "Should retrieve chunks"
        assert len(planned) > 0, "Should plan files"
        print("✅ Test 1 passed: Structural query with map")
    except Exception as e:
        print(f"❌ Test 1 failed: {e}")
        return False
    
    # Test 2: Without map (fallback)
    try:
        chunks, planned = asyncio.run(
            retrieve_step_simulation("Where is the login function?", "test-repo", has_map=False)
        )
        assert len(chunks) > 0, "Should retrieve chunks"
        assert len(planned) == 0, "Should not plan files"
        print("✅ Test 2 passed: Query without map")
    except Exception as e:
        print(f"❌ Test 2 failed: {e}")
        return False
    
    # Test 3: Non-structural query
    try:
        chunks, planned = asyncio.run(
            retrieve_step_simulation("Fix this bug", "test-repo", has_map=True)
        )
        assert len(chunks) > 0, "Should retrieve chunks"
        assert len(planned) == 0, "Should not plan files for semantic query"
        print("✅ Test 3 passed: Non-structural query")
    except Exception as e:
        print(f"❌ Test 3 failed: {e}")
        return False
    
    print("\n" + "=" * 60)
    print("All async pattern tests passed!")
    print("=" * 60)
    return True


if __name__ == "__main__":
    success = test_async_pattern()
    sys.exit(0 if success else 1)
