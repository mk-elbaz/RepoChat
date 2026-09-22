"""
Code Analyzer - Extracts semantic understanding from code using LLM.

This module analyzes repository code to generate:
1. Project-level summary (what the project does)
2. Module/file summaries (purpose of each major file)
3. Key function/class descriptions

These summaries are stored as high-priority chunks for better RAG retrieval.
"""

import os
from typing import Optional
from dataclasses import dataclass

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

from .gitlab_client import RepoFile
from .chunker import CodeChunk

load_dotenv()

# Use a faster/cheaper model for analysis since we do many calls
ANALYSIS_MODEL = os.getenv("ANALYSIS_MODEL", "gpt-4o-mini")


@dataclass
class CodeSummary:
    """Represents a generated summary chunk."""
    content: str
    summary_type: str  # "project", "module", "file"
    file_path: str  # "PROJECT_SUMMARY" for project-level
    language: str
    
    def to_chunk(self) -> CodeChunk:
        """Convert to a CodeChunk for storage."""
        return CodeChunk(
            content=self.content,
            file_path=self.file_path,
            language=self.language,
            start_line=0,
            end_line=0,
            chunk_index=0,
        )


class CodeAnalyzer:
    """Analyzes code to extract semantic understanding."""
    
    def __init__(self):
        """Initialize the analyzer with LLM."""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY environment variable required.")
        
        self.llm = ChatOpenAI(
            model=ANALYSIS_MODEL,
            api_key=api_key,
            temperature=0.2,  # Slightly creative but mostly factual
            max_tokens=1500
        )
    
    async def analyze_project(
        self,
        repo_files: list[RepoFile],
        project_name: str = "Unknown Project",
        gitlab_description: str = None
    ) -> list[CodeSummary]:
        """
        Analyze an entire repository and generate summaries.
        
        Args:
            repo_files: List of repository files
            project_name: Name of the project
            gitlab_description: Optional description from GitLab
        
        Returns:
            List of CodeSummary objects to be stored as chunks
        """
        summaries = []
        
        # 1. Generate project-level summary
        project_summary = await self._generate_project_summary(
            repo_files, project_name, gitlab_description
        )
        if project_summary:
            summaries.append(project_summary)
        
        # 2. Identify and analyze important files
        important_files = self._identify_important_files(repo_files)
        
        for repo_file in important_files[:10]:  # Limit to top 10 important files
            file_summary = await self._generate_file_summary(repo_file)
            if file_summary:
                summaries.append(file_summary)
        
        return summaries
    
    def _identify_important_files(self, repo_files: list[RepoFile]) -> list[RepoFile]:
        """
        Identify the most important files in the repository.
        
        Priority:
        1. Entry points (main.py, index.js, app.py, etc.)
        2. Configuration files with code (setup.py, pyproject.toml)
        3. Core module files
        4. Files with descriptive names
        """
        priority_patterns = [
            # Entry points - highest priority
            ("main.py", 100), ("app.py", 100), ("index.js", 100), ("index.ts", 100),
            ("server.py", 95), ("server.js", 95), ("cli.py", 95),
            ("__main__.py", 90), ("run.py", 90), ("start.py", 90),
            
            # Config with logic
            ("setup.py", 85), ("pyproject.toml", 80), ("package.json", 80),
            ("config.py", 75), ("settings.py", 75),
            
            # Core patterns
            ("handler", 70), ("service", 70), ("controller", 70),
            ("manager", 65), ("client", 65), ("api", 65),
            ("model", 60), ("schema", 60), ("util", 55),
        ]
        
        scored_files = []
        for repo_file in repo_files:
            # Skip non-code files
            if repo_file.language in ["unknown", "binary"]:
                continue
            
            # Skip test files for summary
            if "test" in repo_file.path.lower() or "spec" in repo_file.path.lower():
                continue
            
            # Skip very small files
            if len(repo_file.content) < 200:
                continue
            
            # Calculate priority score
            score = 0
            path_lower = repo_file.path.lower()
            filename = os.path.basename(path_lower)
            
            for pattern, pattern_score in priority_patterns:
                if pattern in filename or pattern in path_lower:
                    score = max(score, pattern_score)
            
            # Boost for src/ or lib/ directories
            if "/src/" in repo_file.path or "/lib/" in repo_file.path:
                score += 10
            
            # Penalty for deeply nested files
            depth = repo_file.path.count("/")
            score -= depth * 2
            
            if score > 0 or filename.endswith(('.py', '.js', '.ts')):
                scored_files.append((score, repo_file))
        
        # Sort by score descending
        scored_files.sort(key=lambda x: x[0], reverse=True)
        
        return [f for _, f in scored_files]
    
    async def _generate_project_summary(
        self,
        repo_files: list[RepoFile],
        project_name: str,
        gitlab_description: str = None
    ) -> Optional[CodeSummary]:
        """Generate a comprehensive project summary."""
        
        # Gather context for analysis
        context_parts = []
        
        # Add GitLab description if available
        if gitlab_description:
            context_parts.append(f"GitLab Description: {gitlab_description}")
        
        # List all files with their languages
        file_list = []
        for f in repo_files[:100]:  # Limit for token efficiency
            file_list.append(f"  - {f.path} ({f.language})")
        context_parts.append(f"Files in repository:\n" + "\n".join(file_list[:50]))
        
        # Include README if present (first 2000 chars)
        readme = self._find_readme(repo_files)
        if readme:
            context_parts.append(f"README content:\n{readme.content[:2000]}")
        
        # Include key entry point files (truncated)
        entry_points = self._find_entry_points(repo_files)
        for ep in entry_points[:3]:
            context_parts.append(
                f"Entry point - {ep.path}:\n```{ep.language}\n{ep.content[:1500]}\n```"
            )
        
        # Include package/config files
        config_files = self._find_config_files(repo_files)
        for cf in config_files[:2]:
            context_parts.append(
                f"Config - {cf.path}:\n```\n{cf.content[:1000]}\n```"
            )
        
        context = "\n\n".join(context_parts)
        
        system_prompt = """You are a senior software architect analyzing a codebase.
Your task is to provide a clear, comprehensive summary of what this project does.

Focus on:
1. The main PURPOSE of the project (what problem does it solve?)
2. Key FEATURES and capabilities
3. Technology stack (languages, frameworks, libraries)
4. Architecture overview (how is it organized?)
5. How it works at a high level

Be specific and technical. Extract actual functionality from the code, don't just describe file structure.
Format your response as a well-structured summary that can be used to answer questions like "What does this project do?"
"""

        human_prompt = f"""Analyze this repository: {project_name}

{context}

Provide a comprehensive summary of what this project does, its features, and how it works."""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt)
            ])
            
            summary_content = f"""# Project Summary: {project_name}

{response.content}

---
*This summary was automatically generated by analyzing the codebase.*
"""
            
            return CodeSummary(
                content=summary_content,
                summary_type="project",
                file_path="__PROJECT_SUMMARY__",
                language="markdown"
            )
        except Exception as e:
            print(f"Error generating project summary: {e}")
            return None
    
    async def _generate_file_summary(self, repo_file: RepoFile) -> Optional[CodeSummary]:
        """Generate a summary for an important file."""
        
        # Truncate very long files
        content = repo_file.content[:4000] if len(repo_file.content) > 4000 else repo_file.content
        
        system_prompt = """You are a code documentation expert.
Analyze the given code file and provide a concise summary including:
1. The PURPOSE of this file/module
2. Key CLASSES/FUNCTIONS and what they do
3. How this file fits into the larger application
4. Any important patterns or dependencies

Be specific and technical. This summary will be used to answer questions about the codebase."""

        human_prompt = f"""Analyze this file: {repo_file.path}

Language: {repo_file.language}

```{repo_file.language}
{content}
```

Provide a technical summary of this file's purpose and functionality."""

        try:
            response = await self.llm.ainvoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=human_prompt)
            ])
            
            summary_content = f"""# File Summary: {repo_file.path}

{response.content}

---
*File: {repo_file.path} | Language: {repo_file.language}*
"""
            
            return CodeSummary(
                content=summary_content,
                summary_type="file",
                file_path=f"__SUMMARY__{repo_file.path}",
                language="markdown"
            )
        except Exception as e:
            print(f"Error generating file summary for {repo_file.path}: {e}")
            return None
    
    def _find_readme(self, repo_files: list[RepoFile]) -> Optional[RepoFile]:
        """Find README file in repository."""
        readme_names = ["readme.md", "readme.txt", "readme", "readme.rst"]
        for f in repo_files:
            if os.path.basename(f.path).lower() in readme_names:
                return f
        return None
    
    def _find_entry_points(self, repo_files: list[RepoFile]) -> list[RepoFile]:
        """Find likely entry point files."""
        entry_patterns = [
            "main.py", "app.py", "index.js", "index.ts", "server.py",
            "cli.py", "__main__.py", "run.py", "start.py", "server.js"
        ]
        
        entry_files = []
        for f in repo_files:
            filename = os.path.basename(f.path).lower()
            if filename in entry_patterns:
                entry_files.append(f)
        
        return entry_files
    
    def _find_config_files(self, repo_files: list[RepoFile]) -> list[RepoFile]:
        """Find configuration files with useful information."""
        config_patterns = [
            "package.json", "setup.py", "pyproject.toml", "cargo.toml",
            "requirements.txt", "config.py", "settings.py"
        ]
        
        config_files = []
        for f in repo_files:
            filename = os.path.basename(f.path).lower()
            if filename in config_patterns:
                config_files.append(f)
        
        return config_files


# Singleton instance
_analyzer: Optional[CodeAnalyzer] = None


def get_code_analyzer() -> CodeAnalyzer:
    """Get or create the singleton CodeAnalyzer instance."""
    global _analyzer
    if _analyzer is None:
        _analyzer = CodeAnalyzer()
    return _analyzer
