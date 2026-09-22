"""
GitLab Client for fetching repository files via API.

Uses python-gitlab library to fetch file trees and content
without cloning the entire repository.
"""

import os
import re
from dataclasses import dataclass
from typing import Optional, List, Dict
from urllib.parse import urlparse

import gitlab
from dotenv import load_dotenv

load_dotenv()

# Cost guardrails
MAX_FILES = 500
MAX_TOTAL_SIZE_BYTES = 10 * 1024 * 1024  # 10MB
MAX_FILE_SIZE_BYTES = 100 * 1024  # 100KB per file

# File patterns to ignore
IGNORE_PATTERNS = [
    # Directories
    r"^\.git/",
    r"^node_modules/",
    r"^vendor/",
    r"^venv/",
    r"^\.venv/",
    r"^__pycache__/",
    r"^\.pytest_cache/",
    r"^dist/",
    r"^build/",
    r"^\.next/",
    r"^coverage/",
    
    # Lock files
    r"package-lock\.json$",
    r"yarn\.lock$",
    r"pnpm-lock\.yaml$",
    r"Pipfile\.lock$",
    r"poetry\.lock$",
    r"composer\.lock$",
    r"Gemfile\.lock$",
    r"Cargo\.lock$",
    
    # Binary/media files
    r"\.png$",
    r"\.jpg$",
    r"\.jpeg$",
    r"\.gif$",
    r"\.ico$",
    r"\.svg$",
    r"\.webp$",
    r"\.mp4$",
    r"\.mp3$",
    r"\.wav$",
    r"\.pdf$",
    r"\.zip$",
    r"\.tar$",
    r"\.gz$",
    r"\.woff$",
    r"\.woff2$",
    r"\.ttf$",
    r"\.eot$",
    
    # Generated/minified files
    r"\.min\.js$",
    r"\.min\.css$",
    r"\.map$",
    r"\.bundle\.js$",
    
    # IDE/editor files
    r"^\.vscode/",
    r"^\.idea/",
    r"\.DS_Store$",
    
    # Other
    r"^migrations/",
    r"\.pyc$",
    r"\.pyo$",
    r"\.so$",
    r"\.dll$",
    r"\.exe$",
]

# Compiled ignore patterns
IGNORE_REGEX = [re.compile(pattern, re.IGNORECASE) for pattern in IGNORE_PATTERNS]

# Language detection by extension
EXTENSION_TO_LANGUAGE = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".c": "c",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".r": "r",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".zsh": "bash",
    ".ps1": "powershell",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".xml": "xml",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "css",
    ".sass": "css",
    ".less": "css",
    ".md": "markdown",
    ".rst": "rst",
    ".txt": "text",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".dockerfile": "dockerfile",
    ".vue": "vue",
    ".svelte": "svelte",
}


@dataclass
class RepoFile:
    """Represents a file fetched from GitLab."""
    path: str
    content: str
    language: str
    size: int


@dataclass
class IndexingStats:
    """Statistics from the indexing process."""
    total_files_found: int
    files_indexed: int
    files_skipped: int
    total_bytes: int
    skipped_reasons: dict


def should_ignore(file_path: str) -> bool:
    """Check if a file should be ignored based on patterns."""
    for pattern in IGNORE_REGEX:
        if pattern.search(file_path):
            return True
    return False


def detect_language(file_path: str) -> str:
    """Detect programming language from file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    
    # Handle special cases
    basename = os.path.basename(file_path).lower()
    if basename == "dockerfile":
        return "dockerfile"
    if basename in ("makefile", "gnumakefile"):
        return "makefile"
    
    return EXTENSION_TO_LANGUAGE.get(ext, "text")


def parse_gitlab_url(url: str) -> tuple[str, str]:
    """
    Parse a GitLab URL to extract the base URL and project path.
    
    Supports formats:
    - https://gitlab.com/user/repo
    - https://gitlab.com/group/subgroup/repo
    - https://self-hosted.gitlab.com/user/repo
    
    Returns:
        Tuple of (gitlab_base_url, project_path)
    """
    parsed = urlparse(url.rstrip("/"))
    base_url = f"{parsed.scheme}://{parsed.netloc}"
    
    # Remove leading slash from path
    project_path = parsed.path.lstrip("/")
    
    # Remove .git suffix if present
    if project_path.endswith(".git"):
        project_path = project_path[:-4]
    
    return base_url, project_path


def get_project_metadata(repo_url: str) -> Dict[str, str]:
    """
    Get metadata for a specific GitLab project.
    
    Returns:
        Dict with project metadata: {name, description, topics, etc.}
    """
    gitlab_url = os.getenv("GITLAB_URL", "https://gitlab.com")
    gitlab_token = os.getenv("GITLAB_PAT")
    ssl_verify = os.getenv("GITLAB_SSL_VERIFY", "true").lower() in ("true", "1", "yes")
    
    if not gitlab_token:
        raise ValueError("GITLAB_PAT not found in environment")
    
    gl = gitlab.Gitlab(gitlab_url, private_token=gitlab_token, ssl_verify=ssl_verify)
    gl.auth()
    
    project_path = parse_gitlab_url(repo_url)
    project = gl.projects.get(project_path)
    
    return {
        "name": project.name,
        "description": project.description or "",
        "topics": getattr(project, "topics", []),
        "default_branch": project.default_branch,
    }


def list_all_projects(limit: int = 50) -> List[Dict[str, str]]:
    """
    List all GitLab projects accessible to the authenticated user.
    
    Returns:
        List of dicts with project info: {id, name, path, web_url, description, last_activity}
    """
    gitlab_url = os.getenv("GITLAB_URL", "https://gitlab.com")
    gitlab_token = os.getenv("GITLAB_PAT")
    ssl_verify = os.getenv("GITLAB_SSL_VERIFY", "true").lower() in ("true", "1", "yes")
    
    if not gitlab_token:
        raise ValueError("GITLAB_PAT not found in environment")
    
    gl = gitlab.Gitlab(gitlab_url, private_token=gitlab_token, ssl_verify=ssl_verify)
    gl.auth()
    
    projects = []
    # Get projects accessible to the user (owned, member of, or public)
    for project in gl.projects.list(membership=True, get_all=False, per_page=limit):
        projects.append({
            "id": project.id,
            "name": project.name,
            "path": project.path_with_namespace,
            "web_url": project.web_url,
            "description": project.description or "No description",
            "last_activity": project.last_activity_at,
            "namespace": project.namespace.get("full_path", ""),
        })
    
    return projects


class GitLabClient:
    """Client for fetching GitLab repository files."""
    
    def __init__(
        self,
        gitlab_url: Optional[str] = None,
        private_token: Optional[str] = None
    ):
        """
        Initialize the GitLab client.
        
        Args:
            gitlab_url: GitLab instance URL (defaults to GITLAB_URL env var)
            private_token: Personal Access Token (defaults to GITLAB_PAT env var)
        """
        self.gitlab_url = gitlab_url or os.getenv("GITLAB_URL", "https://gitlab.com")
        self.private_token = private_token or os.getenv("GITLAB_PAT")
        self.ssl_verify = os.getenv("GITLAB_SSL_VERIFY", "true").lower() in ("true", "1", "yes")
        
        if not self.private_token:
            raise ValueError(
                "GitLab Personal Access Token required. "
                "Set GITLAB_PAT environment variable or pass private_token."
            )
        
        self.gl = gitlab.Gitlab(
            url=self.gitlab_url,
            private_token=self.private_token,
            ssl_verify=self.ssl_verify
        )
    
    async def fetch_repository(
        self,
        repo_url: str,
        ref: str = "main",
        progress_callback=None
    ) -> tuple[list[RepoFile], IndexingStats]:
        """
        Fetch all eligible files from a GitLab repository.
        
        Args:
            repo_url: Full URL to the GitLab repository
            ref: Branch or tag to fetch (default: main)
            progress_callback: Async function to report progress
        
        Returns:
            Tuple of (list of RepoFile objects, IndexingStats)
        """
        base_url, project_path = parse_gitlab_url(repo_url)
        
        # Update client URL if different from default
        if base_url != self.gitlab_url:
            self.gl = gitlab.Gitlab(url=base_url, private_token=self.private_token)
        
        # Get the project
        try:
            project = self.gl.projects.get(project_path)
        except gitlab.exceptions.GitlabGetError as e:
            raise ValueError(f"Could not find project '{project_path}': {e}")
        
        # Try common default branches if 'main' fails
        branches_to_try = [ref, "main", "master", "develop"]
        tree = None
        used_ref = ref
        
        for branch in branches_to_try:
            try:
                tree = project.repository_tree(ref=branch, recursive=True, all=True)
                used_ref = branch
                break
            except gitlab.exceptions.GitlabGetError:
                continue
        
        if tree is None:
            raise ValueError(f"Could not find any valid branch in repository")
        
        # Filter to only files (not directories)
        files_in_tree = [item for item in tree if item["type"] == "blob"]
        
        stats = IndexingStats(
            total_files_found=len(files_in_tree),
            files_indexed=0,
            files_skipped=0,
            total_bytes=0,
            skipped_reasons={"ignored_pattern": 0, "too_large": 0, "max_files": 0, "decode_error": 0}
        )
        
        repo_files = []
        
        for item in files_in_tree:
            file_path = item["path"]
            
            # Check cost guardrails
            if stats.files_indexed >= MAX_FILES:
                stats.skipped_reasons["max_files"] += 1
                stats.files_skipped += 1
                continue
            
            if stats.total_bytes >= MAX_TOTAL_SIZE_BYTES:
                stats.skipped_reasons["max_files"] += 1
                stats.files_skipped += 1
                continue
            
            # Check ignore patterns
            if should_ignore(file_path):
                stats.skipped_reasons["ignored_pattern"] += 1
                stats.files_skipped += 1
                continue
            
            # Fetch file content
            try:
                file_obj = project.files.get(file_path=file_path, ref=used_ref)
                content = file_obj.decode().decode("utf-8", errors="replace")
                file_size = len(content.encode("utf-8"))
                
                # Check file size
                if file_size > MAX_FILE_SIZE_BYTES:
                    stats.skipped_reasons["too_large"] += 1
                    stats.files_skipped += 1
                    continue
                
                # Detect language
                language = detect_language(file_path)
                
                repo_file = RepoFile(
                    path=file_path,
                    content=content,
                    language=language,
                    size=file_size
                )
                
                repo_files.append(repo_file)
                stats.files_indexed += 1
                stats.total_bytes += file_size
                
                # Report progress
                if progress_callback:
                    await progress_callback(
                        f"Fetched {stats.files_indexed}/{min(len(files_in_tree), MAX_FILES)}: {file_path}"
                    )
                    
            except Exception as e:
                stats.skipped_reasons["decode_error"] += 1
                stats.files_skipped += 1
                continue
        
        return repo_files, stats


# Convenience function for quick usage
async def fetch_gitlab_repo(
    repo_url: str,
    ref: str = "main",
    progress_callback=None
) -> tuple[list[RepoFile], IndexingStats]:
    """
    Convenience function to fetch a GitLab repository.
    
    Args:
        repo_url: Full URL to the GitLab repository
        ref: Branch or tag to fetch
        progress_callback: Async function to report progress
    
    Returns:
        Tuple of (list of RepoFile objects, IndexingStats)
    """
    client = GitLabClient()
    return await client.fetch_repository(repo_url, ref, progress_callback)
