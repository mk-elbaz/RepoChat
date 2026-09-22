# 🚀 RepoChat - Chat with your GitLab Code

Welcome to **RepoChat**! I'm your AI coding assistant that can help you understand and navigate your GitLab repositories.

## Getting Started

### 1️⃣ Index a Repository
Use the `/index` command to index a GitLab repository:

```
/index https://gitlab.com/username/repository
```

This will fetch the repository, chunk the code intelligently, and store it for semantic search.

### 2️⃣ Ask Questions
Once indexed, just ask questions about your code:

- *"How is user authentication handled?"*
- *"What does the main function do?"*
- *"Explain the database schema"*
- *"Where is the API rate limiting implemented?"*

## Features

✅ **Code-Aware Chunking** - Splits code by functions/classes, not arbitrary character counts  
✅ **Smart Citations** - Every answer includes file paths and line numbers  
✅ **Streaming Responses** - See answers as they're generated  
✅ **Cost Guardrails** - Limits on file count/size to prevent runaway costs  

## Tips

- Be specific in your questions for better results
- Reference function or class names if you know them
- Ask follow-up questions to dive deeper

---
*Powered by OpenAI GPT-4o and Qdrant Cloud*
