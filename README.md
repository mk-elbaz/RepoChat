# 🚀 RepoChat: Intelligent GitLab Codebase Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![LangChain](https://img.shields.io/badge/LangChain-v0.3-orange.svg)](https://python.langchain.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector_Store-red.svg)](https://qdrant.tech/)
[![OpenAI](https://img.shields.io/badge/OpenAI-GPT--4o_/_o4--mini-green.svg)](https://openai.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**RepoChat** is a sophisticated RAG (Retrieval-Augmented Generation) tool designed to help developers navigate and understand complex GitLab repositories. Unlike simple chat-with-code tools, RepoChat uses **AST-based chunking** and **Knowledge Graph construction** to grasp the true structure and relationships within your code.

---

## 💡 The "Why"

Reading and understanding a large, unfamiliar codebase is one of the most time-consuming tasks for any engineer. I often found it challenging to efficiently grasp the architecture of other projects, which led me to build RepoChat. Traditional search tools often fail to capture the deep relationships between components. I built this tool to:
- **Accelerate Onboarding**: Quickly understand how a new-to-you codebase is structured.
- **Reduce Cognitive Load**: Grasp complex architectures and data flows without manual tracing.
- **Improve Search Accuracy**: Use AST data to ensure code chunks are context-aware and boundary-aligned.
- **Enable Deep Debugging**: Leverage reasoning models like `o4-mini` for complex refactoring and bug hunting.

## ✨ Key Features

- **🧠 AST-Aware Chunking**: Uses `tree-sitter` to split code at logical boundaries (functions, classes) instead of arbitrary token counts.
- **🕸️ Knowledge Graph Integration**: Maps callers, callees, and imports to provide a holistic view of the repository.

- **🔀 Intelligent Model Routing**: Automatically selects the best model for the task:
  - ⚡ **GPT-4o**: Fast conversational responses and general explanations.
  - 🧠 **o4-mini / o3**: Deep reasoning for complex code generation and structural analysis.
- **🧤 Multi-Stage Retrieval**: Combines vector search, graph expansion, and cross-encoder reranking for maximum relevance.
- **📈 Framework-Aware**: Specially understands patterns in FastAPI, Django, Laravel, and more.
- **🔒 Cost Guardrails**: Built-in limits on repository size and file counts to manage computational costs.

## 🛠️ Architecture & Tech Stack

RepoChat is built on a modern, robust AI stack:
- **Backend/UI**: [Chainlit](https://chainlit.io/) for high-performance streaming chat interfaces.
- **Orchestration**: [LangChain](https://python.langchain.com/) for RAG pipeline management.
- **Vector Database**: [Qdrant Cloud](https://qdrant.tech/) for scalable, high-speed semantic search.
- **Code Parsing**: [Tree-sitter](https://tree-sitter.github.io/) for language-agnostic Abstract Syntax Tree analysis.
- **Models**: OpenAI GPT-4o, o4-mini, and o3.

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- A GitLab Personal Access Token (PAT)
- OpenAI API Key
- Qdrant Cloud URL & API Key (Free tier available)

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mk-elbaz/RepoChat.git
   cd RepoChat
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   Copy the example environment file and fill in your details:
   ```bash
   cp .env.example .env
   ```
   *Edit `.env` with your API keys.*

4. **Run the application:**
   ```bash
   chainlit run app.py -w
   ```

## 📂 Usage Commands

- `/projects`: Browse your GitLab projects.
- `/index <repo-url>`: Index a repository with the enhanced pipeline.
- `/repos`: List all indexed repositories.
- `/use <repo-url>`: Switch the active repository context.
- `/help`: Detailed command list.

## 🏗️ Future Improvements

- [ ] **Local LLM Support**: Integrate Ollama/vLLM for fully private deployments.
- [ ] **GitHub Integration**: Expand beyond GitLab to support public GitHub repos.
- [ ] **Interactive Visualizer**: A visual Knowledge Graph explorer to see code relationships in 3D.
- [ ] **Auto-Documentation**: One-click generation of technical architecture documents from the indexed graph.

---

*This project was developed to showcase advanced RAG techniques and structural code analysis. Feel free to contribute or reach out with feedback!*
