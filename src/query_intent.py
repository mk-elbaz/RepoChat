"""
Query Intent Classifier.

Lightweight classifier to detect the intent behind a user's query,
enabling dynamic file priority weighting during retrieval.

Intent categories:
- LOGIC: Backend implementation, APIs, database, business logic
- PRESENTATION: Frontend, UI, CSS, HTML, templates, styling
- CONFIG: Configuration, environment, settings
- DATA: Database schema, migrations, models
- TEST: Testing, specs, coverage
- DOCS: Documentation, README, comments
- GENERAL: Ambiguous or mixed intent

Task complexity classification for model routing:
- CHAT: Simple questions, explanations, summaries → gpt-4o (fast)
- CODE_GEN: Write/modify/debug code → o1-mini (reasoning)
- DEBUG: Complex multi-file debugging, architecture → o1 (deep reasoning)
"""

import os
from enum import Enum
from typing import Dict, List, Tuple, Optional
import re


class QueryIntent(Enum):
    """Types of query intent."""
    LOGIC = "logic"           # How does X work? API, flow, backend
    PRESENTATION = "presentation"  # UI, CSS, HTML, frontend, styling
    CONFIG = "config"         # Configuration, environment, settings
    DATA = "data"            # Database, schema, models, migrations
    TEST = "test"            # Testing, specs, fixtures
    DOCS = "docs"            # Documentation, README
    GENERAL = "general"      # Ambiguous or mixed


class TaskType(Enum):
    """Task complexity for model routing."""
    CHAT = "chat"           # General questions, explanations → gpt-4o
    CODE_GEN = "code_gen"   # Write/modify code, fix bugs → o1-mini
    DEBUG = "debug"         # Complex debugging, architecture → o1


# Keyword patterns for each intent (case-insensitive)
# Format: list of (pattern, weight) tuples
# Higher weight = stronger signal for that intent
INTENT_PATTERNS: Dict[QueryIntent, List[Tuple[str, float]]] = {
    QueryIntent.LOGIC: [
        # Strong signals
        (r"\bhow\s+(does|do|is|are|can)\b", 1.5),
        (r"\bwhat\s+happens\s+when\b", 1.5),
        (r"\bflow\b", 1.2),
        (r"\bprocess\b", 1.0),
        (r"\bhandle[sd]?\b", 1.2),
        (r"\bimplement(ed|ation)?\b", 1.2),
        (r"\bvalidat(e|ion|es)\b", 1.0),
        (r"\bauth(entication|orization)?\b", 1.0),
        (r"\blogin|logout|signup|register\b", 1.0),
        (r"\bpassword\b", 0.8),
        (r"\bapi\b", 1.2),
        (r"\bendpoint\b", 1.0),
        (r"\brequest|response\b", 0.8),
        (r"\bcontroller\b", 1.2),
        (r"\bservice\b", 1.0),
        (r"\bmiddleware\b", 1.0),
        (r"\broute|routing\b", 0.8),
        (r"\bfunction|method\b", 0.8),
        (r"\bcalled|calls|invoke\b", 0.8),
        (r"\breturn[s]?\b", 0.6),
        (r"\berror\s+handling\b", 1.0),
        (r"\bexception\b", 0.8),
        (r"\bqueue|job|worker\b", 1.0),
        (r"\bevent|listener\b", 0.8),
        (r"\bpolicy|permission|role\b", 1.0),
    ],
    
    QueryIntent.PRESENTATION: [
        # Strong signals
        (r"\b(css|scss|sass|less)\b", 2.0),
        (r"\bstyl(e|ing|ed)\b", 1.5),
        (r"\bhtml\b", 1.5),
        (r"\btemplate\b", 1.2),
        (r"\bblade\b", 1.5),  # Laravel blade templates
        (r"\bview[s]?\b", 1.0),
        (r"\bui\b", 1.5),
        (r"\bux\b", 1.2),
        (r"\bfrontend|front-end|front end\b", 1.5),
        (r"\bbutton\b", 1.5),
        (r"\bform\b", 0.8),
        (r"\binput\b", 0.8),
        (r"\bcolor|colour\b", 1.5),
        (r"\bfont\b", 1.2),
        (r"\blayout\b", 1.2),
        (r"\bmargin|padding\b", 1.5),
        (r"\balign(ment|ed)?\b", 1.2),
        (r"\bresponsive\b", 1.2),
        (r"\bmobile\b", 0.8),
        (r"\bdesktop\b", 0.8),
        (r"\bcomponent\b", 1.0),
        (r"\brender(ed|ing)?\b", 0.8),
        (r"\bdisplay(ed|ing)?\b", 1.0),
        (r"\bshow(s|ing|n)?\b", 0.6),
        (r"\bhide|hidden\b", 0.8),
        (r"\bvisible|visibility\b", 1.0),
        (r"\bimage|icon|logo\b", 1.0),
        (r"\banimation|transition\b", 1.2),
        (r"\bjavascript|js\b", 0.8),  # Could be logic, but often UI-related
        (r"\breact|vue|angular\b", 1.0),
        (r"\bpage\b", 0.6),
    ],
    
    QueryIntent.CONFIG: [
        (r"\bconfig(uration)?\b", 1.5),
        (r"\bsetting[s]?\b", 1.2),
        (r"\b\.env\b", 1.5),
        (r"\benvironment\b", 1.2),
        (r"\bvariable[s]?\b", 0.8),
        (r"\bsecret[s]?\b", 1.0),
        (r"\bapi[_\s]?key\b", 1.2),
        (r"\bcredential[s]?\b", 1.0),
        (r"\bdatabase\s+(connection|config)\b", 1.2),
        (r"\bhost|port\b", 0.8),
        (r"\burl\b", 0.6),
    ],
    
    QueryIntent.DATA: [
        (r"\bdatabase\b", 1.2),
        (r"\bmodel[s]?\b", 1.0),
        (r"\bschema\b", 1.5),
        (r"\bmigration[s]?\b", 1.5),
        (r"\btable[s]?\b", 1.2),
        (r"\bcolumn[s]?\b", 1.2),
        (r"\bfield[s]?\b", 0.8),
        (r"\brelation(ship)?[s]?\b", 1.2),
        (r"\bforeign\s+key\b", 1.2),
        (r"\bindex(es)?\b", 0.8),
        (r"\bquery|queries\b", 1.0),
        (r"\bsql\b", 1.2),
        (r"\beloquent\b", 1.0),  # Laravel ORM
        (r"\borm\b", 1.0),
        (r"\bseed(er|ing)?\b", 1.2),
    ],
    
    QueryIntent.TEST: [
        (r"\btest(s|ing)?\b", 1.5),
        (r"\bspec[s]?\b", 1.5),
        (r"\bunit\s+test\b", 1.5),
        (r"\bintegration\s+test\b", 1.5),
        (r"\bfixture[s]?\b", 1.2),
        (r"\bmock(ing|ed)?\b", 1.2),
        (r"\bstub[s]?\b", 1.0),
        (r"\bassertion[s]?\b", 1.0),
        (r"\bcoverage\b", 1.2),
        (r"\bphpunit|pytest|jest|mocha\b", 1.5),
    ],
    
    QueryIntent.DOCS: [
        (r"\bdocument(ation)?\b", 1.5),
        (r"\breadme\b", 1.5),
        (r"\bcomment[s]?\b", 1.0),
        (r"\bdescribe\b", 0.6),
        (r"\bexplain\b", 0.6),
        (r"\bwhat\s+is\b", 0.8),
    ],
}


# File category weights for each intent
# Keys are FileCategory values (strings), values are multipliers
# NOTE: Test files often have high semantic similarity because they describe what code does,
#       so we need to aggressively demote them for non-test queries (0.1 instead of 0.3)
INTENT_WEIGHTS: Dict[QueryIntent, Dict[str, float]] = {
    QueryIntent.LOGIC: {
        "controller": 1.0,
        "service": 1.0,
        "repository": 1.0,
        "auth": 1.0,
        "middleware": 0.95,
        "model": 0.85,
        "policy": 0.9,
        "route": 0.85,
        "job": 0.85,
        "event": 0.85,
        "listener": 0.85,
        "migration": 0.5,
        "config": 0.5,
        "component": 0.4,
        "test": 0.1,        # Aggressively demote tests - they describe but don't implement
        "doc": 0.2,
        "view": 0.25,       # Demote views for logic questions
        "template": 0.25,
        "asset": 0.1,
        "other": 0.5,
    },
    
    QueryIntent.PRESENTATION: {
        "view": 1.0,        # Boost views for UI questions
        "template": 1.0,
        "component": 1.0,
        "asset": 0.9,
        "controller": 0.5,  # Controllers may render views
        "route": 0.4,
        "service": 0.3,
        "model": 0.3,
        "repository": 0.2,
        "middleware": 0.3,
        "auth": 0.3,
        "policy": 0.2,
        "job": 0.2,
        "event": 0.2,
        "listener": 0.2,
        "migration": 0.1,
        "config": 0.3,
        "test": 0.1,        # Aggressively demote tests
        "doc": 0.3,
        "other": 0.4,
    },
    
    QueryIntent.CONFIG: {
        "config": 1.0,
        "controller": 0.5,
        "service": 0.5,
        "middleware": 0.6,
        "model": 0.4,
        "route": 0.5,
        "view": 0.2,
        "template": 0.2,
        "migration": 0.6,
        "auth": 0.7,
        "test": 0.1,        # Aggressively demote tests
        "doc": 0.5,
        "other": 0.4,
    },
    
    QueryIntent.DATA: {
        "model": 1.0,
        "migration": 1.0,
        "repository": 0.9,
        "service": 0.7,
        "controller": 0.5,
        "config": 0.5,
        "route": 0.3,
        "view": 0.2,
        "template": 0.2,
        "test": 0.15,       # Demote tests (slightly less aggressive - tests may show schema usage)
        "doc": 0.3,
        "other": 0.4,
    },
    
    QueryIntent.TEST: {
        "test": 1.0,
        "controller": 0.6,
        "service": 0.6,
        "model": 0.5,
        "repository": 0.5,
        "config": 0.4,
        "route": 0.3,
        "view": 0.2,
        "template": 0.2,
        "doc": 0.4,
        "other": 0.4,
    },
    
    QueryIntent.DOCS: {
        "doc": 1.0,
        "config": 0.6,
        "controller": 0.5,
        "service": 0.5,
        "model": 0.5,
        "route": 0.5,
        "view": 0.4,
        "template": 0.4,
        "test": 0.2,        # Demote tests for doc queries
        "other": 0.5,
    },
    
    QueryIntent.GENERAL: {
        # Neutral weights - slight preference for logic files
        # Still demote tests as users usually want implementation, not tests
        "controller": 0.9,
        "service": 0.9,
        "repository": 0.85,
        "model": 0.85,
        "auth": 0.9,
        "middleware": 0.8,
        "policy": 0.8,
        "route": 0.75,
        "job": 0.75,
        "event": 0.75,
        "listener": 0.75,
        "migration": 0.6,
        "config": 0.6,
        "component": 0.6,
        "view": 0.5,
        "template": 0.5,
        "test": 0.2,        # Demote tests - users usually want implementation
        "doc": 0.5,
        "asset": 0.3,
        "other": 0.5,
    },
}


class QueryIntentClassifier:
    """
    Classifies query intent using keyword pattern matching.
    
    This is a lightweight, fast classifier suitable for runtime use.
    For production, could be replaced with a small ML model.
    """
    
    def __init__(self):
        # Precompile regex patterns
        self._compiled_patterns: Dict[QueryIntent, List[Tuple[re.Pattern, float]]] = {}
        for intent, patterns in INTENT_PATTERNS.items():
            self._compiled_patterns[intent] = [
                (re.compile(pattern, re.IGNORECASE), weight)
                for pattern, weight in patterns
            ]
    
    def classify(self, query: str) -> QueryIntent:
        """
        Classify query intent.
        
        Args:
            query: The user's query string
            
        Returns:
            QueryIntent enum value
        """
        scores = self._compute_intent_scores(query)
        
        # If no strong signal, return GENERAL
        if not scores or max(scores.values()) < 1.0:
            return QueryIntent.GENERAL
        
        # Return intent with highest score
        return max(scores, key=scores.get)
    
    def classify_with_confidence(self, query: str) -> Tuple[QueryIntent, float, Dict[QueryIntent, float]]:
        """
        Classify query with confidence score and all intent scores.
        
        Args:
            query: The user's query string
            
        Returns:
            Tuple of (intent, confidence, all_scores)
        """
        scores = self._compute_intent_scores(query)
        
        if not scores:
            return QueryIntent.GENERAL, 0.0, {}
        
        # Find top intent
        top_intent = max(scores, key=scores.get)
        top_score = scores[top_intent]
        
        # Compute confidence as ratio of top score to total
        total_score = sum(scores.values())
        confidence = top_score / total_score if total_score > 0 else 0.0
        
        return top_intent, confidence, scores
    
    def _compute_intent_scores(self, query: str) -> Dict[QueryIntent, float]:
        """Compute scores for each intent based on pattern matches."""
        scores = {}
        
        for intent, patterns in self._compiled_patterns.items():
            intent_score = 0.0
            for pattern, weight in patterns:
                matches = pattern.findall(query)
                if matches:
                    intent_score += weight * len(matches)
            
            if intent_score > 0:
                scores[intent] = intent_score
        
        return scores
    
    def get_weights_for_query(self, query: str) -> Dict[str, float]:
        """
        Get file category weights appropriate for the query.
        
        Args:
            query: The user's query string
            
        Returns:
            Dict mapping file category names to weight multipliers
        """
        intent = self.classify(query)
        return INTENT_WEIGHTS.get(intent, INTENT_WEIGHTS[QueryIntent.GENERAL])


def classify_query_intent(query: str) -> QueryIntent:
    """
    Convenience function to classify a query.
    
    Args:
        query: The user's query string
        
    Returns:
        QueryIntent enum value
    """
    classifier = QueryIntentClassifier()
    return classifier.classify(query)


def get_weights_for_query(query: str) -> Dict[str, float]:
    """
    Convenience function to get category weights for a query.
    
    Args:
        query: The user's query string
        
    Returns:
        Dict mapping file category names to weight multipliers
    """
    classifier = QueryIntentClassifier()
    return classifier.get_weights_for_query(query)


# =============================================================================
# TASK COMPLEXITY CLASSIFIER (Model Routing)
# =============================================================================

# LLM-based complexity classification using gpt-4o-mini
COMPLEXITY_SYSTEM_PROMPT = """You are a query router for a code assistant. Classify the user's query complexity.

Return EXACTLY one of these labels:
- SIMPLE: General questions, explanations, summaries, "what is", "how does X work", "explain"
- COMPLEX: Write code, modify code, fix bugs, implement features, debug errors, "write", "create", "fix", "implement", "add"
- DEEP: Multi-file refactoring, architecture analysis, circular dependencies, "refactor", "redesign", "untangle"

Respond with ONLY the label, nothing else."""


async def classify_task_complexity(query: str, use_llm: bool = True) -> TaskType:
    """
    Classify query complexity for model routing.
    
    Uses gpt-4o-mini for fast classification, with keyword fallback.
    
    Args:
        query: The user's query string
        use_llm: Whether to use LLM classification (True) or keyword-only (False)
        
    Returns:
        TaskType enum value
    """
    # Keyword-based heuristics for quick classification
    query_lower = query.lower()
    
    # DEEP signals (architecture, multi-file refactoring)
    deep_patterns = [
        r"\brefactor\b", r"\bredesign\b", r"\barchitecture\b",
        r"\bcircular\s+depend", r"\buntangle\b", r"\brestructure\b",
        r"\bmulti.?file\b", r"\bacross\s+(all|multiple)\s+files\b",
        r"\bdecompose\b", r"\bsplit\s+(the\s+)?class\b",
    ]
    
    # CODE_GEN signals (writing/modifying code)
    codegen_patterns = [
        r"\bwrite\b", r"\bcreate\b", r"\bimplement\b", r"\badd\b",
        r"\bfix\b", r"\bdebug\b", r"\bmodify\b", r"\bchange\b",
        r"\bupdate\b", r"\bconvert\b", r"\bmigrate\b",
        r"\berror\b", r"\bbug\b", r"\bbroken\b", r"\bdoesn'?t\s+work\b",
        r"\bgenerate\b", r"\bbuild\b", r"\bcode\b.*\bfor\b",
    ]
    
    # Check for DEEP patterns first
    for pattern in deep_patterns:
        if re.search(pattern, query_lower):
            return TaskType.DEBUG
    
    # Check for CODE_GEN patterns
    for pattern in codegen_patterns:
        if re.search(pattern, query_lower):
            # Use LLM to distinguish between simple fix and complex code gen
            if use_llm:
                return await _llm_classify_complexity(query)
            return TaskType.CODE_GEN
    
    # Default: if use_llm, let LLM decide; otherwise CHAT
    if use_llm:
        return await _llm_classify_complexity(query)
    return TaskType.CHAT


async def _llm_classify_complexity(query: str) -> TaskType:
    """
    Use gpt-4o-mini to classify query complexity.
    
    This is fast (~200ms) and more accurate than pure keyword matching.
    """
    try:
        from openai import AsyncOpenAI
        
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        
        response = await client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": COMPLEXITY_SYSTEM_PROMPT},
                {"role": "user", "content": query}
            ],
            max_tokens=10,
            temperature=0
        )
        
        result = response.choices[0].message.content.strip().upper()
        
        if "DEEP" in result:
            return TaskType.DEBUG
        elif "COMPLEX" in result:
            return TaskType.CODE_GEN
        else:
            return TaskType.CHAT
            
    except Exception as e:
        # Fallback to keyword-based classification on error
        import logging
        logging.warning(f"LLM complexity classification failed: {e}, using keyword fallback")
        return await classify_task_complexity(query, use_llm=False)


def classify_task_complexity_sync(query: str) -> TaskType:
    """
    Synchronous keyword-only complexity classification.
    
    Use this when async is not available or for quick checks.
    """
    import asyncio
    # Run the async version with use_llm=False for sync contexts
    return asyncio.get_event_loop().run_until_complete(
        classify_task_complexity(query, use_llm=False)
    )

