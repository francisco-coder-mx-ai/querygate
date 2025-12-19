"""
QueryGate NLP Analysis Engine
=============================
A comprehensive NLP pipeline that analyzes queries to determine
the optimal handling strategy (local vs LLM).

Components:
- Tokenization & Preprocessing
- Intent Classification
- Entity Extraction (spaCy + Regex)
- Pattern Matching
- Complexity Scoring
- Language Detection
"""

import re
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from enum import Enum

# NLP Libraries
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False

try:
    from langdetect import detect, detect_langs
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False


class Intent(Enum):
    """Query intent categories"""
    CALCULATION = "calculation"
    CONVERSION = "conversion"
    EXTRACTION = "extraction"
    SENTIMENT = "sentiment"
    LOOKUP = "lookup"
    DATETIME = "datetime"
    DEFINITION = "definition"
    TRANSLATION = "translation"
    CREATIVE = "creative"
    REASONING = "reasoning"
    EXPLANATION = "explanation"
    QUESTION = "question"
    COMMAND = "command"
    UNKNOWN = "unknown"


@dataclass
class Entity:
    """Represents an extracted entity"""
    text: str
    type: str
    start: int
    end: int
    value: Optional[any] = None
    confidence: float = 1.0


@dataclass
class PatternMatch:
    """Represents a matched pattern"""
    pattern_name: str
    handler: str
    match: str
    groups: Dict[str, str] = field(default_factory=dict)
    confidence: float = 1.0


@dataclass
class AnalysisResult:
    """Complete analysis result for a query"""
    original_query: str
    normalized_query: str
    intent: Intent
    intent_confidence: float
    entities: List[Entity]
    patterns: List[PatternMatch]
    complexity_score: float
    language: str
    language_confidence: float
    word_count: int
    analysis_time_ms: float

    # Computed properties for routing
    @property
    def has_pattern_match(self) -> bool:
        return len(self.patterns) > 0

    @property
    def primary_pattern(self) -> Optional[PatternMatch]:
        return self.patterns[0] if self.patterns else None

    @property
    def entity_coverage(self) -> float:
        """Ratio of recognized vs total potential entities"""
        if not self.entities:
            return 0.0
        recognized = sum(1 for e in self.entities if e.confidence > 0.5)
        return recognized / len(self.entities)


class NLPEngine:
    """
    Main NLP analysis engine that coordinates all analysis components.

    Design Philosophy:
    - Fast: Complete analysis in <10ms
    - Comprehensive: Extract all relevant signals
    - Deterministic: Same input = same output
    """

    # Intent keyword patterns
    INTENT_KEYWORDS = {
        Intent.CALCULATION: [
            "calculate", "compute", "what is", "what's", "how much", "sum",
            "total", "tip", "percent", "percentage", "multiply", "divide",
            "add", "subtract", "plus", "minus", "times", "squared", "cubed",
            "average", "mean", "median"
        ],
        Intent.CONVERSION: [
            "convert", "how many", "in", "to", "from", "equals",
            "what is .* in", "miles", "kilometers", "pounds", "kilograms",
            "fahrenheit", "celsius", "feet", "meters", "gallons", "liters"
        ],
        Intent.EXTRACTION: [
            "extract", "find", "get", "pull", "list all", "show me all",
            "what are the", "identify"
        ],
        Intent.SENTIMENT: [
            "sentiment", "feeling", "emotion", "positive", "negative",
            "how does .* feel", "what is the mood", "tone"
        ],
        Intent.DATETIME: [
            "time", "date", "day", "when", "what day", "how long",
            "days until", "days from", "timezone", "clock"
        ],
        Intent.LOOKUP: [
            "spell", "spelling", "define", "definition", "meaning",
            "what does .* mean", "synonym", "antonym"
        ],
        Intent.CREATIVE: [
            "write", "create", "compose", "generate", "make up",
            "poem", "story", "song", "haiku", "limerick", "essay",
            "imagine", "pretend", "roleplay"
        ],
        Intent.REASONING: [
            "why", "how does", "explain", "analyze", "compare",
            "what if", "reason", "logic", "argument", "proof"
        ],
        Intent.EXPLANATION: [
            "explain", "describe", "tell me about", "what is",
            "how does .* work", "elaborate", "clarify"
        ],
        Intent.TRANSLATION: [
            "translate", "in spanish", "in french", "in german",
            "how do you say", "what is .* in"
        ]
    }

    # Entity patterns (regex-based)
    ENTITY_PATTERNS = {
        "MONEY": re.compile(r'\$[\d,]+\.?\d*|\d+\.?\d*\s*(dollars?|USD|euros?|EUR|pounds?|GBP)', re.I),
        "PERCENT": re.compile(r'\d+\.?\d*\s*%|(\d+\.?\d*)\s*percent', re.I),
        "NUMBER": re.compile(r'\b\d+\.?\d*\b'),
        "EMAIL": re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'),
        "PHONE": re.compile(r'(\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'),
        "URL": re.compile(r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[/\w.-]*'),
        "IP": re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'),
        "DATE": re.compile(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s*\d{4}', re.I),
        "TIME": re.compile(r'\b\d{1,2}:\d{2}\s*(?:am|pm)?\b|\b\d{1,2}\s*(?:am|pm)\b', re.I),
        "UNIT_LENGTH": re.compile(r'\b(miles?|mi|kilometers?|km|feet|ft|meters?|m|inches?|in|yards?|yd|centimeters?|cm|millimeters?|mm)\b', re.I),
        "UNIT_WEIGHT": re.compile(r'\b(pounds?|lbs?|kilograms?|kg|ounces?|oz|grams?|g|tons?)\b', re.I),
        "UNIT_TEMP": re.compile(r'\b(fahrenheit|celsius|kelvin|°?[FCK])\b', re.I),
        "UNIT_DATA": re.compile(r'\b(bytes?|kb|mb|gb|tb|kilobytes?|megabytes?|gigabytes?|terabytes?)\b', re.I),
    }

    # Handler patterns (direct mapping to handlers)
    HANDLER_PATTERNS = {
        # Tip calculation
        r'(\d+\.?\d*)\s*%?\s*tip\s*(?:on|for)?\s*\$?([\d.]+)': ('TIP_CALCULATOR', 'calculator'),
        r'tip\s*(?:on|for)?\s*\$?([\d.]+)\s*(?:at)?\s*(\d+\.?\d*)\s*%': ('TIP_CALCULATOR', 'calculator'),
        r'what(?:\'s|\s+is)?\s*(\d+\.?\d*)\s*%\s*(?:of|on)\s*\$?([\d.]+)': ('PERCENTAGE', 'calculator'),

        # Basic arithmetic
        r'(\d+\.?\d*)\s*([\+\-\*\/\^])\s*(\d+\.?\d*)': ('ARITHMETIC', 'calculator'),
        r'what(?:\'s|\s+is)?\s*(\d+\.?\d*)\s*(plus|minus|times|divided by|multiplied by)\s*(\d+\.?\d*)': ('ARITHMETIC', 'calculator'),

        # Unit conversion
        r'convert\s*([\d.]+)\s*(\w+)\s*(?:to|in)\s*(\w+)': ('UNIT_CONVERSION', 'converter'),
        r'([\d.]+)\s*(\w+)\s*(?:to|in|=)\s*(\w+)': ('UNIT_CONVERSION', 'converter'),
        r'how\s*many\s*(\w+)\s*(?:in|are in)\s*([\d.]+)\s*(\w+)': ('UNIT_CONVERSION', 'converter'),

        # Spelling
        r'(?:is|are)\s*["\']?(\w+)["\']?\s*(?:spelled?|spelt)\s*(?:correctly|right)?': ('SPELL_CHECK', 'spellcheck'),
        r'(?:how\s*do\s*(?:you|i)\s*)?spell\s*["\']?(\w+)["\']?': ('SPELL_CHECK', 'spellcheck'),
        r'spelling\s*(?:of)?\s*["\']?(\w+)["\']?': ('SPELL_CHECK', 'spellcheck'),

        # Time/timezone
        r'what\s*time\s*(?:is\s*it\s*)?(?:in|at)\s+(\w+(?:\s+\w+)?)': ('TIMEZONE', 'datetime'),
        r'current\s*time\s*(?:in|at)\s+(\w+(?:\s+\w+)?)': ('TIMEZONE', 'datetime'),
        r'time\s*(?:in|at)\s+(\w+(?:\s+\w+)?)': ('TIMEZONE', 'datetime'),

        # Date calculations
        r'(?:how\s*many\s*)?days?\s*(?:until|till|to)\s+(.+)': ('DAYS_UNTIL', 'datetime'),
        r'what\s*(?:day|date)\s*(?:is|was|will be)\s+(.+)': ('DATE_INFO', 'datetime'),
        r'(\d+)\s*days?\s*(?:from|after)\s*(?:now|today)': ('DATE_ADD', 'datetime'),

        # Sentiment
        r'(?:what(?:\'s|\s+is)?|analyze)\s*(?:the\s*)?sentiment\s*(?:of|for|in)?[:\s]*(.+)': ('SENTIMENT', 'sentiment'),
        r'(?:is|does)\s+["\']?(.+)["\']?\s+(?:positive|negative|neutral)': ('SENTIMENT', 'sentiment'),

        # Extraction
        r'extract\s*(?:all\s*)?(?:the\s*)?(emails?|phones?|numbers?|dates?|urls?|names?)\s*(?:from)?[:\s]*(.*)': ('EXTRACTION', 'extractor'),
        r'find\s*(?:all\s*)?(?:the\s*)?(emails?|phones?|numbers?|dates?|urls?|names?)\s*(?:in)?[:\s]*(.*)': ('EXTRACTION', 'extractor'),
        r'(?:list|get|show)\s*(?:all\s*)?(?:the\s*)?(emails?|phones?|urls?)\s*(?:from|in)?[:\s]*(.*)': ('EXTRACTION', 'extractor'),

        # Word/character count
        r'(?:count|how many)\s*(?:the\s*)?(words?|characters?|letters?|sentences?)\s*(?:in|of)?[:\s]*(.*)': ('WORD_COUNT', 'textutils'),
        r'word\s*count\s*(?:of|for)?[:\s]*(.*)': ('WORD_COUNT', 'textutils'),

        # Language detection
        r'what\s*language\s*(?:is)?[:\s]*["\']?(.+)["\']?': ('LANGUAGE_DETECT', 'language'),
        r'detect\s*(?:the\s*)?language\s*(?:of)?[:\s]*["\']?(.+)["\']?': ('LANGUAGE_DETECT', 'language'),

        # Creative writing (should route to LLM but pattern helps identify)
        r'write\s*(?:me\s*)?(?:a\s*)?(poem|haiku|story|limerick|essay|song)': ('CREATIVE_WRITE', 'llm'),
        r'compose\s*(?:a\s*)?(poem|haiku|story|song)': ('CREATIVE_WRITE', 'llm'),
        r'create\s*(?:a\s*)?(poem|story|essay)': ('CREATIVE_WRITE', 'llm'),
    }

    # Complexity indicators
    COMPLEXITY_BOOSTERS = [
        "because", "however", "although", "therefore", "consequently",
        "furthermore", "moreover", "nevertheless", "nonetheless",
        "would", "could", "might", "should", "if", "unless",
        "imagine", "suppose", "assume", "hypothetically",
        "compare", "contrast", "analyze", "evaluate", "synthesize",
        "implications", "consequences", "ramifications"
    ]

    COMPLEXITY_REDUCERS = [
        "what is", "how much", "convert", "calculate", "spell",
        "extract", "find", "list", "count", "simple"
    ]

    def __init__(self, load_spacy: bool = True):
        """Initialize the NLP engine"""
        self.nlp = None
        if load_spacy and SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load("en_core_web_sm")
            except OSError:
                print("Warning: spaCy model not found. Run: python -m spacy download en_core_web_sm")

        # Compile handler patterns
        self.compiled_patterns = [
            (re.compile(pattern, re.I), info)
            for pattern, info in self.HANDLER_PATTERNS.items()
        ]

    def analyze(self, query: str) -> AnalysisResult:
        """
        Perform comprehensive analysis on a query.

        Args:
            query: The user's input query

        Returns:
            AnalysisResult with all extracted information
        """
        start_time = time.perf_counter()

        # Step 1: Normalize query
        normalized = self._normalize(query)

        # Step 2: Detect language
        language, lang_confidence = self._detect_language(query)

        # Step 3: Extract entities
        entities = self._extract_entities(query, normalized)

        # Step 4: Match patterns
        patterns = self._match_patterns(normalized)

        # Step 5: Classify intent
        intent, intent_confidence = self._classify_intent(normalized, entities, patterns)

        # Step 6: Calculate complexity
        complexity = self._calculate_complexity(normalized, entities)

        # Calculate timing
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return AnalysisResult(
            original_query=query,
            normalized_query=normalized,
            intent=intent,
            intent_confidence=intent_confidence,
            entities=entities,
            patterns=patterns,
            complexity_score=complexity,
            language=language,
            language_confidence=lang_confidence,
            word_count=len(normalized.split()),
            analysis_time_ms=round(elapsed_ms, 2)
        )

    def _normalize(self, query: str) -> str:
        """Normalize query for consistent processing"""
        # Lowercase
        text = query.lower()

        # Expand contractions
        contractions = {
            "what's": "what is",
            "how's": "how is",
            "it's": "it is",
            "that's": "that is",
            "there's": "there is",
            "here's": "here is",
            "who's": "who is",
            "where's": "where is",
            "when's": "when is",
            "why's": "why is",
            "let's": "let us",
            "i'm": "i am",
            "you're": "you are",
            "we're": "we are",
            "they're": "they are",
            "isn't": "is not",
            "aren't": "are not",
            "wasn't": "was not",
            "weren't": "were not",
            "don't": "do not",
            "doesn't": "does not",
            "didn't": "did not",
            "can't": "cannot",
            "couldn't": "could not",
            "won't": "will not",
            "wouldn't": "would not",
            "shouldn't": "should not",
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)

        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()

        # Remove trailing punctuation (keep internal)
        text = re.sub(r'[?!.]+$', '', text)

        return text

    def _detect_language(self, text: str) -> Tuple[str, float]:
        """Detect the language of the query"""
        if not LANGDETECT_AVAILABLE:
            return "en", 0.99

        try:
            langs = detect_langs(text)
            if langs:
                return langs[0].lang, langs[0].prob
        except:
            pass

        return "en", 0.5

    def _extract_entities(self, original: str, normalized: str) -> List[Entity]:
        """Extract entities using regex patterns and spaCy NER"""
        entities = []

        # Regex-based entity extraction
        for entity_type, pattern in self.ENTITY_PATTERNS.items():
            for match in pattern.finditer(original):
                # Parse value for certain types
                value = None
                text = match.group(0)

                if entity_type == "MONEY":
                    # Extract numeric value
                    num_match = re.search(r'[\d,.]+', text)
                    if num_match:
                        value = float(num_match.group().replace(',', ''))

                elif entity_type == "PERCENT":
                    num_match = re.search(r'[\d.]+', text)
                    if num_match:
                        value = float(num_match.group())

                elif entity_type == "NUMBER":
                    try:
                        value = float(text)
                    except:
                        pass

                entities.append(Entity(
                    text=text,
                    type=entity_type,
                    start=match.start(),
                    end=match.end(),
                    value=value,
                    confidence=1.0
                ))

        # spaCy NER for named entities
        if self.nlp:
            doc = self.nlp(original)
            for ent in doc.ents:
                # Avoid duplicates with regex entities
                is_duplicate = any(
                    e.start <= ent.start_char < e.end or
                    e.start < ent.end_char <= e.end
                    for e in entities
                )
                if not is_duplicate:
                    entities.append(Entity(
                        text=ent.text,
                        type=ent.label_,
                        start=ent.start_char,
                        end=ent.end_char,
                        confidence=0.9
                    ))

        return entities

    def _match_patterns(self, normalized: str) -> List[PatternMatch]:
        """Match query against handler patterns"""
        matches = []

        for pattern, (pattern_name, handler) in self.compiled_patterns:
            match = pattern.search(normalized)
            if match:
                groups = {}
                for i, g in enumerate(match.groups()):
                    if g:
                        groups[f"group_{i}"] = g

                matches.append(PatternMatch(
                    pattern_name=pattern_name,
                    handler=handler,
                    match=match.group(0),
                    groups=groups,
                    confidence=0.95
                ))

        # Sort by specificity (longer matches are more specific)
        matches.sort(key=lambda m: len(m.match), reverse=True)

        return matches

    def _classify_intent(
        self,
        normalized: str,
        entities: List[Entity],
        patterns: List[PatternMatch]
    ) -> Tuple[Intent, float]:
        """Classify the primary intent of the query"""

        # If we have a strong pattern match, use that for intent
        if patterns:
            pattern = patterns[0]
            handler_to_intent = {
                'calculator': Intent.CALCULATION,
                'converter': Intent.CONVERSION,
                'sentiment': Intent.SENTIMENT,
                'extractor': Intent.EXTRACTION,
                'datetime': Intent.DATETIME,
                'spellcheck': Intent.LOOKUP,
                'textutils': Intent.EXTRACTION,
                'language': Intent.LOOKUP,
                'llm': Intent.CREATIVE,
            }
            if pattern.handler in handler_to_intent:
                return handler_to_intent[pattern.handler], pattern.confidence

        # Score each intent based on keywords
        intent_scores = {intent: 0.0 for intent in Intent}

        words = set(normalized.split())

        for intent, keywords in self.INTENT_KEYWORDS.items():
            for keyword in keywords:
                if '.*' in keyword:
                    # Regex pattern
                    if re.search(keyword, normalized):
                        intent_scores[intent] += 2.0
                elif keyword in normalized:
                    intent_scores[intent] += 1.0
                elif keyword in words:
                    intent_scores[intent] += 0.5

        # Boost based on entities
        entity_types = set(e.type for e in entities)

        if "MONEY" in entity_types or "PERCENT" in entity_types:
            intent_scores[Intent.CALCULATION] += 2.0

        if any(t.startswith("UNIT_") for t in entity_types):
            intent_scores[Intent.CONVERSION] += 2.0

        if "EMAIL" in entity_types or "PHONE" in entity_types or "URL" in entity_types:
            intent_scores[Intent.EXTRACTION] += 1.0

        if "DATE" in entity_types or "TIME" in entity_types:
            intent_scores[Intent.DATETIME] += 1.0

        # Find best intent
        best_intent = max(intent_scores, key=intent_scores.get)
        best_score = intent_scores[best_intent]

        # Calculate confidence
        total_score = sum(intent_scores.values())
        if total_score > 0:
            confidence = best_score / total_score
        else:
            confidence = 0.5
            best_intent = Intent.QUESTION

        # If no strong signal, default to QUESTION or UNKNOWN
        if best_score < 1.0:
            if '?' in normalized or any(w in normalized for w in ['what', 'how', 'why', 'when', 'where', 'who']):
                return Intent.QUESTION, 0.6
            return Intent.UNKNOWN, 0.3

        return best_intent, min(confidence + 0.3, 0.99)

    def _calculate_complexity(self, normalized: str, entities: List[Entity]) -> float:
        """
        Calculate query complexity score (0.0 to 1.0).
        Higher = more complex = more likely to need LLM.
        """
        score = 0.0
        words = normalized.split()
        word_count = len(words)

        # Length factor (longer queries tend to be more complex)
        # But cap it - very long queries might just have lots of data
        length_factor = min(word_count / 40, 0.25)
        score += length_factor

        # Clause indicators (complex sentences)
        for booster in self.COMPLEXITY_BOOSTERS:
            if booster in normalized:
                score += 0.08

        # Simplicity indicators
        for reducer in self.COMPLEXITY_REDUCERS:
            if reducer in normalized:
                score -= 0.05

        # Multiple questions/requests
        question_words = sum(1 for w in ['what', 'how', 'why', 'when', 'where', 'who'] if w in words)
        if question_words > 1:
            score += 0.1 * (question_words - 1)

        # Abstract vs concrete (entities = concrete)
        if entities:
            concrete_ratio = len(entities) / max(word_count / 5, 1)
            score -= min(concrete_ratio * 0.1, 0.15)
        else:
            # No concrete entities = more abstract
            score += 0.15

        # Ensure bounds
        return max(0.0, min(1.0, score))


# Singleton instance for convenience
_engine_instance = None

def get_engine() -> NLPEngine:
    """Get or create the singleton NLP engine instance"""
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = NLPEngine()
    return _engine_instance


def analyze_query(query: str) -> AnalysisResult:
    """Convenience function to analyze a query"""
    return get_engine().analyze(query)


if __name__ == "__main__":
    # Test the engine
    engine = NLPEngine()

    test_queries = [
        "What's 15% tip on $67.50?",
        "Convert 5 miles to kilometers",
        "Extract all emails from: contact john@example.com or support@test.org",
        "What's the sentiment of: I absolutely love this product!",
        "Is 'recieve' spelled correctly?",
        "What time is it in Tokyo?",
        "How many days until Christmas?",
        "Write me a haiku about programming",
        "Explain quantum entanglement in simple terms",
        "What is 847 * 293?",
    ]

    print("=" * 80)
    print("QueryGate NLP Engine Test")
    print("=" * 80)

    for query in test_queries:
        result = engine.analyze(query)
        print(f"\nQuery: {query}")
        print(f"  Intent: {result.intent.value} ({result.intent_confidence:.2%})")
        print(f"  Entities: {[(e.type, e.text) for e in result.entities]}")
        print(f"  Pattern: {result.primary_pattern.pattern_name if result.primary_pattern else 'None'}")
        print(f"  Complexity: {result.complexity_score:.2f}")
        print(f"  Analysis Time: {result.analysis_time_ms:.2f}ms")
