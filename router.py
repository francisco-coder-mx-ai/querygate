"""
QueryGate Routing Decision Engine
=================================
Determines whether a query should be handled locally or sent to an LLM.
Uses a scoring system based on NLP analysis to make the decision.

Design Philosophy:
- Conservative: When in doubt, route to LLM
- Transparent: Every decision can be explained
- Tunable: Thresholds can be adjusted based on accuracy metrics
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum

from nlp_engine import NLPEngine, AnalysisResult, Intent, analyze_query
from handlers import (
    HANDLERS, get_handler, handle_query, HandlerResult,
    CalculatorHandler, UnitConverterHandler, SentimentHandler,
    TextExtractorHandler, DateTimeHandler, SpellCheckHandler,
    LanguageDetectorHandler, TextUtilsHandler
)

# Import LLM handler
try:
    from llm_handler import LLMHandler, get_llm_handler, LLMResult
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    LLMResult = None


class RouteDecision(Enum):
    """Routing destinations"""
    LOCAL = "local"
    LLM = "llm"
    HYBRID = "hybrid"  # Local first, LLM if low confidence


@dataclass
class ScoreBreakdown:
    """Detailed breakdown of routing score calculation"""
    intent_score: int = 0
    pattern_score: int = 0
    entity_score: int = 0
    complexity_score: int = 0
    confidence_adjustment: int = 0
    total_score: int = 0

    explanations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "intent": self.intent_score,
            "pattern": self.pattern_score,
            "entity": self.entity_score,
            "complexity": self.complexity_score,
            "confidence_adj": self.confidence_adjustment,
            "total": self.total_score,
            "explanations": self.explanations
        }


@dataclass
class RoutingResult:
    """Complete routing decision with explanation"""
    query: str
    decision: RouteDecision
    handler_name: Optional[str]
    score: int
    threshold: int
    score_breakdown: ScoreBreakdown
    analysis: AnalysisResult
    handler_result: Optional[HandlerResult]
    llm_result: Optional[Any]  # LLMResult when routed to LLM
    llm_estimated_latency_ms: int
    llm_estimated_cost: float
    total_time_ms: float

    # Computed savings
    @property
    def latency_saved_ms(self) -> int:
        if self.handler_result and self.decision == RouteDecision.LOCAL:
            return self.llm_estimated_latency_ms - int(self.handler_result.execution_time_ms)
        return 0

    @property
    def cost_saved(self) -> float:
        if self.decision == RouteDecision.LOCAL:
            return self.llm_estimated_cost
        return 0.0

    @property
    def actual_llm_cost(self) -> float:
        if self.llm_result and hasattr(self.llm_result, 'cost'):
            return self.llm_result.cost
        return 0.0

    def to_dict(self) -> Dict:
        result_dict = {
            "query": self.query,
            "decision": self.decision.value,
            "handler": self.handler_name,
            "score": self.score,
            "threshold": self.threshold,
            "score_breakdown": self.score_breakdown.to_dict(),
            "analysis": {
                "intent": self.analysis.intent.value,
                "intent_confidence": self.analysis.intent_confidence,
                "entities": [{"type": e.type, "text": e.text} for e in self.analysis.entities],
                "pattern_matched": self.analysis.has_pattern_match,
                "primary_pattern": self.analysis.primary_pattern.pattern_name if self.analysis.primary_pattern else None,
                "complexity": self.analysis.complexity_score,
                "language": self.analysis.language,
                "analysis_time_ms": self.analysis.analysis_time_ms
            },
            "result": self.handler_result.to_dict() if self.handler_result else None,
            "llm_result": self.llm_result.to_dict() if self.llm_result and hasattr(self.llm_result, 'to_dict') else None,
            "llm_estimate": {
                "latency_ms": self.llm_estimated_latency_ms,
                "cost": self.llm_estimated_cost
            },
            "savings": {
                "latency_ms": self.latency_saved_ms,
                "cost": self.cost_saved
            },
            "total_time_ms": self.total_time_ms
        }
        return result_dict


class Router:
    """
    Main routing decision engine.

    Scoring System:
    - Negative scores favor LOCAL handling
    - Positive scores favor LLM handling
    - Score < threshold = LOCAL
    - Score >= threshold = LLM
    """

    # Intent scoring weights
    INTENT_SCORES = {
        Intent.CALCULATION: -30,
        Intent.CONVERSION: -30,
        Intent.EXTRACTION: -25,
        Intent.SENTIMENT: -20,
        Intent.LOOKUP: -20,
        Intent.DATETIME: -25,
        Intent.DEFINITION: -15,
        Intent.TRANSLATION: +20,  # Often needs LLM for quality
        Intent.CREATIVE: +50,
        Intent.REASONING: +50,
        Intent.EXPLANATION: +40,
        Intent.QUESTION: +10,
        Intent.COMMAND: +5,
        Intent.UNKNOWN: +15,
    }

    # Handler to intent mapping for selection
    INTENT_TO_HANDLER = {
        Intent.CALCULATION: CalculatorHandler,
        Intent.CONVERSION: UnitConverterHandler,
        Intent.SENTIMENT: SentimentHandler,
        Intent.EXTRACTION: TextExtractorHandler,
        Intent.DATETIME: DateTimeHandler,
        Intent.LOOKUP: SpellCheckHandler,
    }

    # LLM cost estimates (based on Claude Haiku pricing)
    LLM_ESTIMATES = {
        "latency_ms_base": 200,
        "latency_ms_per_word": 5,
        "cost_per_1k_input_tokens": 0.00025,
        "cost_per_1k_output_tokens": 0.00125,
        "avg_tokens_per_word": 1.3,
        "avg_output_tokens": 100,
    }

    def __init__(self, threshold: int = 0):
        """
        Initialize router with configurable threshold.

        Args:
            threshold: Score threshold for LLM routing.
                       Lower = more local, Higher = more LLM
                       Default 0 is balanced.
        """
        self.threshold = threshold
        self.nlp_engine = NLPEngine()

        # Statistics
        self.stats = {
            "total_queries": 0,
            "local_routed": 0,
            "llm_routed": 0,
            "total_cost_saved": 0.0,
            "total_latency_saved_ms": 0,
        }

    def route(self, query: str, execute: bool = True) -> RoutingResult:
        """
        Route a query to the appropriate handler.

        Args:
            query: User's input query
            execute: Whether to actually execute the handler

        Returns:
            RoutingResult with decision and (optionally) result
        """
        start_time = time.perf_counter()

        # Step 1: Analyze the query
        analysis = self.nlp_engine.analyze(query)

        # Step 2: Calculate routing score
        score, breakdown = self._calculate_score(analysis)

        # Step 3: Make routing decision
        if score < self.threshold:
            decision = RouteDecision.LOCAL
            handler = get_handler(query, analysis)
            handler_name = handler.name if handler else None
        else:
            decision = RouteDecision.LLM
            handler = None
            handler_name = "LLM"

        # Step 4: Execute handler if local and requested
        handler_result = None
        llm_result = None

        if execute and decision == RouteDecision.LOCAL and handler:
            handler_result = handler.handle(query, analysis)

            # If handler failed with low confidence, consider LLM fallback
            if not handler_result.success or handler_result.confidence < 0.5:
                decision = RouteDecision.LLM
                handler_name = "LLM (fallback)"

        # Step 4b: Execute LLM if routed there
        if execute and decision == RouteDecision.LLM and LLM_AVAILABLE:
            llm_handler = get_llm_handler()
            if llm_handler.is_available:
                llm_result = llm_handler.handle(query)
                handler_name = f"LLM ({llm_handler.model})"

        # Step 5: Calculate LLM estimates
        llm_latency, llm_cost = self._estimate_llm(query)

        # Step 6: Update stats
        self._update_stats(decision, llm_cost, llm_latency, handler_result, llm_result)

        total_time = (time.perf_counter() - start_time) * 1000

        return RoutingResult(
            query=query,
            decision=decision,
            handler_name=handler_name,
            score=score,
            threshold=self.threshold,
            score_breakdown=breakdown,
            analysis=analysis,
            handler_result=handler_result,
            llm_result=llm_result,
            llm_estimated_latency_ms=llm_latency,
            llm_estimated_cost=llm_cost,
            total_time_ms=round(total_time, 2)
        )

    def _calculate_score(self, analysis: AnalysisResult) -> Tuple[int, ScoreBreakdown]:
        """
        Calculate routing score based on analysis.

        Negative = local preferred
        Positive = LLM preferred
        """
        breakdown = ScoreBreakdown()

        # ═══════════════════════════════════════════════════════════
        # INTENT SCORING
        # ═══════════════════════════════════════════════════════════
        intent_score = self.INTENT_SCORES.get(analysis.intent, 0)
        breakdown.intent_score = intent_score

        if intent_score < 0:
            breakdown.explanations.append(
                f"Intent '{analysis.intent.value}' suggests local handling ({intent_score})"
            )
        elif intent_score > 0:
            breakdown.explanations.append(
                f"Intent '{analysis.intent.value}' suggests LLM ({intent_score})"
            )

        # ═══════════════════════════════════════════════════════════
        # PATTERN MATCHING BONUS
        # ═══════════════════════════════════════════════════════════
        if analysis.has_pattern_match:
            pattern_score = -40
            breakdown.pattern_score = pattern_score
            breakdown.explanations.append(
                f"Pattern '{analysis.primary_pattern.pattern_name}' matched - "
                f"handler available ({pattern_score})"
            )
        else:
            breakdown.pattern_score = 0
            if analysis.intent in [Intent.CALCULATION, Intent.CONVERSION]:
                breakdown.explanations.append(
                    "No specific pattern matched, may need more complex handling"
                )

        # ═══════════════════════════════════════════════════════════
        # ENTITY COVERAGE
        # ═══════════════════════════════════════════════════════════
        if analysis.entities:
            coverage = analysis.entity_coverage
            if coverage >= 0.8:
                entity_score = -20
                breakdown.explanations.append(
                    f"High entity coverage ({coverage:.0%}) - data is structured ({entity_score})"
                )
            elif coverage < 0.5:
                entity_score = +15
                breakdown.explanations.append(
                    f"Low entity coverage ({coverage:.0%}) - abstract content ({entity_score})"
                )
            else:
                entity_score = 0
            breakdown.entity_score = entity_score
        else:
            # No entities could mean very abstract query
            breakdown.entity_score = +10
            breakdown.explanations.append(
                "No concrete entities detected - possibly abstract query (+10)"
            )

        # ═══════════════════════════════════════════════════════════
        # COMPLEXITY FACTOR
        # ═══════════════════════════════════════════════════════════
        complexity_score = int(analysis.complexity_score * 30)
        breakdown.complexity_score = complexity_score

        if complexity_score > 15:
            breakdown.explanations.append(
                f"High complexity ({analysis.complexity_score:.2f}) - may need reasoning (+{complexity_score})"
            )
        elif complexity_score < 5:
            breakdown.explanations.append(
                f"Low complexity ({analysis.complexity_score:.2f}) - straightforward query (+{complexity_score})"
            )

        # ═══════════════════════════════════════════════════════════
        # CONFIDENCE ADJUSTMENT
        # ═══════════════════════════════════════════════════════════
        if analysis.intent_confidence < 0.6:
            confidence_adj = +20
            breakdown.explanations.append(
                f"Low intent confidence ({analysis.intent_confidence:.0%}) - uncertain routing (+{confidence_adj})"
            )
        elif analysis.intent_confidence > 0.9:
            confidence_adj = -10
            breakdown.explanations.append(
                f"High intent confidence ({analysis.intent_confidence:.0%}) - certain routing ({confidence_adj})"
            )
        else:
            confidence_adj = 0
        breakdown.confidence_adjustment = confidence_adj

        # ═══════════════════════════════════════════════════════════
        # TOTAL
        # ═══════════════════════════════════════════════════════════
        total = (
            breakdown.intent_score +
            breakdown.pattern_score +
            breakdown.entity_score +
            breakdown.complexity_score +
            breakdown.confidence_adjustment
        )
        breakdown.total_score = total

        return total, breakdown

    def _estimate_llm(self, query: str) -> Tuple[int, float]:
        """
        Estimate LLM latency and cost for a query.

        Returns:
            Tuple of (latency_ms, cost_dollars)
        """
        word_count = len(query.split())

        # Estimate latency
        latency = (
            self.LLM_ESTIMATES["latency_ms_base"] +
            word_count * self.LLM_ESTIMATES["latency_ms_per_word"]
        )

        # Estimate cost
        input_tokens = word_count * self.LLM_ESTIMATES["avg_tokens_per_word"]
        output_tokens = self.LLM_ESTIMATES["avg_output_tokens"]

        cost = (
            (input_tokens / 1000) * self.LLM_ESTIMATES["cost_per_1k_input_tokens"] +
            (output_tokens / 1000) * self.LLM_ESTIMATES["cost_per_1k_output_tokens"]
        )

        return int(latency), round(cost, 6)

    def _update_stats(
        self,
        decision: RouteDecision,
        llm_cost: float,
        llm_latency: int,
        handler_result: Optional[HandlerResult],
        llm_result: Optional[Any] = None
    ):
        """Update routing statistics"""
        self.stats["total_queries"] += 1

        if decision == RouteDecision.LOCAL and handler_result and handler_result.success:
            self.stats["local_routed"] += 1
            self.stats["total_cost_saved"] += llm_cost
            self.stats["total_latency_saved_ms"] += (
                llm_latency - int(handler_result.execution_time_ms)
            )
        else:
            self.stats["llm_routed"] += 1
            # Track actual LLM cost if available
            if llm_result and hasattr(llm_result, 'cost'):
                if "total_llm_cost" not in self.stats:
                    self.stats["total_llm_cost"] = 0.0
                self.stats["total_llm_cost"] += llm_result.cost

    def get_stats(self) -> Dict:
        """Get routing statistics"""
        total = self.stats["total_queries"]
        local = self.stats["local_routed"]

        return {
            "total_queries": total,
            "local_routed": local,
            "llm_routed": self.stats["llm_routed"],
            "local_percentage": round(local / max(total, 1) * 100, 1),
            "total_cost_saved": round(self.stats["total_cost_saved"], 4),
            "total_latency_saved_ms": self.stats["total_latency_saved_ms"],
            "avg_latency_saved_ms": round(
                self.stats["total_latency_saved_ms"] / max(local, 1), 1
            )
        }

    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            "total_queries": 0,
            "local_routed": 0,
            "llm_routed": 0,
            "total_cost_saved": 0.0,
            "total_latency_saved_ms": 0,
        }


# Convenience functions
_router_instance = None


def get_router(threshold: int = 0) -> Router:
    """Get or create the singleton router instance"""
    global _router_instance
    if _router_instance is None:
        _router_instance = Router(threshold)
    return _router_instance


def route_query(query: str, execute: bool = True) -> RoutingResult:
    """Convenience function to route a query"""
    return get_router().route(query, execute)


# Demo / Test
if __name__ == "__main__":
    router = Router()

    test_queries = [
        # Should route LOCAL
        "What's 15% tip on $67.50?",
        "Convert 5 miles to kilometers",
        "Is 'recieve' spelled correctly?",
        "What time is it in Tokyo?",
        "Extract emails from: contact john@example.com or support@test.org",
        "What's the sentiment of: I absolutely love this product!",
        "How many days until Christmas?",
        "What is 847 * 293?",

        # Should route LLM
        "Write me a haiku about programming",
        "Explain quantum entanglement in simple terms",
        "Why do birds migrate south for winter?",
        "Compare the economic policies of Keynes and Hayek",
        "Help me debug this Python function",
    ]

    print("=" * 80)
    print("QueryGate Router Demo")
    print("=" * 80)

    for query in test_queries:
        result = router.route(query)

        print(f"\nQuery: {query}")
        print(f"  Decision: {result.decision.value.upper()}")
        print(f"  Handler: {result.handler_name}")
        print(f"  Score: {result.score} (threshold: {result.threshold})")
        print(f"  Breakdown: intent={result.score_breakdown.intent_score}, "
              f"pattern={result.score_breakdown.pattern_score}, "
              f"entity={result.score_breakdown.entity_score}, "
              f"complexity={result.score_breakdown.complexity_score}")

        if result.handler_result:
            print(f"  Result: {result.handler_result.formatted_result[:80]}...")
            print(f"  Time: {result.handler_result.execution_time_ms}ms "
                  f"(vs LLM est. {result.llm_estimated_latency_ms}ms)")

    print("\n" + "=" * 80)
    print("Session Statistics")
    print("=" * 80)
    stats = router.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")
