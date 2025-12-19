"""
QueryGate LLM Handler
=====================
Real LLM integration for queries that need reasoning/creativity.
Uses Claude API when local handlers can't handle the query.
"""

import os
import time
from dataclasses import dataclass
from typing import Optional, Dict, Any

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False


@dataclass
class LLMResult:
    """Result from LLM call"""
    success: bool
    response: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cost: float

    def to_dict(self) -> Dict:
        return {
            "success": self.success,
            "response": self.response,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "cost": self.cost
        }


class LLMHandler:
    """
    Handles queries that require LLM capabilities.
    Uses Claude API for real responses.
    """

    # Pricing per 1M tokens (Claude 3.5 Haiku)
    PRICING = {
        "claude-3-5-haiku-20241022": {
            "input": 1.00,   # $1 per 1M input tokens
            "output": 5.00,  # $5 per 1M output tokens
        },
        "claude-3-5-sonnet-20241022": {
            "input": 3.00,
            "output": 15.00,
        }
    }

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-haiku-20241022"):
        """
        Initialize LLM handler.

        Args:
            api_key: Anthropic API key (or use ANTHROPIC_API_KEY env var)
            model: Model to use (default: haiku for cost efficiency)
        """
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model
        self.client = None

        if ANTHROPIC_AVAILABLE and self.api_key:
            self.client = anthropic.Anthropic(api_key=self.api_key)

    @property
    def is_available(self) -> bool:
        return self.client is not None

    def handle(self, query: str, context: Optional[str] = None) -> LLMResult:
        """
        Send query to LLM and get response.

        Args:
            query: User's query
            context: Optional context about why this was routed to LLM

        Returns:
            LLMResult with response and metrics
        """
        if not self.is_available:
            return LLMResult(
                success=False,
                response="LLM not available. Set ANTHROPIC_API_KEY environment variable.",
                model="none",
                input_tokens=0,
                output_tokens=0,
                latency_ms=0,
                cost=0
            )

        start_time = time.perf_counter()

        try:
            # Build system prompt
            system_prompt = """You are a helpful assistant. Provide concise, accurate responses.
For creative requests (poems, stories), be creative but keep responses brief.
For explanations, be clear and educational.
For analysis, be thorough but focused."""

            # Call Claude API
            message = self.client.messages.create(
                model=self.model,
                max_tokens=500,
                system=system_prompt,
                messages=[
                    {"role": "user", "content": query}
                ]
            )

            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Extract response
            response_text = message.content[0].text
            input_tokens = message.usage.input_tokens
            output_tokens = message.usage.output_tokens

            # Calculate cost
            pricing = self.PRICING.get(self.model, self.PRICING["claude-3-5-haiku-20241022"])
            cost = (
                (input_tokens / 1_000_000) * pricing["input"] +
                (output_tokens / 1_000_000) * pricing["output"]
            )

            return LLMResult(
                success=True,
                response=response_text,
                model=self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                latency_ms=round(elapsed_ms, 2),
                cost=round(cost, 6)
            )

        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return LLMResult(
                success=False,
                response=f"LLM Error: {str(e)}",
                model=self.model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=round(elapsed_ms, 2),
                cost=0
            )


# Singleton instance
_llm_handler = None


def get_llm_handler() -> LLMHandler:
    """Get or create LLM handler instance"""
    global _llm_handler
    if _llm_handler is None:
        _llm_handler = LLMHandler()
    return _llm_handler


def handle_with_llm(query: str) -> LLMResult:
    """Convenience function to handle a query with LLM"""
    return get_llm_handler().handle(query)


# Test
if __name__ == "__main__":
    handler = LLMHandler()

    if not handler.is_available:
        print("LLM not available. Set ANTHROPIC_API_KEY to test.")
        print("Example: export ANTHROPIC_API_KEY='your-key-here'")
    else:
        test_queries = [
            "Write a haiku about debugging code",
            "Explain quantum entanglement in one paragraph",
            "Why do birds migrate south for winter?",
        ]

        for query in test_queries:
            print(f"\nQuery: {query}")
            result = handler.handle(query)
            print(f"Response: {result.response[:200]}...")
            print(f"Latency: {result.latency_ms}ms")
            print(f"Cost: ${result.cost}")
            print(f"Tokens: {result.input_tokens} in, {result.output_tokens} out")
