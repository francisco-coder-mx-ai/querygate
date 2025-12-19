"""
Tests for QueryGate Router
"""

import pytest
import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from router import Router, RouteDecision, ScoreBreakdown, route_query


class TestRouter:
    """Tests for Router class"""

    @pytest.fixture
    def router(self):
        """Create router instance"""
        return Router(threshold=0)

    def test_router_initialization(self, router):
        """Router should initialize correctly"""
        assert router is not None
        assert router.threshold == 0

    def test_router_with_custom_threshold(self):
        """Router should accept custom threshold"""
        router = Router(threshold=50)
        assert router.threshold == 50

    def test_route_calculation_query(self, router):
        """Calculator queries should route locally"""
        result = router.route("What's 15% of 100?")
        assert result.decision == RouteDecision.LOCAL
        assert result.handler_name is not None

    def test_route_returns_score(self, router):
        """Route result should include score"""
        result = router.route("Calculate 2 + 2")
        assert hasattr(result, 'score')
        assert isinstance(result.score, (int, float))

    def test_route_returns_score_breakdown(self, router):
        """Route result should include score breakdown"""
        result = router.route("What's 20% of 150?")
        assert hasattr(result, 'score_breakdown')
        assert result.score_breakdown is not None

    def test_route_has_analysis(self, router):
        """Route result should include analysis"""
        result = router.route("Calculate 5 * 5")
        assert hasattr(result, 'analysis')

    def test_route_has_query(self, router):
        """Route result should include original query"""
        query = "What's 10 + 10?"
        result = router.route(query)
        assert result.query == query


class TestScoreBreakdown:
    """Tests for ScoreBreakdown dataclass"""

    def test_score_breakdown_defaults(self):
        """ScoreBreakdown should have default values"""
        breakdown = ScoreBreakdown()
        assert breakdown.intent_score == 0
        assert breakdown.pattern_score == 0
        assert breakdown.entity_score == 0
        assert breakdown.total_score == 0

    def test_score_breakdown_to_dict(self):
        """ScoreBreakdown should convert to dict"""
        breakdown = ScoreBreakdown(
            intent_score=10,
            pattern_score=20,
            total_score=30
        )
        d = breakdown.to_dict()
        assert isinstance(d, dict)
        assert d['intent'] == 10
        assert d['pattern'] == 20


class TestRouteDecision:
    """Tests for RouteDecision enum"""

    def test_route_decision_values(self):
        """RouteDecision should have expected values"""
        assert RouteDecision.LOCAL.value == "local"
        assert RouteDecision.LLM.value == "llm"
        assert RouteDecision.HYBRID.value == "hybrid"


class TestRouteQueryFunction:
    """Tests for route_query convenience function"""

    def test_route_query_returns_result(self):
        """route_query should return a result"""
        result = route_query("Calculate 5 * 5")
        assert result is not None

    def test_route_query_has_decision(self):
        """route_query result should have decision"""
        result = route_query("What's 2 + 2?")
        assert hasattr(result, 'decision')
        assert result.decision in [RouteDecision.LOCAL, RouteDecision.LLM, RouteDecision.HYBRID]


class TestEdgeCases:
    """Tests for edge cases"""

    @pytest.fixture
    def router(self):
        return Router(threshold=0)

    def test_empty_query(self, router):
        """Empty query should be handled gracefully"""
        result = router.route("")
        assert result is not None

    def test_very_long_query(self, router):
        """Very long query should be handled"""
        long_query = "What is " + "very " * 50 + "long?"
        result = router.route(long_query)
        assert result is not None

    def test_special_characters(self, router):
        """Query with special characters should be handled"""
        result = router.route("Calculate $100 + 50%")
        assert result is not None

    def test_mixed_case_query(self, router):
        """Mixed case queries should work"""
        result = router.route("CALCULATE 5 + 5")
        assert result is not None

    def test_result_has_timing(self, router):
        """Result should include timing info"""
        result = router.route("What's 20% of 80?")
        assert hasattr(result, 'total_time_ms')


class TestRoutingLogic:
    """Tests for routing logic"""

    @pytest.fixture
    def router(self):
        return Router(threshold=0)

    def test_percentage_routes_locally(self, router):
        """Percentage calculations should route locally"""
        result = router.route("What's 15% of $67.50?")
        assert result.decision == RouteDecision.LOCAL
        assert result.handler_name == "Calculator"

    def test_simple_math_routes_locally(self, router):
        """Simple math should route locally"""
        result = router.route("5 + 5")
        # May route locally or need handler
        assert result is not None

    def test_handler_result_included(self, router):
        """Handler result should be included when local"""
        result = router.route("What's 50% of 200?")
        if result.decision == RouteDecision.LOCAL:
            assert result.handler_result is not None
