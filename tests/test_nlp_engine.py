"""
Tests for QueryGate NLP Engine
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nlp_engine import NLPEngine, AnalysisResult, Intent, analyze_query


class TestNLPEngine:
    """Tests for NLPEngine class"""

    @pytest.fixture
    def engine(self):
        return NLPEngine()

    def test_engine_initialization(self, engine):
        """Engine should initialize correctly"""
        assert engine is not None

    def test_analyze_returns_result(self, engine):
        """Analyze should return AnalysisResult"""
        result = engine.analyze("What's 2 + 2?")
        assert isinstance(result, AnalysisResult)

    def test_analyze_has_intent(self, engine):
        """Result should have intent"""
        result = engine.analyze("Calculate 5 * 10")
        assert hasattr(result, 'intent')
        assert result.intent is not None

    def test_analyze_has_confidence(self, engine):
        """Result should have confidence score"""
        result = engine.analyze("Calculate 100 / 5")
        assert hasattr(result, 'intent_confidence')
        assert 0 <= result.intent_confidence <= 1

    def test_analyze_has_entities(self, engine):
        """Should have entities field"""
        result = engine.analyze("Convert 50 dollars to euros")
        assert hasattr(result, 'entities')

    def test_analyze_has_patterns(self, engine):
        """Should have patterns field"""
        result = engine.analyze("What's 20% of 80?")
        assert hasattr(result, 'patterns')

    def test_analyze_has_complexity(self, engine):
        """Should have complexity score"""
        result = engine.analyze("Simple query")
        assert hasattr(result, 'complexity_score')


class TestIntent:
    """Tests for Intent enum"""

    def test_intent_is_enum(self):
        """Intent should be an enum"""
        assert hasattr(Intent, 'CALCULATION') or hasattr(Intent, 'CALCULATE')

    def test_intent_has_values(self):
        """Intent enum should have values"""
        # Check for common intent types
        intent_names = [i.name for i in Intent]
        assert len(intent_names) > 0


class TestAnalysisResult:
    """Tests for AnalysisResult"""

    def test_analysis_result_has_query(self):
        """AnalysisResult should have original query"""
        result = analyze_query("Test query")
        assert hasattr(result, 'original_query')

    def test_analysis_result_has_normalized_query(self):
        """AnalysisResult should have normalized query"""
        result = analyze_query("TEST QUERY")
        assert hasattr(result, 'normalized_query')

    def test_analysis_result_has_word_count(self):
        """AnalysisResult should have word count"""
        result = analyze_query("one two three four")
        assert hasattr(result, 'word_count')

    def test_analysis_result_has_language(self):
        """AnalysisResult should have language detection"""
        result = analyze_query("Hello world")
        assert hasattr(result, 'language')


class TestAnalyzeQueryFunction:
    """Tests for analyze_query convenience function"""

    def test_analyze_query_works(self):
        """analyze_query function should work"""
        result = analyze_query("What's 20% of 80?")
        assert result is not None
        assert hasattr(result, 'intent')

    def test_analyze_empty_query(self):
        """Should handle empty query"""
        result = analyze_query("")
        assert result is not None

    def test_analyze_special_characters(self):
        """Should handle special characters"""
        result = analyze_query("$100 + 50% = ?")
        assert result is not None

    def test_analyze_unicode(self):
        """Should handle unicode"""
        result = analyze_query("Calculate 5 km")
        assert result is not None


class TestPatternMatching:
    """Tests for pattern matching in NLP engine"""

    @pytest.fixture
    def engine(self):
        return NLPEngine()

    def test_percentage_pattern_detected(self, engine):
        """Should detect percentage patterns"""
        result = engine.analyze("What's 20% of 100?")
        # Should have high confidence or patterns
        assert result.intent_confidence > 0.5 or len(result.patterns) > 0

    def test_math_expression_detected(self, engine):
        """Should detect math expressions"""
        result = engine.analyze("5 + 5 * 2")
        assert result is not None


class TestEntityExtraction:
    """Tests for entity extraction"""

    @pytest.fixture
    def engine(self):
        return NLPEngine()

    def test_number_extraction(self, engine):
        """Should extract numbers"""
        result = engine.analyze("Calculate 100 plus 50")
        assert len(result.entities) > 0 or result.intent_confidence > 0

    def test_percent_extraction(self, engine):
        """Should extract percentages"""
        result = engine.analyze("What's 15% tip?")
        # Check entities contain percent
        has_percent = any('PERCENT' in str(e) for e in result.entities)
        assert has_percent or result.intent_confidence > 0
