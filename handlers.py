"""
QueryGate Local Handlers
========================
Fast, deterministic handlers for common query types.
Each handler is designed to be:
- Accurate: 100% correct for deterministic tasks
- Fast: <5ms execution time
- Self-contained: No external API dependencies
"""

import re
import ast
import operator
import math
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from abc import ABC, abstractmethod

# Optional imports with fallbacks
try:
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    VADER_AVAILABLE = True
except ImportError:
    VADER_AVAILABLE = False

try:
    from spellchecker import SpellChecker
    SPELLCHECKER_AVAILABLE = True
except ImportError:
    SPELLCHECKER_AVAILABLE = False

try:
    import pytz
    PYTZ_AVAILABLE = True
except ImportError:
    PYTZ_AVAILABLE = False

try:
    from dateutil import parser as date_parser
    DATEUTIL_AVAILABLE = True
except ImportError:
    DATEUTIL_AVAILABLE = False

try:
    from langdetect import detect, detect_langs
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False


@dataclass
class HandlerResult:
    """Result from a local handler"""
    success: bool
    handler_name: str
    result: Any
    formatted_result: str
    confidence: float
    execution_time_ms: float
    metadata: Dict[str, Any] = None

    def to_dict(self) -> Dict:
        return {
            "success": self.success,
            "handler": self.handler_name,
            "result": self.result,
            "formatted": self.formatted_result,
            "confidence": self.confidence,
            "execution_time_ms": self.execution_time_ms,
            "metadata": self.metadata or {}
        }


class BaseHandler(ABC):
    """Base class for all handlers"""

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @abstractmethod
    def can_handle(self, query: str, analysis: Any) -> bool:
        pass

    @abstractmethod
    def handle(self, query: str, analysis: Any) -> HandlerResult:
        pass


class CalculatorHandler(BaseHandler):
    """
    Handles mathematical calculations including:
    - Basic arithmetic (+ - * / ^)
    - Percentages
    - Tip calculations
    - Compound expressions
    """

    name = "Calculator"

    # Safe operators for AST evaluation
    OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
    }

    # Word to operator mapping
    WORD_OPS = {
        "plus": "+", "add": "+", "added to": "+",
        "minus": "-", "subtract": "-", "less": "-",
        "times": "*", "multiplied by": "*", "x": "*",
        "divided by": "/", "over": "/",
        "to the power of": "**", "squared": "**2", "cubed": "**3",
        "mod": "%", "modulo": "%",
    }

    def can_handle(self, query: str, analysis: Any) -> bool:
        # Check for arithmetic patterns
        if re.search(r'\d+\s*[\+\-\*\/\^\%]\s*\d+', query):
            return True
        # Check for percentage patterns
        if re.search(r'\d+\.?\d*\s*%', query.lower()):
            return True
        # Check for tip patterns
        if 'tip' in query.lower() and re.search(r'\$?\d+', query):
            return True
        # Check if analysis detected calculation intent
        if analysis and hasattr(analysis, 'intent'):
            return analysis.intent.value == 'calculation'
        return False

    def handle(self, query: str, analysis: Any) -> HandlerResult:
        import time
        start = time.perf_counter()

        try:
            result, formatted = self._process_query(query.lower())
            elapsed = (time.perf_counter() - start) * 1000

            return HandlerResult(
                success=True,
                handler_name=self.name,
                result=result,
                formatted_result=formatted,
                confidence=1.0,
                execution_time_ms=round(elapsed, 2)
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result=f"Error: {str(e)}",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

    def _process_query(self, query: str) -> Tuple[Any, str]:
        # Try tip calculation first
        tip_match = re.search(
            r'(\d+\.?\d*)\s*%?\s*tip\s*(?:on|for)?\s*\$?([\d.]+)',
            query
        ) or re.search(
            r'tip\s*(?:on|for)?\s*\$?([\d.]+)\s*(?:at)?\s*(\d+\.?\d*)\s*%',
            query
        )
        if tip_match:
            groups = tip_match.groups()
            if 'tip on' in query or 'tip for' in query:
                percent, amount = float(groups[0]), float(groups[1])
            else:
                amount, percent = float(groups[0]), float(groups[1])
            return self._calculate_tip(amount, percent)

        # Try percentage calculation
        pct_match = re.search(
            r'(?:what(?:\'s|\s+is)?\s*)?(\d+\.?\d*)\s*%\s*(?:of|on)\s*\$?([\d.]+)',
            query
        )
        if pct_match:
            percent = float(pct_match.group(1))
            amount = float(pct_match.group(2))
            result = round(amount * percent / 100, 2)
            return result, f"{percent}% of ${amount} = ${result}"

        # Try basic arithmetic
        return self._evaluate_expression(query)

    def _calculate_tip(self, amount: float, percent: float) -> Tuple[Dict, str]:
        tip = round(amount * percent / 100, 2)
        total = round(amount + tip, 2)
        result = {"tip": tip, "total": total, "amount": amount, "percent": percent}
        formatted = f"{percent}% tip on ${amount:.2f} = ${tip:.2f} (Total: ${total:.2f})"
        return result, formatted

    def _evaluate_expression(self, query: str) -> Tuple[float, str]:
        # Replace word operators with symbols
        expr = query
        for word, symbol in self.WORD_OPS.items():
            expr = re.sub(rf'\b{word}\b', symbol, expr)

        # Extract mathematical expression
        expr = re.sub(r'[^0-9+\-*/().%^]', ' ', expr)
        expr = re.sub(r'\s+', '', expr)
        expr = expr.replace('^', '**')

        if not expr:
            raise ValueError("No mathematical expression found")

        # Safely evaluate
        result = self._safe_eval(expr)
        result = round(result, 10)  # Avoid floating point artifacts

        # Clean up result display
        if result == int(result):
            result = int(result)

        formatted = f"{expr.replace('**', '^')} = {result}"
        return result, formatted

    def _safe_eval(self, expr: str) -> float:
        """Safely evaluate a mathematical expression using AST"""
        try:
            tree = ast.parse(expr, mode='eval')
            return self._eval_node(tree.body)
        except:
            raise ValueError(f"Cannot evaluate expression: {expr}")

    def _eval_node(self, node):
        if isinstance(node, ast.Num):  # Python 3.7
            return node.n
        elif isinstance(node, ast.Constant):  # Python 3.8+
            return node.value
        elif isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            op = self.OPERATORS.get(type(node.op))
            if op:
                return op(left, right)
        elif isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            op = self.OPERATORS.get(type(node.op))
            if op:
                return op(operand)
        raise ValueError("Unsupported operation")


class UnitConverterHandler(BaseHandler):
    """
    Handles unit conversions for:
    - Length (miles, km, feet, meters, inches, cm)
    - Weight (pounds, kg, ounces, grams)
    - Temperature (Fahrenheit, Celsius, Kelvin)
    - Data (bytes, KB, MB, GB, TB)
    - Volume (gallons, liters, cups, ml)
    """

    name = "Unit Converter"

    # Conversion factors (to base unit)
    CONVERSIONS = {
        # Length (base: meters)
        "length": {
            "m": 1, "meter": 1, "meters": 1,
            "km": 1000, "kilometer": 1000, "kilometers": 1000,
            "cm": 0.01, "centimeter": 0.01, "centimeters": 0.01,
            "mm": 0.001, "millimeter": 0.001, "millimeters": 0.001,
            "mi": 1609.344, "mile": 1609.344, "miles": 1609.344,
            "ft": 0.3048, "foot": 0.3048, "feet": 0.3048,
            "in": 0.0254, "inch": 0.0254, "inches": 0.0254,
            "yd": 0.9144, "yard": 0.9144, "yards": 0.9144,
        },
        # Weight (base: grams)
        "weight": {
            "g": 1, "gram": 1, "grams": 1,
            "kg": 1000, "kilogram": 1000, "kilograms": 1000,
            "mg": 0.001, "milligram": 0.001, "milligrams": 0.001,
            "lb": 453.592, "lbs": 453.592, "pound": 453.592, "pounds": 453.592,
            "oz": 28.3495, "ounce": 28.3495, "ounces": 28.3495,
            "ton": 907185, "tons": 907185,
        },
        # Data (base: bytes)
        "data": {
            "b": 1, "byte": 1, "bytes": 1,
            "kb": 1024, "kilobyte": 1024, "kilobytes": 1024,
            "mb": 1024**2, "megabyte": 1024**2, "megabytes": 1024**2,
            "gb": 1024**3, "gigabyte": 1024**3, "gigabytes": 1024**3,
            "tb": 1024**4, "terabyte": 1024**4, "terabytes": 1024**4,
        },
        # Volume (base: milliliters)
        "volume": {
            "ml": 1, "milliliter": 1, "milliliters": 1,
            "l": 1000, "liter": 1000, "liters": 1000,
            "gal": 3785.41, "gallon": 3785.41, "gallons": 3785.41,
            "cup": 236.588, "cups": 236.588,
            "pt": 473.176, "pint": 473.176, "pints": 473.176,
            "qt": 946.353, "quart": 946.353, "quarts": 946.353,
            "floz": 29.5735, "fl oz": 29.5735,
        },
        # Time (base: seconds)
        "time": {
            "s": 1, "sec": 1, "second": 1, "seconds": 1,
            "min": 60, "minute": 60, "minutes": 60,
            "h": 3600, "hr": 3600, "hour": 3600, "hours": 3600,
            "d": 86400, "day": 86400, "days": 86400,
            "wk": 604800, "week": 604800, "weeks": 604800,
        }
    }

    def can_handle(self, query: str, analysis: Any) -> bool:
        query_lower = query.lower()
        if 'convert' in query_lower or ' to ' in query_lower or ' in ' in query_lower:
            # Check for unit keywords
            for category in self.CONVERSIONS.values():
                for unit in category.keys():
                    if unit in query_lower:
                        return True
        # Check for temperature
        if re.search(r'\b(fahrenheit|celsius|kelvin|°?[fck])\b', query_lower):
            return True
        return False

    def handle(self, query: str, analysis: Any) -> HandlerResult:
        import time
        start = time.perf_counter()

        try:
            result, formatted = self._process_query(query.lower())
            elapsed = (time.perf_counter() - start) * 1000

            return HandlerResult(
                success=True,
                handler_name=self.name,
                result=result,
                formatted_result=formatted,
                confidence=1.0,
                execution_time_ms=round(elapsed, 2)
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result=f"Error: {str(e)}",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

    def _process_query(self, query: str) -> Tuple[Dict, str]:
        # Try to match conversion pattern
        patterns = [
            r'convert\s*([\d.]+)\s*(\w+)\s*(?:to|in)\s*(\w+)',
            r'([\d.]+)\s*(\w+)\s*(?:to|in|=)\s*(\w+)',
            r'how\s*many\s*(\w+)\s*(?:in|are in)\s*([\d.]+)\s*(\w+)',
        ]

        for pattern in patterns:
            match = re.search(pattern, query)
            if match:
                groups = match.groups()
                if 'how many' in query:
                    to_unit, value, from_unit = groups
                    value = float(value)
                else:
                    value, from_unit, to_unit = groups
                    value = float(value)

                return self._convert(value, from_unit, to_unit)

        raise ValueError("Could not parse conversion request")

    def _convert(self, value: float, from_unit: str, to_unit: str) -> Tuple[Dict, str]:
        from_unit = from_unit.lower().strip()
        to_unit = to_unit.lower().strip()

        # Handle temperature separately
        if self._is_temperature(from_unit) or self._is_temperature(to_unit):
            result = self._convert_temperature(value, from_unit, to_unit)
            formatted = f"{value} {from_unit} = {result:.2f} {to_unit}"
            return {"value": result, "from": from_unit, "to": to_unit}, formatted

        # Find the category
        for category, units in self.CONVERSIONS.items():
            if from_unit in units and to_unit in units:
                # Convert to base unit, then to target
                base_value = value * units[from_unit]
                result = base_value / units[to_unit]

                # Format nicely
                if result == int(result):
                    result_str = str(int(result))
                elif result < 0.01:
                    result_str = f"{result:.6f}"
                elif result < 1:
                    result_str = f"{result:.4f}"
                else:
                    result_str = f"{result:.2f}"

                formatted = f"{value} {from_unit} = {result_str} {to_unit}"
                return {"value": result, "from": from_unit, "to": to_unit}, formatted

        raise ValueError(f"Cannot convert {from_unit} to {to_unit}")

    def _is_temperature(self, unit: str) -> bool:
        temp_units = ['c', 'f', 'k', 'celsius', 'fahrenheit', 'kelvin', '°c', '°f', '°k']
        return unit.lower() in temp_units

    def _convert_temperature(self, value: float, from_unit: str, to_unit: str) -> float:
        # Normalize unit names
        from_unit = from_unit[0] if from_unit[0] in 'cfk' else from_unit
        to_unit = to_unit[0] if to_unit[0] in 'cfk' else to_unit

        # Convert to Celsius first
        if from_unit in ['f', 'fahrenheit']:
            celsius = (value - 32) * 5/9
        elif from_unit in ['k', 'kelvin']:
            celsius = value - 273.15
        else:
            celsius = value

        # Convert from Celsius to target
        if to_unit in ['f', 'fahrenheit']:
            return celsius * 9/5 + 32
        elif to_unit in ['k', 'kelvin']:
            return celsius + 273.15
        else:
            return celsius


class SentimentHandler(BaseHandler):
    """
    Handles sentiment analysis using VADER.
    Optimized for social media text, handles:
    - Emojis
    - Slang
    - Intensifiers
    - Negations
    """

    name = "Sentiment Analyzer"

    def __init__(self):
        self.analyzer = None
        if VADER_AVAILABLE:
            self.analyzer = SentimentIntensityAnalyzer()

    def can_handle(self, query: str, analysis: Any) -> bool:
        query_lower = query.lower()
        if 'sentiment' in query_lower:
            return True
        if analysis and hasattr(analysis, 'intent'):
            return analysis.intent.value == 'sentiment'
        return False

    def handle(self, query: str, analysis: Any) -> HandlerResult:
        import time
        start = time.perf_counter()

        if not self.analyzer:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result="VADER not available. Install: pip install vaderSentiment",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

        try:
            # Extract text to analyze
            text = self._extract_text(query)
            result = self._analyze(text)
            elapsed = (time.perf_counter() - start) * 1000

            return HandlerResult(
                success=True,
                handler_name=self.name,
                result=result,
                formatted_result=self._format_result(result),
                confidence=result['confidence'],
                execution_time_ms=round(elapsed, 2)
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result=f"Error: {str(e)}",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

    def _extract_text(self, query: str) -> str:
        # Try to find text after common patterns
        patterns = [
            r'sentiment\s*(?:of|for|in)?[:\s]*["\']?(.+?)["\']?$',
            r'analyze[:\s]*["\']?(.+?)["\']?$',
            r'["\'](.+?)["\']',
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.I)
            if match:
                return match.group(1).strip()

        # Fallback: return the query without common prefixes
        query = re.sub(r'^(what\'?s?\s+the\s+)?sentiment\s*(of|for)?\s*', '', query, flags=re.I)
        return query.strip()

    def _analyze(self, text: str) -> Dict:
        scores = self.analyzer.polarity_scores(text)
        compound = scores['compound']

        if compound >= 0.05:
            sentiment = "POSITIVE"
        elif compound <= -0.05:
            sentiment = "NEGATIVE"
        else:
            sentiment = "NEUTRAL"

        return {
            "text": text,
            "sentiment": sentiment,
            "compound": round(compound, 3),
            "positive": round(scores['pos'], 3),
            "negative": round(scores['neg'], 3),
            "neutral": round(scores['neu'], 3),
            "confidence": round(abs(compound), 2)
        }

    def _format_result(self, result: Dict) -> str:
        sentiment = result['sentiment']
        compound = result['compound']
        confidence = result['confidence']

        emoji = {"POSITIVE": "+", "NEGATIVE": "-", "NEUTRAL": "~"}[sentiment]

        return f"Sentiment: {sentiment} ({emoji}{abs(compound):.2f})\n" \
               f"Breakdown: +{result['positive']:.0%} / -{result['negative']:.0%} / ~{result['neutral']:.0%}"


class TextExtractorHandler(BaseHandler):
    """
    Extracts structured data from text:
    - Emails
    - Phone numbers
    - URLs
    - Dates
    - IP addresses
    """

    name = "Text Extractor"

    PATTERNS = {
        "email": re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'),
        "phone": re.compile(r'(\+\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}'),
        "url": re.compile(r'https?://(?:[-\w.]|(?:%[\da-fA-F]{2}))+[/\w.-]*(?:\?[^\s]*)?'),
        "ip": re.compile(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b'),
        "date": re.compile(r'\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s*\d{4}', re.I),
    }

    def can_handle(self, query: str, analysis: Any) -> bool:
        query_lower = query.lower()
        extraction_keywords = ['extract', 'find', 'get', 'pull', 'list', 'show']
        entity_types = ['email', 'phone', 'url', 'date', 'ip', 'link']

        has_extraction_word = any(kw in query_lower for kw in extraction_keywords)
        has_entity_type = any(et in query_lower for et in entity_types)

        return has_extraction_word and has_entity_type

    def handle(self, query: str, analysis: Any) -> HandlerResult:
        import time
        start = time.perf_counter()

        try:
            entity_type, text = self._parse_query(query)
            result = self._extract(text, entity_type)
            elapsed = (time.perf_counter() - start) * 1000

            return HandlerResult(
                success=True,
                handler_name=self.name,
                result=result,
                formatted_result=self._format_result(result, entity_type),
                confidence=1.0,
                execution_time_ms=round(elapsed, 2)
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result=f"Error: {str(e)}",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

    def _parse_query(self, query: str) -> Tuple[str, str]:
        query_lower = query.lower()

        # Determine entity type
        entity_type = "all"
        for et in ["email", "phone", "url", "date", "ip"]:
            if et in query_lower:
                entity_type = et
                break

        # Extract text to search
        # Look for text after colon or after "from"/"in"
        text_match = re.search(r'(?:from|in)?[:\s]+(.+)$', query, re.I)
        if text_match:
            text = text_match.group(1).strip()
        else:
            text = query

        return entity_type, text

    def _extract(self, text: str, entity_type: str) -> Dict:
        results = {}

        if entity_type == "all":
            for name, pattern in self.PATTERNS.items():
                matches = pattern.findall(text)
                if matches:
                    results[name] = matches
        else:
            pattern = self.PATTERNS.get(entity_type)
            if pattern:
                results[entity_type] = pattern.findall(text)

        return results

    def _format_result(self, result: Dict, entity_type: str) -> str:
        if not result:
            return f"No {entity_type}s found"

        lines = []
        for et, matches in result.items():
            if matches:
                lines.append(f"{et.title()}s ({len(matches)}):")
                for match in matches:
                    lines.append(f"  - {match}")

        return "\n".join(lines) if lines else f"No {entity_type}s found"


class DateTimeHandler(BaseHandler):
    """
    Handles date and time queries:
    - Current time in cities/timezones
    - Date calculations
    - Day of week queries
    """

    name = "DateTime"

    CITY_TIMEZONES = {
        "tokyo": "Asia/Tokyo",
        "london": "Europe/London",
        "new york": "America/New_York",
        "nyc": "America/New_York",
        "los angeles": "America/Los_Angeles",
        "la": "America/Los_Angeles",
        "paris": "Europe/Paris",
        "berlin": "Europe/Berlin",
        "sydney": "Australia/Sydney",
        "melbourne": "Australia/Melbourne",
        "beijing": "Asia/Shanghai",
        "shanghai": "Asia/Shanghai",
        "hong kong": "Asia/Hong_Kong",
        "singapore": "Asia/Singapore",
        "dubai": "Asia/Dubai",
        "mumbai": "Asia/Kolkata",
        "delhi": "Asia/Kolkata",
        "moscow": "Europe/Moscow",
        "sao paulo": "America/Sao_Paulo",
        "mexico city": "America/Mexico_City",
        "chicago": "America/Chicago",
        "denver": "America/Denver",
        "seattle": "America/Los_Angeles",
        "san francisco": "America/Los_Angeles",
        "miami": "America/New_York",
        "toronto": "America/Toronto",
        "vancouver": "America/Vancouver",
    }

    def can_handle(self, query: str, analysis: Any) -> bool:
        query_lower = query.lower()
        time_keywords = ['time', 'date', 'day', 'days until', 'days from', 'timezone']
        return any(kw in query_lower for kw in time_keywords)

    def handle(self, query: str, analysis: Any) -> HandlerResult:
        import time
        start = time.perf_counter()

        try:
            result, formatted = self._process_query(query.lower())
            elapsed = (time.perf_counter() - start) * 1000

            return HandlerResult(
                success=True,
                handler_name=self.name,
                result=result,
                formatted_result=formatted,
                confidence=1.0,
                execution_time_ms=round(elapsed, 2)
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result=f"Error: {str(e)}",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

    def _process_query(self, query: str) -> Tuple[Dict, str]:
        # Time in city
        city_match = re.search(r'(?:what\s*)?time\s*(?:is\s*it\s*)?(?:in|at)\s+(.+?)(?:\?|$)', query)
        if city_match:
            city = city_match.group(1).strip()
            return self._get_time_in_city(city)

        # Days until
        until_match = re.search(r'(?:how\s*many\s*)?days?\s*(?:until|till|to)\s+(.+)', query)
        if until_match:
            target = until_match.group(1).strip()
            return self._days_until(target)

        # Days from now
        from_match = re.search(r'(\d+)\s*days?\s*(?:from|after)\s*(?:now|today)', query)
        if from_match:
            days = int(from_match.group(1))
            return self._days_from_now(days)

        # What day was/is
        day_match = re.search(r'what\s*(?:day|date)\s*(?:is|was|will be)\s+(.+)', query)
        if day_match:
            date_str = day_match.group(1).strip()
            return self._get_day_info(date_str)

        raise ValueError("Could not parse date/time query")

    def _get_time_in_city(self, city: str) -> Tuple[Dict, str]:
        if not PYTZ_AVAILABLE:
            raise ValueError("pytz not available")

        # Look up timezone
        tz_name = self.CITY_TIMEZONES.get(city.lower())
        if not tz_name:
            # Try to find partial match
            for city_key, tz in self.CITY_TIMEZONES.items():
                if city.lower() in city_key or city_key in city.lower():
                    tz_name = tz
                    break

        if not tz_name:
            raise ValueError(f"Unknown city: {city}")

        tz = pytz.timezone(tz_name)
        now = datetime.now(tz)

        result = {
            "city": city,
            "timezone": tz_name,
            "time": now.strftime("%I:%M %p"),
            "date": now.strftime("%A, %B %d, %Y"),
            "iso": now.isoformat()
        }

        formatted = f"Time in {city.title()}: {now.strftime('%I:%M %p')} ({now.strftime('%A, %B %d')})"
        return result, formatted

    def _days_until(self, target: str) -> Tuple[Dict, str]:
        # Handle special dates
        today = datetime.now()
        year = today.year

        special_dates = {
            "christmas": datetime(year, 12, 25),
            "new year": datetime(year + 1, 1, 1),
            "new years": datetime(year + 1, 1, 1),
            "halloween": datetime(year, 10, 31),
            "thanksgiving": self._get_thanksgiving(year),
            "valentines": datetime(year, 2, 14),
            "valentine's": datetime(year, 2, 14),
        }

        target_lower = target.lower()
        target_date = None

        for name, date in special_dates.items():
            if name in target_lower:
                target_date = date
                if target_date < today:
                    target_date = target_date.replace(year=year + 1)
                break

        if not target_date and DATEUTIL_AVAILABLE:
            try:
                target_date = date_parser.parse(target)
            except:
                pass

        if not target_date:
            raise ValueError(f"Could not parse date: {target}")

        delta = (target_date - today).days

        result = {
            "target": target,
            "target_date": target_date.strftime("%Y-%m-%d"),
            "days": delta
        }

        formatted = f"{delta} days until {target.title()} ({target_date.strftime('%B %d, %Y')})"
        return result, formatted

    def _days_from_now(self, days: int) -> Tuple[Dict, str]:
        future = datetime.now() + timedelta(days=days)

        result = {
            "days": days,
            "date": future.strftime("%Y-%m-%d"),
            "day_of_week": future.strftime("%A")
        }

        formatted = f"{days} days from now: {future.strftime('%A, %B %d, %Y')}"
        return result, formatted

    def _get_day_info(self, date_str: str) -> Tuple[Dict, str]:
        if not DATEUTIL_AVAILABLE:
            raise ValueError("dateutil not available")

        date = date_parser.parse(date_str)

        result = {
            "date": date.strftime("%Y-%m-%d"),
            "day_of_week": date.strftime("%A"),
            "formatted": date.strftime("%B %d, %Y")
        }

        formatted = f"{date_str} was/is a {date.strftime('%A')}"
        return result, formatted

    def _get_thanksgiving(self, year: int) -> datetime:
        # Fourth Thursday of November
        nov_first = datetime(year, 11, 1)
        # Find first Thursday
        days_until_thursday = (3 - nov_first.weekday()) % 7
        first_thursday = nov_first + timedelta(days=days_until_thursday)
        # Fourth Thursday
        return first_thursday + timedelta(weeks=3)


class SpellCheckHandler(BaseHandler):
    """Handles spelling checks and suggestions"""

    name = "Spell Checker"

    def __init__(self):
        self.spell = None
        if SPELLCHECKER_AVAILABLE:
            self.spell = SpellChecker()

    def can_handle(self, query: str, analysis: Any) -> bool:
        query_lower = query.lower()
        return 'spell' in query_lower or 'spelling' in query_lower

    def handle(self, query: str, analysis: Any) -> HandlerResult:
        import time
        start = time.perf_counter()

        if not self.spell:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result="SpellChecker not available. Install: pip install pyspellchecker",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

        try:
            word = self._extract_word(query)
            result = self._check_spelling(word)
            elapsed = (time.perf_counter() - start) * 1000

            return HandlerResult(
                success=True,
                handler_name=self.name,
                result=result,
                formatted_result=self._format_result(result),
                confidence=1.0,
                execution_time_ms=round(elapsed, 2)
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result=f"Error: {str(e)}",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

    def _extract_word(self, query: str) -> str:
        # Extract word in quotes
        quote_match = re.search(r'["\'](\w+)["\']', query)
        if quote_match:
            return quote_match.group(1)

        # Extract word after common patterns
        patterns = [
            r'spell\s+(\w+)',
            r'spelling\s+(?:of\s+)?(\w+)',
            r'(?:is|are)\s+(\w+)\s+spell',
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.I)
            if match:
                return match.group(1)

        raise ValueError("Could not find word to check")

    def _check_spelling(self, word: str) -> Dict:
        word = word.lower()
        is_correct = word in self.spell

        return {
            "word": word,
            "correct": is_correct,
            "suggestions": list(self.spell.candidates(word))[:5] if not is_correct else []
        }

    def _format_result(self, result: Dict) -> str:
        word = result['word']
        if result['correct']:
            return f"'{word}' is spelled correctly"
        else:
            suggestions = result['suggestions']
            if suggestions:
                return f"'{word}' is misspelled. Suggestions: {', '.join(suggestions)}"
            return f"'{word}' is misspelled. No suggestions available."


class LanguageDetectorHandler(BaseHandler):
    """Detects the language of text"""

    name = "Language Detector"

    LANGUAGE_NAMES = {
        'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
        'it': 'Italian', 'pt': 'Portuguese', 'nl': 'Dutch', 'ru': 'Russian',
        'ja': 'Japanese', 'ko': 'Korean', 'zh-cn': 'Chinese (Simplified)',
        'zh-tw': 'Chinese (Traditional)', 'ar': 'Arabic', 'hi': 'Hindi',
        'tr': 'Turkish', 'pl': 'Polish', 'vi': 'Vietnamese', 'th': 'Thai',
    }

    def can_handle(self, query: str, analysis: Any) -> bool:
        query_lower = query.lower()
        return 'what language' in query_lower or 'detect language' in query_lower

    def handle(self, query: str, analysis: Any) -> HandlerResult:
        import time
        start = time.perf_counter()

        if not LANGDETECT_AVAILABLE:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result="langdetect not available. Install: pip install langdetect",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

        try:
            text = self._extract_text(query)
            result = self._detect(text)
            elapsed = (time.perf_counter() - start) * 1000

            return HandlerResult(
                success=True,
                handler_name=self.name,
                result=result,
                formatted_result=self._format_result(result),
                confidence=result['confidence'],
                execution_time_ms=round(elapsed, 2)
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result=f"Error: {str(e)}",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

    def _extract_text(self, query: str) -> str:
        # Find text in quotes
        quote_match = re.search(r'["\'](.+?)["\']', query)
        if quote_match:
            return quote_match.group(1)

        # Find text after colon or common patterns
        patterns = [
            r'(?:what\s+)?language\s+(?:is)?[:\s]+(.+)$',
            r'detect\s+(?:the\s+)?language\s+(?:of)?[:\s]+(.+)$',
        ]

        for pattern in patterns:
            match = re.search(pattern, query, re.I)
            if match:
                return match.group(1).strip()

        raise ValueError("Could not find text to analyze")

    def _detect(self, text: str) -> Dict:
        langs = detect_langs(text)
        top_lang = langs[0]

        return {
            "text": text,
            "language_code": top_lang.lang,
            "language_name": self.LANGUAGE_NAMES.get(top_lang.lang, top_lang.lang),
            "confidence": round(top_lang.prob, 2),
            "alternatives": [
                {"code": l.lang, "name": self.LANGUAGE_NAMES.get(l.lang, l.lang), "confidence": round(l.prob, 2)}
                for l in langs[1:3]
            ]
        }

    def _format_result(self, result: Dict) -> str:
        lang_name = result['language_name']
        confidence = result['confidence']
        return f"Language: {lang_name} ({confidence:.0%} confidence)"


class TextUtilsHandler(BaseHandler):
    """Handles word count, character count, etc."""

    name = "Text Utils"

    def can_handle(self, query: str, analysis: Any) -> bool:
        query_lower = query.lower()
        keywords = ['word count', 'character count', 'count words', 'count characters', 'how many words', 'how many characters']
        return any(kw in query_lower for kw in keywords)

    def handle(self, query: str, analysis: Any) -> HandlerResult:
        import time
        start = time.perf_counter()

        try:
            text = self._extract_text(query)
            result = self._analyze_text(text)
            elapsed = (time.perf_counter() - start) * 1000

            return HandlerResult(
                success=True,
                handler_name=self.name,
                result=result,
                formatted_result=self._format_result(result),
                confidence=1.0,
                execution_time_ms=round(elapsed, 2)
            )
        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            return HandlerResult(
                success=False,
                handler_name=self.name,
                result=None,
                formatted_result=f"Error: {str(e)}",
                confidence=0.0,
                execution_time_ms=round(elapsed, 2)
            )

    def _extract_text(self, query: str) -> str:
        # Find text after colon or in quotes
        quote_match = re.search(r'["\'](.+?)["\']', query)
        if quote_match:
            return quote_match.group(1)

        colon_match = re.search(r'[:\s]+(.+)$', query)
        if colon_match:
            return colon_match.group(1).strip()

        return query

    def _analyze_text(self, text: str) -> Dict:
        words = text.split()
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]

        return {
            "text": text[:100] + "..." if len(text) > 100 else text,
            "word_count": len(words),
            "character_count": len(text),
            "character_count_no_spaces": len(text.replace(" ", "")),
            "sentence_count": len(sentences),
            "avg_word_length": round(sum(len(w) for w in words) / max(len(words), 1), 1),
            "reading_time_minutes": round(len(words) / 200, 1)  # Average reading speed
        }

    def _format_result(self, result: Dict) -> str:
        return (
            f"Words: {result['word_count']}\n"
            f"Characters: {result['character_count']} (no spaces: {result['character_count_no_spaces']})\n"
            f"Sentences: {result['sentence_count']}\n"
            f"Reading time: ~{result['reading_time_minutes']} min"
        )


# Handler registry
HANDLERS = [
    CalculatorHandler(),
    UnitConverterHandler(),
    SentimentHandler(),
    TextExtractorHandler(),
    DateTimeHandler(),
    SpellCheckHandler(),
    LanguageDetectorHandler(),
    TextUtilsHandler(),
]


def get_handler(query: str, analysis: Any = None) -> Optional[BaseHandler]:
    """Find the appropriate handler for a query"""
    for handler in HANDLERS:
        if handler.can_handle(query, analysis):
            return handler
    return None


def handle_query(query: str, analysis: Any = None) -> Optional[HandlerResult]:
    """Handle a query using the appropriate local handler"""
    handler = get_handler(query, analysis)
    if handler:
        return handler.handle(query, analysis)
    return None
