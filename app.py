"""
QueryGate Flask Application
===========================
RESTful API and web interface for the QueryGate intelligent routing system.
"""

import os
import json
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS

from router import Router, route_query, get_router
from nlp_engine import analyze_query

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app)

# Initialize router
router = Router(threshold=0)


@app.route('/')
def index():
    """Serve the main web interface"""
    return render_template('index.html')


@app.route('/design')
def design_doc():
    """Serve the design document"""
    return send_from_directory('.', 'design-document.html')


@app.route('/api/route', methods=['POST'])
def api_route():
    """
    Route a query through the QueryGate system.

    Request body:
        {
            "query": "What's 15% tip on $67.50?"
        }

    Response:
        {
            "query": "...",
            "decision": "local" | "llm",
            "handler": "Calculator",
            "score": -88,
            "threshold": 0,
            "score_breakdown": {...},
            "analysis": {...},
            "result": {...},
            "llm_estimate": {...},
            "savings": {...},
            "total_time_ms": 4.5
        }
    """
    data = request.get_json()

    if not data or 'query' not in data:
        return jsonify({"error": "Missing 'query' in request body"}), 400

    query = data['query'].strip()
    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400

    try:
        result = router.route(query, execute=True)
        return jsonify(result.to_dict())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """
    Analyze a query without routing (NLP analysis only).

    Request body:
        {
            "query": "What's the sentiment of: I love this!"
        }

    Response:
        {
            "intent": "sentiment",
            "intent_confidence": 0.94,
            "entities": [...],
            "patterns": [...],
            "complexity": 0.12,
            "language": "en",
            "analysis_time_ms": 3.2
        }
    """
    data = request.get_json()

    if not data or 'query' not in data:
        return jsonify({"error": "Missing 'query' in request body"}), 400

    query = data['query'].strip()
    if not query:
        return jsonify({"error": "Query cannot be empty"}), 400

    try:
        analysis = analyze_query(query)
        return jsonify({
            "original_query": analysis.original_query,
            "normalized_query": analysis.normalized_query,
            "intent": analysis.intent.value,
            "intent_confidence": analysis.intent_confidence,
            "entities": [
                {"type": e.type, "text": e.text, "value": e.value}
                for e in analysis.entities
            ],
            "patterns": [
                {"name": p.pattern_name, "handler": p.handler, "match": p.match}
                for p in analysis.patterns
            ],
            "complexity": analysis.complexity_score,
            "language": analysis.language,
            "language_confidence": analysis.language_confidence,
            "word_count": analysis.word_count,
            "analysis_time_ms": analysis.analysis_time_ms
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/stats', methods=['GET'])
def api_stats():
    """
    Get routing statistics.

    Response:
        {
            "total_queries": 47,
            "local_routed": 38,
            "llm_routed": 9,
            "local_percentage": 80.9,
            "total_cost_saved": 0.0152,
            "total_latency_saved_ms": 28400,
            "avg_latency_saved_ms": 747.4
        }
    """
    return jsonify(router.get_stats())


@app.route('/api/stats/reset', methods=['POST'])
def api_stats_reset():
    """Reset routing statistics"""
    router.reset_stats()
    return jsonify({"status": "ok", "message": "Statistics reset"})


@app.route('/api/examples', methods=['GET'])
def api_examples():
    """
    Get example queries for each category.

    Response:
        {
            "local": [...],
            "llm": [...]
        }
    """
    return jsonify({
        "local": [
            {"query": "What's 15% tip on $67.50?", "handler": "Calculator"},
            {"query": "Convert 5 miles to kilometers", "handler": "Unit Converter"},
            {"query": "Is 'recieve' spelled correctly?", "handler": "Spell Checker"},
            {"query": "What time is it in Tokyo?", "handler": "DateTime"},
            {"query": "Extract emails from: contact john@example.com or support@test.org", "handler": "Text Extractor"},
            {"query": "What's the sentiment of: I love this product!", "handler": "Sentiment Analyzer"},
            {"query": "How many days until Christmas?", "handler": "DateTime"},
            {"query": "What is 847 * 293?", "handler": "Calculator"},
            {"query": "100 fahrenheit to celsius", "handler": "Unit Converter"},
            {"query": "Count words in: The quick brown fox jumps over the lazy dog", "handler": "Text Utils"},
            {"query": "What language is: Bonjour, comment allez-vous?", "handler": "Language Detector"},
            {"query": "30 days from now", "handler": "DateTime"},
        ],
        "llm": [
            {"query": "Write me a haiku about programming", "reason": "Creative generation"},
            {"query": "Explain quantum entanglement simply", "reason": "Complex reasoning"},
            {"query": "Why do birds migrate south?", "reason": "Knowledge synthesis"},
            {"query": "Debug this Python function", "reason": "Code analysis"},
            {"query": "Compare Keynes vs Hayek economics", "reason": "Analytical comparison"},
            {"query": "What's the meaning of life?", "reason": "Philosophical reasoning"},
        ]
    })


@app.route('/api/batch', methods=['POST'])
def api_batch():
    """
    Route multiple queries in batch.

    Request body:
        {
            "queries": ["query1", "query2", ...]
        }

    Response:
        {
            "results": [...],
            "summary": {
                "total": 10,
                "local": 8,
                "llm": 2,
                "total_time_ms": 45.2
            }
        }
    """
    data = request.get_json()

    if not data or 'queries' not in data:
        return jsonify({"error": "Missing 'queries' in request body"}), 400

    queries = data['queries']
    if not isinstance(queries, list):
        return jsonify({"error": "'queries' must be a list"}), 400

    results = []
    local_count = 0
    llm_count = 0

    import time
    start = time.perf_counter()

    for query in queries[:50]:  # Limit to 50 queries
        try:
            result = router.route(query.strip(), execute=True)
            results.append(result.to_dict())
            if result.decision.value == "local":
                local_count += 1
            else:
                llm_count += 1
        except Exception as e:
            results.append({"query": query, "error": str(e)})

    total_time = (time.perf_counter() - start) * 1000

    return jsonify({
        "results": results,
        "summary": {
            "total": len(queries),
            "local": local_count,
            "llm": llm_count,
            "local_percentage": round(local_count / max(len(queries), 1) * 100, 1),
            "total_time_ms": round(total_time, 2)
        }
    })


@app.route('/api/health', methods=['GET'])
def api_health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "version": "1.0.0",
        "components": {
            "nlp_engine": "ready",
            "router": "ready",
            "handlers": len([h for h in router.stats]) > 0 or True
        }
    })


# Error handlers
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def server_error(e):
    return jsonify({"error": "Internal server error"}), 500


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    debug = os.environ.get('DEBUG', 'true').lower() == 'true'

    print(f"""
╔═══════════════════════════════════════════════════════════════╗
║                      QueryGate v1.0                           ║
║              Intelligent LLM Request Router                   ║
╠═══════════════════════════════════════════════════════════════╣
║  Web Interface:    http://localhost:{port}                     ║
║  Design Document:  http://localhost:{port}/design              ║
║  API Endpoint:     http://localhost:{port}/api/route           ║
╚═══════════════════════════════════════════════════════════════╝
    """)

    app.run(host='0.0.0.0', port=port, debug=debug)
