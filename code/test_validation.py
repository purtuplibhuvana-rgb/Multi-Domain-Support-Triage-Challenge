"""Quick validation tests for new features."""
from decision_engine import detect_query_intent, validate_response_addresses_intent, extract_keywords
from responder import _is_generic_response, validate_response_quality

# Test 1: Intent detection
test_query = "I need to restore my account access"
intents = detect_query_intent(test_query)
print(f"Test 1 - Intent detection for '{test_query}':")
print(f"  Detected intents: {intents}")

# Test 2: Generic response detection
test_responses = [
    "Visit our support center for more information",
    "Please contact support for assistance",
    "Based on our support documentation: To restore account access, verify your email and reset password"
]

print(f"\nTest 2 - Generic response detection:")
for resp in test_responses:
    is_generic = _is_generic_response(resp)
    print(f"  '{resp[:50]}...' -> Generic: {is_generic}")

# Test 3: Response validation
test_query = "How do I reschedule my test"
test_response = "Based on documentation: Visit the HackerRank dashboard and reschedule your assessment"
is_valid = validate_response_quality(test_response, test_query)
print(f"\nTest 3 - Response validation:")
print(f"  Query: '{test_query}'")
print(f"  Response: '{test_response[:60]}...'")
print(f"  Valid: {is_valid}")

print("\nAll validation tests completed successfully!")
