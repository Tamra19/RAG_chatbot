# A 12-question benchmark mapped to our 3 sample documents
EVALUATION_DATA = [
    # Refund Policy Questions
    {"question": "How many days do I have to return an item?", "expected_source": "refund_policy.txt"},
    {"question": "Do I need to show my original receipt?", "expected_source": "refund_policy.txt"},
    {"question": "Can I get a refund on a downloaded digital game?", "expected_source": "refund_policy.txt"},
    {"question": "What condition must a returned physical item be in?", "expected_source": "refund_policy.txt"},
    
    # Shipping Policy Questions
    {"question": "How long does standard delivery take?", "expected_source": "shipping_policy.txt"},
    {"question": "How much does expedited shipping cost?", "expected_source": "shipping_policy.txt"},
    {"question": "Can you ship a package to my P.O. box?", "expected_source": "shipping_policy.txt"},
    {"question": "Who pays for international customs fees?", "expected_source": "shipping_policy.txt"},
    
    # Contact Info Questions
    {"question": "What is the customer support email address?", "expected_source": "contact_info.txt"},
    {"question": "What phone number should I call for help?", "expected_source": "contact_info.txt"},
    {"question": "Are you guys open on Saturday?", "expected_source": "contact_info.txt"},
    {"question": "How fast do you reply to emails?", "expected_source": "contact_info.txt"},
]
