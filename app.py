import os
import sys

# Ensure parent directory is in sys.path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Execute app/app.py
app_entry = os.path.join(BASE_DIR, 'app', 'app.py')
with open(app_entry, 'r', encoding='utf-8') as f:
    exec(f.read(), globals())
