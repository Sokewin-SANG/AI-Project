#!/bin/bash

# Helper script to run the Khmer transliteration system
# This automatically activates the virtual environment

cd "$(dirname "$0")"
source venv/bin/activate

# Run the command passed as arguments
python3 main.py "$@"
