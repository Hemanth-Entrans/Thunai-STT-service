#!/bin/bash
# Setup script — no model downloads needed!
# The HuggingFace models are downloaded automatically on first run.
# This script just creates the directory structure.

set -e

echo "📁 Creating directory structure..."
mkdir -p models/hf_cache
mkdir -p uploads
mkdir -p logs

echo "✅ Directory structure ready."
echo ""
echo "To start the server:"
echo "  docker compose up --build"
echo ""
echo "Models will be downloaded automatically on first startup:"
echo "  - ai4bharat/indic-conformer-600m-multilingual (~2.4 GB)"
echo "  - ai4bharat/indictrans2-indic-en-dist-200M (~800 MB)"
echo ""
echo "First startup will take 5-10 minutes for model download."
echo "Subsequent starts will use cached models."