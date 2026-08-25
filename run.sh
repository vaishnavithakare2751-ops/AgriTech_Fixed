#!/bin/bash
echo "============================================"
echo "  AgriTech - Smart Farming Platform"
echo "  Starting with Real ML Disease Detection"
echo "============================================"
echo ""
echo "[1/2] Installing dependencies..."
pip install -r requirements.txt
echo ""
echo "[2/2] Starting Flask server..."
echo "   Website: http://localhost:5000"
echo "   Disease Detection: http://localhost:5000/disease-detection"
echo "   (Uses leaf_model.keras for real AI predictions)"
echo ""
python app.py
