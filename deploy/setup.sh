#!/bin/bash
# Run this script on a fresh Ubuntu 22.04 EC2 instance to set up the app.
# Usage: bash setup.sh
set -e

REPO="https://github.com/dafelis/data-extraction-platform.git"
APP_DIR="/home/ubuntu/data-extraction-platform"

echo "==> Updating system packages..."
sudo apt-get update -y && sudo apt-get upgrade -y

echo "==> Installing Python 3 and dependencies..."
sudo apt-get install -y python3 python3-venv python3-dev git

echo "==> Cloning repository..."
cd /home/ubuntu
git clone -b feature/aws-deployment "$REPO" data-extraction-platform
cd "$APP_DIR"

echo "==> Creating virtual environment and installing packages..."
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo "==> Creating required directories..."
mkdir -p screenshots

echo "==> Creating .env file (you must fill in your API keys)..."
cat > .env <<'EOF'
ANTHROPIC_API_KEY=your_anthropic_api_key_here
LLAMA_CLOUD_API_KEY=your_llama_cloud_api_key_here
EXA_API_KEY=your_exa_api_key_here
EOF

echo "==> Installing systemd services..."
sudo cp deploy/api.service /etc/systemd/system/pdf-extractor-api.service
sudo cp deploy/streamlit.service /etc/systemd/system/pdf-extractor-ui.service
sudo systemctl daemon-reload
sudo systemctl enable pdf-extractor-api pdf-extractor-ui

echo ""
echo "==> Setup complete!"
echo ""
echo "NEXT STEPS:"
echo "  1. Edit /home/ubuntu/data-extraction-platform/.env and add your API keys"
echo "  2. Run: sudo systemctl start pdf-extractor-api pdf-extractor-ui"
echo "  3. Check status: sudo systemctl status pdf-extractor-api pdf-extractor-ui"
echo ""
echo "  FastAPI backend: http://<your-ip>:8000"
echo "  Streamlit UI:    http://<your-ip>:8501"
