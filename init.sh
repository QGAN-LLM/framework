# Clone the repository
git clone https://github.com/QGAN-LLM/quantum.git
cd quantum

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Install local package
pip install -e .