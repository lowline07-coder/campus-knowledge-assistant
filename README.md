# Campus Knowledge Assistant

1. Create a virtual environment (Python 3.10+):
   python -m venv venv
   venv\Scripts\activate        (Windows)
   source venv/bin/activate     (Mac/Linux)

2. Install dependencies:
   pip install -r requirements.txt

3. Open `.env` and put your Groq key (free at https://console.groq.com):
   GROQ_API_KEY=gsk_...

4. Run:
   streamlit run main.py

`information.pdf` is the default document. You can also upload another PDF from the sidebar.
