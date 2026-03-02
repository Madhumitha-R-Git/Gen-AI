from flask import Flask, render_template, request, jsonify
import google.generativeai as genai
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# Configure Google Gemini
genai.configure(api_key=os.getenv('GEMINI_API_KEY'))
model = genai.GenerativeModel(
    model_name='gemini-flash-latest',
    system_instruction='You are a helpful assistant.'
)

# Active chat session (shared across requests; resets on /clear or server restart)
chat_session = model.start_chat(history=[])


def split_text(text, chunk_size=50_000, chunk_overlap=500):
    """Split text into overlapping chunks, breaking on natural boundaries."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break
        # Walk back to find a clean break point
        for sep in ['\n\n', '\n', '. ', ' ']:
            pos = text.rfind(sep, start, end)
            if pos != -1:
                end = pos + len(sep)
                break
        chunks.append(text[start:end])
        start = end - chunk_overlap
    return chunks


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')

    if not user_message:
        return jsonify({'error': 'No message provided'}), 400

    try:
        response = chat_session.send_message(user_message)
        return jsonify({'response': response.text, 'success': True})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

@app.route('/clear', methods=['POST'])
def clear_history():
    global chat_session
    chat_session = model.start_chat(history=[])
    return jsonify({'success': True})

@app.route('/summarize')
def summarize_page():
    return render_template('summarize.html')

SAFE_TOKEN_LIMIT = 800_000  # Gemini Flash input limit (1M) with headroom

style_instructions = {
    'paragraph': 'Write a concise summary in 2-3 sentences.',
    'bullets':   'Write a summary as 3-5 bullet points covering the key points.',
    'one-liner': 'Write a single sentence summary.',
}

@app.route('/summarize/run', methods=['POST'])
def summarize():
    text = request.json.get('text', '').strip()
    style = request.json.get('style', 'paragraph')

    if not text:
        return jsonify({'error': 'No text provided'}), 400

    instruction = style_instructions.get(style, style_instructions['paragraph'])

    try:
        token_count = model.count_tokens(text).total_tokens

        if token_count <= SAFE_TOKEN_LIMIT:
            # Small enough — send the full text in one shot
            prompt = f"Summarize the following text. {instruction}\n\n{text}\n\nSummary:"
            summary = model.generate_content(prompt).text
        else:
            # Too large — manually chunk, summarize each, then combine (map-reduce)
            chunks = split_text(text, chunk_size=50_000, chunk_overlap=500)

            chunk_summaries = []
            for chunk in chunks:
                prompt = f"Write a concise summary of the following:\n\n{chunk}\n\nSummary:"
                chunk_summaries.append(model.generate_content(prompt).text)

            combined = '\n\n'.join(chunk_summaries)
            prompt = f"Summarize the following text. {instruction}\n\n{combined}\n\nSummary:"
            summary = model.generate_content(prompt).text

        return jsonify({'summary': summary, 'success': True, 'tokens': token_count})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)