from flask import Flask, render_template, request, jsonify
import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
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

# LangChain setup for summarization
lc_llm = ChatGoogleGenerativeAI(
    model='gemini-flash-latest',
    google_api_key=os.getenv('GEMINI_API_KEY')
)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=50_000,
    chunk_overlap=500,
    separators=['\n\n', '\n', '. ', ' ', '']
)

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
        docs = text_splitter.create_documents([text])

        if token_count <= SAFE_TOKEN_LIMIT:
            # stuff chain: single prompt over the full text
            prompt = PromptTemplate(
                input_variables=['text'],
                template=f"Summarize the following text. {instruction}\n\n{{text}}\n\nSummary:"
            )
            chain = load_summarize_chain(lc_llm, chain_type='stuff', prompt=prompt)
        else:
            # map_reduce: each chunk gets map_prompt, combined chunks get combine_prompt
            map_prompt = PromptTemplate(
                input_variables=['text'],
                template="Write a concise summary of the following:\n\n{text}\n\nSummary:"
            )
            combine_prompt = PromptTemplate(
                input_variables=['text'],
                template=f"Summarize the following text. {instruction}\n\n{{text}}\n\nSummary:"
            )
            chain = load_summarize_chain(
                lc_llm,
                chain_type='map_reduce',
                map_prompt=map_prompt,
                combine_prompt=combine_prompt
            )

        result = chain.invoke({'input_documents': docs})
        return jsonify({'summary': result['output_text'], 'success': True, 'tokens': token_count})
    except Exception as e:
        return jsonify({'error': str(e), 'success': False}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)