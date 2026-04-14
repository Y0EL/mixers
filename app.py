from flask import Flask, render_template, request, jsonify
from detector_logic import MixerDetector
import os

app = Flask(__name__)
detector = MixerDetector('mixer_lstm.pt')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.json
    tx_hash = data.get('hash')
    
    if not tx_hash:
        return jsonify({"error": "Hash transaksi tidak boleh kosong."}), 400
    
    # Run detection
    try:
        result = detector.predict(tx_hash)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Gagal menganalisis transaksi: {str(e)}"}), 500

if __name__ == '__main__':
    # Ensure templates folder exists (handled by write_to_file parent creation)
    app.run(debug=True, port=5000)
