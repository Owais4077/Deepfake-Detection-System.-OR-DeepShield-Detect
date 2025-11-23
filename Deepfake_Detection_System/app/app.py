from flask import Flask, request, render_template, redirect, url_for
import os
import sys
# Add the parent directory to the path to import the detector module
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import detector

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])

@app.route('/', methods=['GET', 'POST'])
def upload_file():
    if request.method == 'POST':
        if 'file' not in request.files:
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            return redirect(request.url)
        if file:
            filename = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filename)
            
            # Run the deepfake detection
            result = detector.detect_deepfake(filename)
            
            # Clean up the uploaded file
            os.remove(filename)

            return render_template('index.html', result=result)
    return render_template('index.html', result=None)

if __name__ == '__main__':
    app.run(debug=True)
