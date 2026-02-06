import matplotlib
matplotlib.use("Agg")

from flask import Flask, render_template, request
import os
from analysis import analyze_files

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs("static", exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "acc_file" not in request.files or "gyro_file" not in request.files:
        return "ファイルが選択されていません", 400

    acc_file = request.files["acc_file"]
    gyro_file = request.files["gyro_file"]

    acc_path = os.path.join(UPLOAD_FOLDER, acc_file.filename)
    gyro_path = os.path.join(UPLOAD_FOLDER, gyro_file.filename)

    acc_file.save(acc_path)
    gyro_file.save(gyro_path)

    result = analyze_files(acc_path, gyro_path)

    return render_template("result.html", result=result)


if __name__ == "__main__":
    app.run(debug=True, port=5001)
