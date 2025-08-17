import os
import shutil
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.secret_key = "your_secret_key_here"  # Change this in production

# Max file size 50 MB
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

# Temporary upload folder
app.config["UPLOAD_FOLDER"] = "uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Folder to store a copy of uploaded files for display
os.makedirs("static/uploads", exist_ok=True)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "wav", "mp3", "mp4"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# Handle large file error
@app.errorhandler(413)
def request_entity_too_large(error):
    return "File Too Large. Please upload under 50 MB.", 413

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload/image", methods=["GET", "POST"])
def upload_image():
    if request.method == "POST":
        if "file" not in request.files:
            flash("No file part.")
            return redirect(request.url)
        file = request.files["file"]
        if file.filename == "" or not allowed_file(file.filename):
            flash("Invalid image format.")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        # Copy to static/uploads for display
        static_path = os.path.join("static", "uploads", filename)
        shutil.copy(file_path, static_path)

        from image_detection import process_image
        result, overlay_path, confidence = process_image(file_path, threshold=0.6)

        return render_template(
            "result.html",
            file=filename,
            result=result,
            heatmap=overlay_path,
            confidence=confidence,
            original_media="image"
        )
    return render_template("upload_image.html")

@app.route("/upload/audio", methods=["GET", "POST"])
def upload_audio():
    if request.method == "POST":
        if "file" not in request.files:
            flash("No file uploaded.")
            return redirect(request.url)
        file = request.files["file"]
        if file.filename == "" or not allowed_file(file.filename):
            flash("Invalid audio format.")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        # Copy for display
        static_path = os.path.join("static", "uploads", filename)
        shutil.copy(file_path, static_path)

        from audio_detection import process_audio
        result, spectrogram_path = process_audio(file_path, threshold=0.6)

        return render_template(
            "result.html",
            file=filename,
            result=result,
            heatmap=spectrogram_path,
            confidence=None,  # Or store audio confidence if you have it
            original_media="audio"
        )
    return render_template("upload_audio.html")

@app.route("/upload/video", methods=["GET", "POST"])
def upload_video():
    if request.method == "POST":
        if "file" not in request.files or "num_frames" not in request.form:
            flash("Missing file or frame count.")
            return redirect(request.url)
        file = request.files["file"]
        num_frames = int(request.form["num_frames"] or 20)
        if file.filename == "" or not allowed_file(file.filename):
            flash("Invalid video format.")
            return redirect(request.url)

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        # Copy for display
        static_path = os.path.join("static", "uploads", filename)
        shutil.copy(file_path, static_path)

        from video_detection import process_video
        result, montage_path, confidence = process_video(file_path, num_frames=num_frames, threshold=0.6)

        return render_template(
            "result.html",
            file=filename,
            result=result,
            heatmap=montage_path,
            confidence=confidence,
            original_media="video"
        )
    return render_template("upload_video.html")

if __name__ == "__main__":
    app.run(debug=True)
