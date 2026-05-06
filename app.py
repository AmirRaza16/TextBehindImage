import os
import time
import uuid
import threading
from functools import lru_cache
from io import BytesIO

from flask import Flask, Response, render_template, request, send_file
from rembg import new_session, remove
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
OUTPUT_FOLDER = os.path.join(BASE_DIR, 'static', 'outputs')
FONT_FOLDER = os.path.join(BASE_DIR, 'static', 'fonts')

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}
MAX_FILE_SIZE = 10 * 1024 * 1024
REMBG_MODEL = 'u2net'
SEGMENTATION_MAX_SIDE = 1800
MASK_SMOOTHING_RADIUS = 1.2
MASK_MEDIAN_SIZE = 3
ALPHA_MATTING_FOREGROUND_THRESHOLD = 235
ALPHA_MATTING_BACKGROUND_THRESHOLD = 15
ALPHA_MATTING_ERODE_SIZE = 5

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS



def delayed_cleanup(file_paths, delay=120):
    def cleanup():
        time.sleep(delay)

        for path in file_paths:
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception as e:
                app.logger.error(f'Cleanup failed for {path}: {e}')

    threading.Thread(target=cleanup, daemon=True).start()


def load_font_mapping():

    font_mapping = {}

    if not os.path.exists(FONT_FOLDER):

        app.logger.error(
            f'Font folder not found: {FONT_FOLDER}'
        )

        return font_mapping

    for file in os.listdir(FONT_FOLDER):

        # if file.lower().endswith('.ttf'):
        if file.lower().endswith(('.ttf', '.otf')):

            readable_name = (
                file.replace('.ttf', '')
                    .replace('-', ' ')
                    .replace('_', ' ')
            )

            font_mapping[readable_name] = file

    return dict(sorted(font_mapping.items()))


@lru_cache(maxsize=1)
def get_rembg_session():
    return new_session(REMBG_MODEL)


def load_source_image(source):
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert('RGBA')


def resize_for_segmentation(image):
    max_side = max(image.size)

    if max_side <= SEGMENTATION_MAX_SIDE:
        return image

    scale = SEGMENTATION_MAX_SIDE / max_side

    resized_size = (
        max(1, int(image.width * scale)),
        max(1, int(image.height * scale))
    )

    return image.resize(
        resized_size,
        Image.Resampling.LANCZOS
    )


def build_foreground_cutout(image):
    segmentation_source = resize_for_segmentation(
        image.convert('RGB')
    )

    mask = remove(
        segmentation_source,
        session=get_rembg_session(),
        only_mask=True,
        post_process_mask=True,
        alpha_matting=True,
        alpha_matting_foreground_threshold=ALPHA_MATTING_FOREGROUND_THRESHOLD,
        alpha_matting_background_threshold=ALPHA_MATTING_BACKGROUND_THRESHOLD,
        alpha_matting_erode_size=ALPHA_MATTING_ERODE_SIZE
    ).convert('L')

    if mask.size != image.size:
        mask = mask.resize(
            image.size,
            Image.Resampling.LANCZOS
        )

    mask = mask.filter(
        ImageFilter.MedianFilter(
            size=MASK_MEDIAN_SIZE
        )
    )

    mask = mask.filter(
        ImageFilter.GaussianBlur(
            radius=MASK_SMOOTHING_RADIUS
        )
    )

    foreground = image.copy()
    foreground.putalpha(mask)

    return foreground


def foreground_to_png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format='PNG')
    buffer.seek(0)
    return buffer.read()

@app.route('/preview-cutout', methods=['POST'])
def preview_cutout():

    try:

        if 'image' not in request.files:
            return {'error': 'No image'}, 400

        uploaded_file = request.files['image']

        source_image = load_source_image(
            BytesIO(uploaded_file.read())
        )

        output = foreground_to_png_bytes(
            build_foreground_cutout(source_image)
        )

        return Response(
            output,
            mimetype='image/png'
        )

    except Exception as e:

        app.logger.exception('Preview generation failed')

        return {'error': str(e)}, 500
    
@app.route('/', methods=['GET', 'POST'])
def index():

    # font_mapping = {
    #     'Roboto Bold': 'Roboto-Bold.ttf',
    #     'Roboto Light': 'Roboto-Light.ttf',
    #     'OpenSans Medium': 'OpenSans-Medium.ttf',
    #     'Poppins ExtraBold': 'Poppins-ExtraBold.ttf'
    # }

    font_mapping = load_font_mapping()

    if request.method == 'POST':

        if 'image' not in request.files:
            return 'No image uploaded', 400

        uploaded_file = request.files['image']

        if uploaded_file.filename == '':
            return 'No file selected', 400

        if not allowed_file(uploaded_file.filename):
            return 'Unsupported file format', 400

        try:
            unique_id = uuid.uuid4().hex

            filename = secure_filename(uploaded_file.filename)
            extension = filename.rsplit('.', 1)[1].lower()

            input_filename = f'{unique_id}.{extension}'
            output_filename = f'{unique_id}_final.jpg'
            cutout_filename = f'{unique_id}_cutout.png'

            input_path = os.path.join(app.config['UPLOAD_FOLDER'], input_filename)
            output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
            cutout_path = os.path.join(app.config['OUTPUT_FOLDER'], cutout_filename)

            uploaded_file.save(input_path)

            custom_text = request.form.get('custom_text', 'TEXT')
            # font_name = request.form.get('font_name', 'Roboto-Bold.ttf')
            selected_font = request.form.get('font_name')
            font_name = font_mapping.get(selected_font)
            if not font_name:
                app.logger.warning(f'Invalid font selected: {selected_font}')
                font_name = next(iter(font_mapping.values()),'Roboto-Bold.ttf')

            font_size = int(request.form.get('font_size', 800))
            font_size = max(20, min(font_size, 1200))

            font_color_hex = request.form.get('font_color', '#ffffff')
            font_transparency = int(request.form.get('font_transparency', 235))
            font_transparency = max(0, min(font_transparency, 255))

            rotation_angle = int(request.form.get('text_rotation_angle', 0))
            horizontal_offset_percent = int(request.form.get('horizontal_offset', 0))
            vertical_offset_percent = int(request.form.get('vertical_offset', 0))

            font_color = tuple(
                int(font_color_hex.lstrip('#')[i:i+2], 16)
                for i in (0, 2, 4)
            )

            # font_path = os.path.join(FONT_FOLDER, font_name)
            font_path = os.path.abspath(os.path.join(FONT_FOLDER, font_name))

            print("Resolved font path:", font_path)
            print("Font exists:", os.path.exists(font_path))

            original_image = load_source_image(input_path)
            foreground = build_foreground_cutout(original_image)

            with open(cutout_path, 'wb') as f:
                f.write(
                    foreground_to_png_bytes(
                        foreground
                    )
                )

            background = original_image.copy()

            text_layer = Image.new(
                'RGBA',
                original_image.size,
                (255, 255, 255, 0)
            )

            draw = ImageDraw.Draw(text_layer)

            # font = ImageFont.truetype(font_path, font_size)
            try:
                font = ImageFont.truetype(font_path, font_size)

            except Exception:

                fallback_font = os.path.join(
                    FONT_FOLDER,
                    'Roboto-Bold.ttf'
                )

                app.logger.warning(
                    f'Failed loading font: {font_path}'
                )

                font = ImageFont.truetype(
                    fallback_font,
                    font_size
                )

            bbox = draw.textbbox((0, 0), custom_text, font=font)

            text_width = bbox[2] - bbox[0]
            text_height = bbox[3] - bbox[1]

            horizontal_offset = int(
                original_image.width * horizontal_offset_percent / 100
            )

            vertical_offset = int(
                original_image.height * vertical_offset_percent / 100
            )

            text_position = (
                ((original_image.width - text_width) // 2) + horizontal_offset,
                ((original_image.height - text_height) // 2) + vertical_offset
            )

            text_color = (*font_color, font_transparency)

            draw.text(
                text_position,
                custom_text,
                font=font,
                fill=text_color
            )

            rotated_text = text_layer.rotate(rotation_angle, expand=False)

            composed = Image.alpha_composite(background, rotated_text)
            final_image = Image.alpha_composite(composed, foreground)

            final_image.convert('RGB').save(output_path, quality=95)

            delayed_cleanup([
                input_path,
                output_path,
                cutout_path
            ])

            return send_file(
                output_path,
                mimetype='image/jpeg',
                as_attachment=True,
                download_name='processed-image.jpg'
            )

        except Exception as e:
            app.logger.exception('Image processing failed')
            return f'Processing failed: {str(e)}', 500

    return render_template(
        'index.html',
        font_mapping=font_mapping
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
