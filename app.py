import os
import time
import threading
from flask import Flask, render_template, request, send_from_directory
from rembg import remove
from PIL import Image, ImageDraw, ImageFont, ImageOps

app = Flask(__name__)

# Paths for uploaded and processed files
UPLOAD_FOLDER = 'static/uploads'
OUTPUT_FOLDER = 'static/outputs'
FONT_FOLDER = 'static/fonts'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['OUTPUT_FOLDER'] = OUTPUT_FOLDER

# Ensure necessary directories exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def delayed_cleanup(file_paths, delay=60):
    """Delete files after a specified delay."""
    def cleanup():
        time.sleep(delay)
        for path in file_paths:
            if os.path.exists(path):
                os.remove(path)
    threading.Thread(target=cleanup).start()

@app.route('/', methods=['GET', 'POST'])
def index():
    font_mapping = {
        "Roboto Bold": "Roboto-Bold.ttf",
        "Roboto Light": "Roboto-Light.ttf",
        "OpenSans Medium": "OpenSans-Medium.ttf",
        "Poppins ExtraBold": "Poppins-ExtraBold.ttf"
    }

    if request.method == 'POST':
        uploaded_file = request.files['image']
        custom_text = request.form.get('custom_text', 'TEXT')
        font_name = request.form.get('font_name', 'Roboto-Bold.ttf')
        font_size = int(request.form.get('font_size', 800))
        font_color_hex = request.form.get('font_color', '#ffffff')
        font_color = tuple(int(font_color_hex.lstrip('#')[i:i+2], 16) for i in (0, 2, 4))
        font_transparency = int(request.form.get('font_transparency', 235))
        text_rotation_angle = int(request.form.get('text_rotation_angle', 0))
        horizontal_offset_percentage = int(request.form.get('horizontal_offset', 0))
        vertical_offset_percentage = int(request.form.get('vertical_offset', 0))

        if uploaded_file.filename == '':
            return "No file selected", 400

        input_path = os.path.join(app.config['UPLOAD_FOLDER'], uploaded_file.filename)
        uploaded_file.save(input_path)

        output_main_path = os.path.join(app.config['OUTPUT_FOLDER'], "main_image.png")
        output_background_path = os.path.join(app.config['OUTPUT_FOLDER'], "background_image.png")
        output_final_path = os.path.join(app.config['OUTPUT_FOLDER'], "final_image.jpg")

        font_path = os.path.join(FONT_FOLDER, font_name)

        try:
            with open(input_path, "rb") as input_file:
                input_image = input_file.read()
                main_image_data = remove(input_image)

            with open(output_main_path, "wb") as output_file:
                output_file.write(main_image_data)

            original_image = ImageOps.exif_transpose(Image.open(input_path)).convert("RGBA")
            main_image = ImageOps.exif_transpose(Image.open(output_main_path)).convert("RGBA")

            if main_image.size != original_image.size:
                main_image = main_image.resize(original_image.size, Image.Resampling.LANCZOS)

            def refine_foreground(image, threshold=200):
                alpha = image.getchannel("A")
                refined_alpha = alpha.point(lambda p: 255 if p > threshold else 0, mode="L")
                image.putalpha(refined_alpha)
                return image

            main_image = refine_foreground(main_image)

            background_layer = Image.new("RGBA", original_image.size, (255, 255, 255, 255))
            for x in range(original_image.width):
                for y in range(original_image.height):
                    pixel_main = main_image.getpixel((x, y))
                    if pixel_main[3] == 0:
                        background_layer.putpixel((x, y), original_image.getpixel((x, y)))

            background_layer.save(output_background_path)

            text_layer = Image.new("RGBA", background_layer.size, (255, 255, 255, 0))
            draw = ImageDraw.Draw(text_layer)

            font = ImageFont.truetype(font_path, font_size)
            text_bbox = draw.textbbox((0, 0), custom_text, font=font)
            text_width = text_bbox[2] - text_bbox[0]
            text_height = text_bbox[3] - text_bbox[1]

            horizontal_offset = int(background_layer.width * horizontal_offset_percentage / 100)
            vertical_offset = int(background_layer.height * vertical_offset_percentage / 100)

            text_position = (
                ((background_layer.width - text_width) // 2) + horizontal_offset,
                ((background_layer.height - text_height) // 2) + vertical_offset
            )

            text_color_with_alpha = (*font_color, font_transparency)
            draw.text(text_position, custom_text, font=font, fill=text_color_with_alpha)

            rotated_text_layer = text_layer.rotate(text_rotation_angle, expand=True)
            rotated_text_position = (
                (background_layer.width - rotated_text_layer.width) // 2,
                (background_layer.height - rotated_text_layer.height) // 2,
            )

            centered_text_layer = Image.new("RGBA", background_layer.size, (255, 255, 255, 0))
            centered_text_layer.paste(rotated_text_layer, rotated_text_position, rotated_text_layer)

            background_with_text = Image.alpha_composite(background_layer, centered_text_layer)
            final_image = Image.alpha_composite(background_with_text, main_image)

            final_image_rgb = final_image.convert("RGB")
            final_image_rgb.save(output_final_path)

            delayed_cleanup([output_main_path, output_background_path])

            return send_from_directory(app.config['OUTPUT_FOLDER'], "final_image.jpg", as_attachment=True)

        except Exception as e:
            return f"Error processing image: {e}", 500

    return render_template('index.html', font_mapping=font_mapping)

if __name__ == '__main__':
    app.run(debug=True)
