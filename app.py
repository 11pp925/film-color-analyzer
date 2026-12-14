import io
import csv
from google import genai
from collections import Counter

import numpy as np
import streamlit as st
from PIL import Image, ImageOps, ImageDraw, ImageFont


st.set_page_config(
    page_title="Film Color Analyzer",
    page_icon="🎬",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #101216;
    color: #F2F0EB;
}

[data-testid="stSidebar"] {
    background-color: #191C22;
}

[data-testid="stSidebar"] * {
    color: #E5E5E5;
}

.block-container {
    max-width: 1200px;
    padding-top: 6rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #F2F0EB !important;
    font-weight: 600;
    letter-spacing: -0.5px;
}

[data-testid="stMarkdownContainer"] p {
    color: #D0D0D0;
}

[data-testid="stFileUploaderDropzone"] {
    background-color: #191C22;
    border: 1px dashed #716653;
    border-radius: 14px;
}

.stButton button, .stDownloadButton button {
    background-color: #242830;
    color: #DCC5A0;
    border: 1px solid #716653;
    border-radius: 8px;
}

.stButton button:hover,
.stDownloadButton button:hover {
    background-color: #39352E;
    color: #FFFFFF;
    border-color: #DCC5A0;
}

[data-testid="stImage"] img {
    border-radius: 12px;
}

.hero-label {
    color: #DCC5A0;
    font-size: 12px;
    letter-spacing: 4px;
    font-weight: 600;
}

.hero-title {
    color: #F2F0EB;
    font-size: 48px;
    font-weight: 700;
    letter-spacing: -2px;
    line-height: 1.2;
    margin-top: 14px;
}

.hero-subtitle {
    color: #A5A7AD;
    font-size: 16px;
    line-height: 1.8;
    margin-top: 15px;
    margin-bottom: 28px;
}
</style>

<div class="hero-label">
    CINEMA / COLOR / VISUAL ANALYSIS
</div>

<div class="hero-title">
    Every frame<br>tells a story.
</div>

<div class="hero-subtitle">
    Explore the visual language of cinema through color.<br>
    Upload a film still to discover its palette,
    color distribution and visual atmosphere.
</div>
""", unsafe_allow_html=True)

st.divider()


with st.sidebar:
    st.header('Settings')
    n_colors = st.slider('Number of dominant colors', 3, 8, 5)
    st.info('Colors are estimated from sampled pixels. The result describes the image, not the director’s intent.')

uploaded = st.file_uploader('Upload a film screenshot (JPG or PNG)', type=['jpg', 'jpeg', 'png'])


def rgb_hex(rgb):
    return '#%02X%02X%02X' % tuple(int(v) for v in rgb)


def make_palette(colors):
    w, sw, h = 1000, 1000 // len(colors), 230
    canvas = Image.new('RGB', (w, h), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (rgb, pct) in enumerate(colors):
        left = i * w // len(colors)
        right = (i + 1) * w // len(colors)
        draw.rectangle([left, 0, right, 165], fill=tuple(rgb))
        draw.text((left + 10, 180), rgb_hex(rgb), fill='black')
        draw.text((left + 10, 203), f'{pct:.1f}%', fill='black')
    output = io.BytesIO()
    canvas.save(output, format='PNG')
    return output.getvalue()


if uploaded is not None:
    try:
        source = Image.open(uploaded)
        image = ImageOps.exif_transpose(source).convert('RGB')
        image.thumbnail((1600, 1600))
        st.subheader('Uploaded image')
        st.image(image, use_container_width=True)

        sample = image.copy()
        sample.thumbnail((350, 350))
        # Median-cut quantization: fast, deterministic, and does not need an API.
        quantized = sample.quantize(colors=n_colors, method=Image.Quantize.MEDIANCUT)
        palette = quantized.getpalette()
        counts = Counter(quantized.getdata())
        total = sum(counts.values())
        colors = []
        for idx, count in counts.most_common(n_colors):
            rgb = tuple(palette[idx * 3:idx * 3 + 3])
            colors.append((rgb, count * 100 / total))

        st.subheader('Dominant color palette')
        cols = st.columns(len(colors))
        for col, (rgb, pct) in zip(cols, colors):
            with col:
                hex_value = rgb_hex(rgb)
                st.markdown(f'<div style="height:90px;background:{hex_value};border-radius:9px;border:1px solid #aaa"></div>', unsafe_allow_html=True)
                st.markdown(f'**{hex_value}**')
                st.caption(f'{pct:.1f}%')

   
        st.subheader('Color distribution')

        segments = ''.join(
            f'<div title="{rgb_hex(rgb)}: {pct:.1f}%" '
            f'style="width:{pct}%;background:{rgb_hex(rgb)};'
            f'height:48px;"></div>'
            for rgb, pct in colors
        )

        st.markdown(
            f'<div style="display:flex;width:100%;'
            f'border-radius:10px;overflow:hidden;'
            f'margin-bottom:25px;">{segments}</div>',
            unsafe_allow_html=True
        )

        for rgb, pct in colors:
            hex_value = rgb_hex(rgb)
            st.markdown(
                f'<div style="display:flex;align-items:center;'
                f'gap:12px;margin-bottom:12px;">'
                f'<span style="width:85px;font-size:13px;">'
                f'{hex_value}</span>'
                f'<div style="flex:1;background:#252830;'
                f'border-radius:5px;overflow:hidden;">'
                f'<div style="width:{pct}%;height:22px;'
                f'background:{hex_value};"></div></div>'
                f'<span style="width:55px;text-align:right;">'
                f'{pct:.1f}%</span></div>',
                unsafe_allow_html=True
            )


        pixels = np.asarray(sample, dtype=np.float32).reshape(-1, 3)
        avg = pixels.mean(axis=0)
        mean_brightness = float((0.2126 * pixels[:, 0] + 0.7152 * pixels[:, 1] + 0.0722 * pixels[:, 2]).mean())
        # Warm/cool is only a simple RGB heuristic, not a scientific mood classification.
        warm_score = float(np.mean(pixels[:, 0] - pixels[:, 2]))
        if warm_score > 12:
            temperature = 'Warmer (more red than blue overall)'
        elif warm_score < -12:
            temperature = 'Cooler (more blue than red overall)'
        else:
            temperature = 'Relatively balanced red/blue'
        brightness = 'Bright' if mean_brightness >= 170 else ('Dark' if mean_brightness < 85 else 'Medium brightness')

        st.subheader('Visual Analysis')

        hsv_image = np.asarray(
            sample.convert('HSV'),
            dtype=np.float32
        )

        saturation = float(
            hsv_image[:, :, 1].mean() / 255 * 100
        )

        luminance = (
            0.2126 * pixels[:, 0]
            + 0.7152 * pixels[:, 1]
            + 0.0722 * pixels[:, 2]
        )

        contrast = float(
            np.std(luminance) / 127.5 * 100
        )

        brightness_pct = mean_brightness / 255 * 100

        tone_label = (
            'Warm' if warm_score > 12
            else 'Cool' if warm_score < -12
            else 'Neutral'
        )

        saturation_label = (
            'Muted' if saturation < 30
            else 'Moderate' if saturation < 60
            else 'Vivid'
        )

        contrast_label = (
            'Soft' if contrast < 25
            else 'Medium' if contrast < 50
            else 'Strong'
        )

        metrics = [
            ('Color Temperature', tone_label,
             'Red / blue tendency'),
            ('Brightness', f'{brightness_pct:.0f}%',
             brightness),
            ('Saturation', f'{saturation:.0f}%',
             saturation_label),
            ('Contrast', f'{contrast:.0f}%',
             contrast_label)
        ]

        for start in range(0, 4, 2):
            metric_cols = st.columns(2)

            for col, (label, value, desc) in zip(
                metric_cols, metrics[start:start + 2]
            ):
                with col:
                    st.markdown(
                        f'''
                        <div style="
                            background:#191C22;
                            border:1px solid #343840;
                            border-radius:12px;
                            padding:22px;
                            margin-bottom:12px;">
                            <div style="
                                color:#A5A7AD;
                                font-size:13px;">
                                {label}
                            </div>
                            <div style="
                                color:#DCC5A0;
                                font-size:32px;
                                font-weight:600;
                                margin:8px 0;">
                                {value}
                            </div>
                            <div style="
                                color:#A5A7AD;
                                font-size:13px;">
                                {desc}
                            </div>
                        </div>
                        ''',
                        unsafe_allow_html=True
                    )

        st.caption(
            'These metrics are simplified estimates '
            'based on sampled pixels. Cinematic meaning '
            'depends on narrative and context.'
        )


        st.divider()
        st.subheader('✦ AI Color Interpretation')

        st.caption(
            'Explore cinematic aesthetics, emotional '
            'atmosphere and creative color choices with Gemini AI.'
        )

        palette_text = ', '.join(
            f'{rgb_hex(rgb)} ({pct:.1f}%)'
            for rgb, pct in colors
        )

        prompt = f"""
        You are a professional film colorist and cinematography analyst.

        Analyze the following color data from an image.

        Dominant colors: {palette_text}
        Color temperature: {tone_label}
        Brightness: {brightness_pct:.1f}%
        Saturation: {saturation:.1f}%
        Contrast: {contrast:.1f}%

        Provide a concise cinematic color interpretation
        in English using these four sections:

        ### 01 / Color Harmony
        Explain the relationship between the dominant colors.

        ### 02 / Emotional Atmosphere
        Describe possible moods suggested by the colors.

        ### 03 / Cinematic Style
        Discuss the potential visual aesthetic.

        ### 04 / Creative Suggestions
        Suggest practical color grading techniques.

        Write 2-3 sentences per section.
        Use accessible and professional language.
        Do not invent the film's plot, subjects,
        or director's intentions.
        Base your interpretation only on the provided data.
        """

        if st.button(
            '✦ Generate AI Interpretation',
            type='primary',
            use_container_width=True
        ):
            try:
                with st.spinner(
                    'Analyzing cinematic colors...'
                ):
                    client = genai.Client(
                        api_key=st.secrets['GEMINI_API_KEY']
                    )
                    available_models = [
                        m.name for m in client.models.list()
                        if 'generateContent' in (m.supported_actions or [])
                    ]

                    st.write("Available models:", available_models)
                    response = client.models.generate_content(
                        model='gemini-2.5-flash',
                        contents=prompt
                    )

                    st.markdown(response.text)

                    st.download_button(
                        'Download AI Interpretation',
                        data=response.text,
                        file_name='ai_color_analysis.txt',
                        mime='text/plain'
                    )

            except Exception as e:
                st.error("AI analysis failed.")
                st.write("Error type:", type(e).__name__)
                st.write("Error code:", getattr(e, "code", "Unknown"))
                st.write("Error status:", getattr(e, "status", "Unknown"))

        png = make_palette(colors)
        st.download_button('⬇️ Download palette PNG', png, file_name='film_color_palette.png', mime='image/png')
        csv_buffer = io.StringIO()
        writer = csv.writer(csv_buffer)
        writer.writerow(['HEX', 'R', 'G', 'B', 'Percent'])
        for rgb, pct in colors:
            writer.writerow([rgb_hex(rgb), *rgb, f'{pct:.2f}'])
        st.download_button('⬇️ Download color data CSV', csv_buffer.getvalue(), file_name='film_colors.csv', mime='text/csv')
    except Exception as exc:
        st.error(f'Unable to analyze this image: {exc}')
else:
    st.info('Upload an image above to begin the analysis.')

st.divider()
st.caption('Built with Python, Streamlit, Pillow, NumPy and Google Gemini AI.')
