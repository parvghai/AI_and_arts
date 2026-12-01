"""Deterministic vector-drawn vinyl icon; no changes to the studio UI."""
from pathlib import Path
from PIL import Image, ImageDraw

image = Image.new('RGBA', (256, 256), (0, 0, 0, 0))
draw = ImageDraw.Draw(image)
draw.ellipse((4, 4, 252, 252), fill='#191817', outline='#AAA197', width=4)
for radius in (110, 97, 84, 71, 58):
    draw.ellipse((128-radius, 128-radius, 128+radius, 128+radius), outline='#393531', width=2)
draw.ellipse((89, 89, 167, 167), fill='#F0EAE0')
draw.ellipse((120, 120, 136, 136), fill='#191817')
image.save(Path(__file__).with_name('vinyl.ico'), sizes=[(16,16),(24,24),(32,32),(48,48),(64,64),(128,128),(256,256)])
