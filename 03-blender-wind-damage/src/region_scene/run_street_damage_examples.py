"""Create and render binary street damage examples from the saved Elcity model."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageChops, ImageDraw, ImageFont

from runtime import ROOT, SOURCE
from make_map3d import find_blender


def threshold_mask(path):
    with Image.open(path) as raw:
        return raw.convert('L').point(lambda pixel: 255 if pixel >= 128 else 0)


def make_comparison(out):
    report = json.loads((out / 'street_damage_states.json').read_text(encoding='utf-8'))
    groups = dict(traffic_signal='신호등', streetlight='가로등', vehicle='자동차')
    for role, title in groups.items():
        examples = [row for row in report['examples'] if row['role'] == role]
        make_sheet(out, role, title, examples)


def make_sheet(out, role, group_title, examples):
    cell, pad, title, top = 440, 18, 34, 45
    sheet = Image.new('RGB', (3 * cell + 4 * pad, top + len(examples) * (cell + title + pad) + pad), '#19232e')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/malgun.ttf', 20)
    for i, text in enumerate(('0  피해 없음', '1  피해 있음', '피해 객체 마스크')):
        draw.text((pad + i * (cell + pad), 11), text, font=font, fill='white')
    for row, example in enumerate(examples):
        kind = example['case']
        y = top + row * (cell + title + pad)
        draw.text((pad, y), f'{group_title} · {example["label"]}', font=font, fill='#dce8f3')
        before = Image.open(out / f'{kind}_before.png').convert('RGB')
        after = Image.open(out / f'{kind}_after.png').convert('RGB')
        raw_path = out / f'{kind}_mask_raw.png'
        mask = threshold_mask(raw_path)
        if before.size != after.size or before.size != mask.size or before.size != (1024, 1024):
            raise RuntimeError(f'Misaligned example images: {kind}')
        if mask.getextrema() != (0, 255) or not ImageChops.difference(before, after).getbbox():
            raise RuntimeError(f'Example damage is not visible: {kind}')
        mask.save(out / f'{kind}_damage_mask.png')
        raw_path.unlink()
        for i, panel in enumerate((before, after, mask)):
            resampling = Image.Resampling.NEAREST if panel.mode == 'L' else Image.Resampling.LANCZOS
            sheet.paste(panel.resize((cell, cell), resampling).convert('RGB'),
                        (pad + i * (cell + pad), y + title))
    sheet.save(out / f'{role}_comparison.png')


def main():
    default_root = ROOT / 'outputs/coordinate_damage'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=default_root / 'elcity_aerial_roads/model.blend')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    model = args.input.resolve(strict=True)
    out = (args.output or default_root / f'elcity_street_damage_examples_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    out.mkdir(parents=True, exist_ok=False)
    script = SOURCE / 'street_scene' / 'street_damage_examples_blender.py'
    with (out / 'blender.log').open('w', encoding='utf-8') as log:
        result = subprocess.run([find_blender(), '--background', str(model), '-t', '8',
                                 '--python-exit-code', '1', '--python', str(script), '--', str(out)],
                                stdout=log, stderr=subprocess.STDOUT)
    if result.returncode != 0:
        raise RuntimeError(f'Blender generation failed. See {out / "blender.log"}')
    make_comparison(out)
    print(f'저장 폴더: {out}')
    for role in ('traffic_signal', 'streetlight', 'vehicle'):
        print(f'비교 이미지: {out / (role + "_comparison.png")}')
    print(f'Blender 파일: {out / "model.blend"}')


if __name__ == '__main__':
    main()
