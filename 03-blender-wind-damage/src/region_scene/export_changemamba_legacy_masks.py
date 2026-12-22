"""Add RGB masks with the filenames expected by the server's xBD loader."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_STORED, ZipFile

from PIL import Image, ImageChops

from export_changemamba_dataset import DATASETS, SPLITS, read_json


def mask_jobs(dataset):
    manifest = read_json(dataset / 'manifest.json')
    for split in SPLITS:
        names = (dataset / f'{split}_set.txt').read_text(encoding='utf-8-sig').splitlines()
        records = [row for row in manifest['pairs'] if row['split'] == split]
        if names != [row['name'] for row in records] or len(names) != manifest['split_counts'][split]:
            raise ValueError(f'Sample list disagrees with the manifest: {split}')
        if len(set(names)) != len(names) or any(not name.startswith('krwind-') or Path(name).name != name for name in names):
            raise ValueError(f'Invalid or duplicate sample names: {split}')
        for record in records:
            for stage, max_label in (('pre', 1), ('post', 4)):
                stem = f"{record['name']}_{stage}_disaster"
                image = dataset / split / 'images' / f'{stem}.png'
                original = dataset / split / 'masks' / f'{stem}_target.png'
                if not image.is_file() or not original.is_file():
                    raise FileNotFoundError(f'Missing image or original mask: {image}, {original}')
                yield original, original.with_name(f'{stem}.png'), tuple(record['resolution']), max_label


def write_legacy_mask(job):
    original, destination, resolution, max_label = job
    with Image.open(original) as source:
        if (source.mode != 'L' or source.size != resolution or
                source.getextrema()[1] > max_label):
            raise ValueError(f'Invalid class mask: {original}')
        rgb = source.convert('RGB')

    if destination.exists():
        with Image.open(destination) as current:
            if current.mode != 'RGB' or current.size != resolution or ImageChops.difference(rgb, current).getbbox():
                raise ValueError(f'Existing legacy mask differs from the class mask: {destination}')
        return destination

    with BytesIO() as png:
        rgb.save(png, format='PNG', compress_level=5)
        encoded = png.getvalue()
    with NamedTemporaryFile(dir=destination.parent, suffix='.partial', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(encoded)
    try:
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def export_masks(dataset, archive):
    jobs = list(mask_jobs(dataset))
    if archive.exists():
        raise FileExistsError(f'Choose a new ZIP path: {archive}')
    archive.parent.mkdir(parents=True, exist_ok=True)
    staging = archive.with_suffix('.zip.partial')
    with ZipFile(staging, 'x', compression=ZIP_STORED) as output:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for count, path in enumerate(pool.map(write_legacy_mask, jobs), 1):
                output.write(path, arcname=path.relative_to(dataset).as_posix())
                if count % 400 == 0:
                    print(f'Packed {count}/{len(jobs)} masks', flush=True)
    staging.rename(archive)
    print(f'Packed {len(jobs)} masks into {archive}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    bundled_dataset = Path(__file__).resolve().parents[2] / 'data' / 'datasets' / 'bl'
    parser.add_argument('--dataset', type=Path, default=bundled_dataset)
    parser.add_argument('--zip', type=Path, default=DATASETS / 'bl_changemamba_masks.zip')
    args = parser.parse_args()
    export_masks(args.dataset.resolve(), args.zip.resolve())


if __name__ == '__main__':
    main()
