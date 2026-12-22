"""Run ChangeMamba training with the krwind raster-mask filenames and label IDs."""

import argparse
from pathlib import Path
import sys

from changedetection.datasets import builder
from changedetection.datasets.damage_assessment import DamageAssessmentDataset


def wind_paths(dataset_path, name):
    root = Path(dataset_path)
    return (
        root / 'images' / f'{name}_pre_disaster.png',
        root / 'images' / f'{name}_post_disaster.png',
        root / 'masks' / f'{name}_pre_disaster_target.png',
        root / 'masks' / f'{name}_post_disaster_target.png',
    )


class WindDamageDataset(DamageAssessmentDataset):
    def __getitem__(self, index):
        name = self.data_list[index]
        if not name.startswith('krwind-'):
            return super().__getitem__(index)
        before_path, after_path, location_path, damage_path = wind_paths(self.dataset_path, name)
        before = self.loader(str(before_path))
        after = self.loader(str(after_path))
        location = self.loader(str(location_path))
        damage = self.loader(str(damage_path))
        if location.ndim == 3:
            location = location[:, :, 0]
        if damage.ndim == 3:
            damage = damage[:, :, 0]
        return (*self._transform(before, after, location, damage), name)


def check_split(data_dir, list_path):
    names = [line.strip() for line in Path(list_path).read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    if not names:
        raise ValueError(f'No samples in {list_path}')
    missing = []
    for name in names:
        if name.startswith('krwind-'):
            missing.extend(path for path in wind_paths(data_dir, name) if not path.is_file())
    if missing:
        examples = ', '.join(str(path) for path in missing[:3])
        raise FileNotFoundError(f'{len(missing)} files from {list_path} are missing. First paths: {examples}')
    print(f'Checked {len(names)} entries in {list_path}', flush=True)


def main():
    preflight = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    preflight.add_argument('--check-data', action='store_true')
    preflight.add_argument('--train_dataset_path')
    preflight.add_argument('--train_data_list_path')
    preflight.add_argument('--test_dataset_path')
    preflight.add_argument('--test_data_list_path')
    preflight.add_argument('--encoder_pretrained_path')
    args, _ = preflight.parse_known_args()
    if '-h' not in sys.argv and '--help' not in sys.argv:
        try:
            checked = False
            for data, names in ((args.train_dataset_path, args.train_data_list_path),
                                (args.test_dataset_path, args.test_data_list_path)):
                if bool(data) != bool(names):
                    raise ValueError('A split requires both its dataset directory and its sample list')
                if data:
                    check_split(data, names)
                    checked = True
            if args.encoder_pretrained_path and not Path(args.encoder_pretrained_path).is_file():
                raise FileNotFoundError(f'Encoder checkpoint not found: {args.encoder_pretrained_path}')
            if args.check_data:
                if not checked:
                    raise ValueError('--check-data requires at least one split')
                return
        except (OSError, ValueError) as exc:
            preflight.error(str(exc))

    from changedetection.script.train_MambaBDA import main as train
    builder.DamageAssessmentDataset = WindDamageDataset
    train()


if __name__ == '__main__':
    main()
