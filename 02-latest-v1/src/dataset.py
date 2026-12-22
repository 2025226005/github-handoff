import os
import json
import random
import numpy as np
import cv2
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision import transforms

class DisasterDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.post_dir = os.path.join(root_dir, "post")
        self.pre_dir  = os.path.join(root_dir, "pre")
        self.label_dir = os.path.join(root_dir, "label") 
        self.pairs = self._scan_files()

    def _scan_files(self):
        valid_exts = {".png", ".jpg", ".jpeg", ".tif"}
        posts = [f for f in os.listdir(self.post_dir) if os.path.splitext(f)[1].lower() in valid_exts]
        pres  = [f for f in os.listdir(self.pre_dir) if os.path.splitext(f)[1].lower() in valid_exts]
        labels = [f for f in os.listdir(self.label_dir) if f.endswith('.json')]

        def get_key(filename):
            name = os.path.splitext(filename)[0]
            return name.replace("destroyed_", "").replace("_destroyed", "")

        post_dict = {get_key(f): f for f in posts}
        pre_dict  = {get_key(f): f for f in pres}
        label_dict = {get_key(f): f for f in labels}

        common_keys = sorted(list(set(post_dict.keys()) & set(pre_dict.keys()) & set(label_dict.keys())))
        print(f"✅ Inpainting 전용 {len(common_keys)}쌍의 데이터 매칭 완료 (흑백 1채널)")
        return [(post_dict[k], pre_dict[k], label_dict[k]) for k in common_keys]

    def _create_masks_from_json(self, json_path, width, height):
        mask_house = np.zeros((height, width), dtype=np.float32)
        mask_greenhouse = np.zeros((height, width), dtype=np.float32)
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for shape in data.get('shapes', []):
            pts = np.array(shape['points'], np.int32)
            label = shape['label'].lower()
            if "greenhouse" in label:
                cv2.fillPoly(mask_greenhouse, [pts], 1.0)
            else:
                cv2.fillPoly(mask_house, [pts], 1.0)
        return Image.fromarray(mask_house), Image.fromarray(mask_greenhouse)

    def __len__(self): 
        return len(self.pairs)

    def __getitem__(self, idx):
        MAX_RETRY = 5
        for _ in range(MAX_RETRY):
            try:
                post_name, pre_name, json_name = self.pairs[idx]
                
                # 흑백(L) 모드 로드
                post_img = Image.open(os.path.join(self.post_dir, post_name)).convert("L")
                pre_img  = Image.open(os.path.join(self.pre_dir, pre_name)).convert("L")
                
                w, h = post_img.size
                mask_h_img, mask_g_img = self._create_masks_from_json(os.path.join(self.label_dir, json_name), w, h)

                # Crop & Flip (512x512)
                i, j, h_crop, w_crop = transforms.RandomCrop.get_params(post_img, output_size=(512, 512))
                post_img = TF.crop(post_img, i, j, h_crop, w_crop)
                pre_img  = TF.crop(pre_img, i, j, h_crop, w_crop)
                mask_h_img = TF.crop(mask_h_img, i, j, h_crop, w_crop)
                mask_g_img = TF.crop(mask_g_img, i, j, h_crop, w_crop)
                
                if random.random() > 0.5:
                    post_img = TF.hflip(post_img); pre_img = TF.hflip(pre_img)
                    mask_h_img = TF.hflip(mask_h_img); mask_g_img = TF.hflip(mask_g_img)

                # 텐서 변환 및 정규화 (-1 ~ 1)
                post_tensor = TF.normalize(TF.to_tensor(post_img), [0.5], [0.5])
                pre_tensor  = TF.normalize(TF.to_tensor(pre_img), [0.5], [0.5])
                mask_h_tensor = torch.from_numpy(np.array(mask_h_img)).unsqueeze(0)
                mask_g_tensor = torch.from_numpy(np.array(mask_g_img)).unsqueeze(0)

                return {
                    "post": post_tensor,    # 훈련 코드의 변수명(post)과 완벽 일치시킴
                    "pre": pre_tensor,
                    "mask_h": mask_h_tensor, 
                    "mask_g": mask_g_tensor
                }
            except Exception as e:
                idx = random.randint(0, len(self.pairs)-1)
        raise RuntimeError("Data Load Error after retries")