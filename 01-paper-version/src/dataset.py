import os
import json
import hashlib
import random
import numpy as np
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset
import torch

class DisasterDataset(Dataset):
    def __init__(self, root_dir, transform=None, cache=False):
        self.root_dir = root_dir
        self.transform = transform
        
        self.post_dir = os.path.join(root_dir, "post")
        self.pre_dir  = os.path.join(root_dir, "pre")

        # 캐시 로직
        if cache:
            root_hash = hashlib.md5(os.path.abspath(root_dir).encode("utf-8")).hexdigest()[:8]
            self.cache_file = os.path.join(root_dir, f"dataset_map_{root_hash}.json")
        else:
            self.cache_file = None

        if self.cache_file and os.path.exists(self.cache_file):
            print(f"⚡ 데이터셋 캐시 로드: {self.cache_file}")
            with open(self.cache_file, "r") as f:
                self.pairs = json.load(f)
        else:
            self.pairs = self._scan_files()
            if self.cache_file:
                with open(self.cache_file, "w") as f:
                    json.dump(self.pairs, f)
                print(f"💾 데이터셋 매칭 저장 완료: {len(self.pairs)} 쌍")

    def _scan_files(self):
        print("🐢 파일 목록 스캔 및 정밀 매칭 중...")
        valid_exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
        
        posts = sorted([f for f in os.listdir(self.post_dir) if os.path.splitext(f)[1].lower() in valid_exts])
        pres  = sorted([f for f in os.listdir(self.pre_dir)  if os.path.splitext(f)[1].lower() in valid_exts])

        def get_key(filename):
            name = os.path.splitext(filename)[0]
            name = name.replace("_post_disaster", "").replace("_pre_disaster", "")
            name = name.replace("-post", "").replace("-pre", "")
            name = name.replace("_post", "").replace("_pre", "")
            return name

        post_dict = {get_key(f): f for f in posts}
        pre_dict  = {get_key(f): f for f in pres}

        common_keys = sorted(list(set(post_dict.keys()) & set(pre_dict.keys())))
        
        if len(common_keys) == 0:
            raise RuntimeError("매칭된 이미지가 0개입니다! 폴더 경로와 파일명 규칙을 확인해주세요.")

        return [(post_dict[k], pre_dict[k]) for k in common_keys]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        MAX_RETRY = 10  # 최대 10번까지만 다른 이미지 시도
        
        for _ in range(MAX_RETRY):
            try:
                post_name, pre_name = self.pairs[idx]
                post_path = os.path.join(self.post_dir, post_name)
                pre_path  = os.path.join(self.pre_dir, pre_name)

                # 이미지 로드
                post_img = Image.open(post_path).convert("RGB")
                pre_img  = Image.open(pre_path).convert("RGB")

                # [데이터 검증] 이미지가 너무 작거나 평평한지(단색) 확인
                # PIL 상태에서 빠르게 썸네일로 확인
                stat = np.array(post_img.resize((64, 64)))
                if stat.std() < 1.0:
                    # 불량 데이터 -> 랜덤 인덱스로 교체 후 재시도
                    idx = random.randint(0, len(self.pairs) - 1)
                    continue

                if self.transform:
                    # [Pair Augmentation] 시드 고정
                    seed = torch.randint(0, 2**31, (1,)).item()
                    
                    torch.manual_seed(seed)
                    random.seed(seed)
                    np.random.seed(seed)
                    post_img = self.transform(post_img)
                    
                    torch.manual_seed(seed)
                    random.seed(seed)
                    np.random.seed(seed)
                    pre_img = self.transform(pre_img)

                return {"post": post_img, "pre": pre_img}

            except (UnidentifiedImageError, OSError, Exception) as e:
                # 파일 깨짐 등 에러 발생 시 랜덤 인덱스로 교체 후 재시도
                # print(f"⚠️ Load Error: {self.pairs[idx]} -> Retrying...")
                idx = random.randint(0, len(self.pairs) - 1)
                continue

        # 🔥 10번 다 실패했을 경우 (거의 희박함)
        # 안전장치: 마지막으로 시도한 idx로 강제 진행 (에러가 나더라도 transform 없이 반환 시도하거나 종료)
        # 여기서는 가장 안전하게 그냥 마지막 시도 데이터를 transform 해서 리턴 (위험 감수)
        # 혹은 아예 에러를 띄워서 데이터셋 점검 유도
        raise RuntimeError(f"🚨 10번 연속 데이터 로드 실패! 데이터셋 파일들이 깨져있거나 경로가 잘못되었습니다.")