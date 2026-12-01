import re
import shutil
from pathlib import Path


class ImageSampler:
    def __init__(self, src_root, dst_root, step=10):
        self.src_root = Path(src_root)
        self.dst_root = Path(dst_root)
        self.step = step
        self.subfolders = ["ir", "vi"]
        self.valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    def natural_key(self, path):
        """让 1, 2, 10 按数字顺序排序，而不是 1,10,2"""
        return [
            int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', path.stem)
        ]

    def get_images(self, folder):
        images = [
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in self.valid_exts
        ]
        images.sort(key=self.natural_key)
        return images

    def sample_and_copy(self, subfolder_name):
        src_folder = self.src_root / subfolder_name
        dst_folder = self.dst_root / subfolder_name
        dst_folder.mkdir(parents=True, exist_ok=True)

        if not src_folder.exists():
            print(f"[跳过] 源文件夹不存在: {src_folder}")
            return

        images = self.get_images(src_folder)
        selected_images = images[::self.step]

        for img_path in selected_images:
            dst_path = dst_folder / img_path.name
            shutil.copy2(img_path, dst_path)

        print(f"[完成] {subfolder_name}: 共 {len(images)} 张，已复制 {len(selected_images)} 张到 {dst_folder}")

    def run(self):
        for subfolder in self.subfolders:
            self.sample_and_copy(subfolder)


if __name__ == "__main__":
    # 改成你的源文件夹和目标文件夹路径
    src_root = r"test_img/LLVIP"
    dst_root = r"test_img/LLVIP_mini"

    sampler = ImageSampler(src_root, dst_root, step=10)
    sampler.run()