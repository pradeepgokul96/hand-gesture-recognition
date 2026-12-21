import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from common.data import COLUMNS

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("draw_boxes", ROOT / "scripts" / "draw_boxes.py")
draw_boxes_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(draw_boxes_module)
draw_boxes = draw_boxes_module.draw_boxes
find_image = draw_boxes_module.find_image
main = draw_boxes_module.main


def test_draw_boxes_marks_edge_and_leaves_input():
    img = np.zeros((100, 100, 3), np.uint8)
    boxes = pd.DataFrame([["i", "call", "u", 10, 10, 20, 20]], columns=COLUMNS)
    out = draw_boxes(img, boxes)
    assert tuple(out[30, 20]) == (0, 255, 0)  # bottom edge, y = 10 + 20
    assert tuple(out[60, 60]) == (0, 0, 0)
    assert img.sum() == 0


def test_find_image(tmp_path):
    (tmp_path / "call").mkdir()
    cv2.imwrite(str(tmp_path / "call" / "abc.jpg"), np.zeros((4, 4, 3), np.uint8))
    assert find_image(tmp_path, "abc").name == "abc.jpg"
    with pytest.raises(FileNotFoundError, match="missing"):
        find_image(tmp_path, "missing")


def test_main_uses_each_images_own_size(tmp_path):
    imgs = tmp_path / "imgs"
    imgs.mkdir()
    cv2.imwrite(str(imgs / "small.png"), np.zeros((100, 100, 3), np.uint8))
    cv2.imwrite(str(imgs / "big.png"), np.zeros((200, 400, 3), np.uint8))  # h=200, w=400
    csv = tmp_path / "a.csv"
    csv.write_text(
        "image_id,sign,x,y,w,h,user_id\nsmall,call,0.5,0.5,0.25,0.25,u1\nbig,fist,0.5,0.5,0.25,0.25,u2\n"
    )
    out_dir = tmp_path / "out"
    args = ["--annotations", str(csv), "--images", str(imgs), "--out", str(out_dir), "--n", "10"]
    assert main(args) == 0
    assert sorted(p.stem for p in out_dir.glob("*.jpg")) == ["big", "small"]
    big = cv2.imread(str(out_dir / "big.jpg"))
    assert big[150, 250][1] > 200  # bottom edge at y = 0.75*200, x = 250 inside 200..300
    assert big[75, 60][1] < 50  # bottom edge if converted with the small image's 100x100 size
