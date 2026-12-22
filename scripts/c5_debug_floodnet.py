"""Per-image FloodNet diagnostic: separates model / preprocessing / mapping / codec errors.

Outputs to outputs/c5/debug/<image-stem>/ :
 1_original.png  2_raw_class.png  3_class_distribution.json  4_canonical_mask.png
 5_overlay.png   6_codec_mask.png 7_reconstruction.png        summary.json
No seeds, no colour rules: this only visualises what the ONNX model and the codec really produce.
"""
from pathlib import Path
import argparse, json, sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image, ImageOps
from core.c5_floodnet import FloodNetTerrain, MODEL_DIR, preprocess, PALETTE, LABELS
from core.c5_ai_pipeline import FLOODNET_CLASSES, CANONICAL
from core.c5_codec_v5 import build_v5_packet, rasterize

RAW_PALETTE = np.array([[40,40,40],[200,60,60],[230,140,60],[120,80,200],[170,170,170],[40,120,230],
                        [30,150,60],[240,230,60],[60,220,220],[190,200,90]], np.uint8)


def save_mask(mask, palette, path, size):
    Image.fromarray(palette[mask]).resize(size, Image.Resampling.NEAREST).save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('images', nargs='+', type=Path)
    ap.add_argument('--out', type=Path, default=Path('outputs/c5/debug'))
    ap.add_argument('--confidence', type=float, default=.6)
    ap.add_argument('--budget', type=int, default=1200, choices=[160, 300, 600, 1200])
    a = ap.parse_args()
    model = FloodNetTerrain(MODEL_DIR / 'model.onnx', a.confidence, 2)
    for path in a.images:
        with Image.open(path) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert('RGB'))
        h, w = rgb.shape[:2]; size = (w, h)
        d = a.out / path.stem; d.mkdir(parents=True, exist_ok=True)
        Image.fromarray(rgb).save(d / '1_original.png')
        prob = model.session.run([model.output], {model.name: preprocess(rgb)})[0][0]   # [10,512,768] softmax
        raw = prob.argmax(0).astype(np.uint8); conf = prob.max(0)
        save_mask(raw, RAW_PALETTE, d / '2_raw_class.png', size)
        dist = {FLOODNET_CLASSES[i]: round(float((raw == i).mean()) * 100, 2) for i in range(10)}
        water_p = prob[5]
        info = {'raw_class_pct': dist, 'mean_confidence': round(float(conf.mean()), 3),
                'pct_pixels_p_water_gt_0.2': round(float((water_p > .2).mean()) * 100, 2),
                'max_p_water': round(float(water_p.max()), 4),
                'mapping': {FLOODNET_CLASSES[i]: LABELS[int(CANONICAL[i])] for i in range(10)}}
        (d / '3_class_distribution.json').write_text(json.dumps(info, indent=2, ensure_ascii=False))
        canon = CANONICAL[raw].copy(); canon[conf < a.confidence] = 0
        save_mask(canon, PALETTE, d / '4_canonical_mask.png', size)
        Image.blend(Image.fromarray(rgb), Image.fromarray(PALETTE[canon]).resize(size, Image.Resampling.NEAREST), .55).save(d / '5_overlay.png')
        mask = np.asarray(Image.fromarray(canon).resize((768, round(768 * h / w)) if w >= h else (round(768 * w / h), 768), Image.Resampling.NEAREST))
        packet, q, _ = build_v5_packet(rgb, [], mask, budget=a.budget, timestamp_ms=0)
        dec = rasterize(packet, mask.shape)
        save_mask(dec, PALETTE, d / '6_codec_mask.png', size)
        Image.blend(Image.fromarray(rgb), Image.fromarray(PALETTE[dec]).resize(size, Image.Resampling.NEAREST), .85).save(d / '7_reconstruction.png')
        summary = {**info, 'canonical_pct': {LABELS[i]: round(float((canon == i).mean()) * 100, 2) for i in range(8)},
                   'codec': {k: q.get(k) for k in ('codec_miou', 'pixel_agreement', 'water_iou')},
                   'packet_has': 'grid' if 'g' in packet else 'vector' if 'r' in packet else 'none'}
        (d / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False))
        print(path.name, '->', d, '| water raw %.2f%% canonical %.2f%%' % (dist['water'], summary['canonical_pct']['Water']))


if __name__ == '__main__':
    main()
