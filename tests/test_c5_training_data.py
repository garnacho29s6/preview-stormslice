import numpy as np
import pytest
from PIL import Image
from training.c5_floodnet_train import discover, read_mask, assert_disjoint, report

def test_dataset_layout_and_label_validation(tmp_path):
    parts=[]
    for i,split in enumerate(('train','val','test')):
        root=tmp_path/split
        imgs=root/'org-img'; masks=root/'label-img-dec'
        imgs.mkdir(parents=True); masks.mkdir()
        Image.fromarray(np.zeros((8,10,3),np.uint8)).save(imgs/f'{i}.jpg')
        Image.fromarray(np.full((8,10),i,np.uint8)).save(masks/f'{i}_lab.png')
        p=discover(tmp_path,split); parts.append(p)
        assert len(p)==1 and read_mask(p[0][1]).shape==(8,10)
    assert_disjoint(parts)
    with pytest.raises(ValueError): assert_disjoint([parts[0],parts[0]])
    bad=tmp_path/'rgb.png'; Image.fromarray(np.zeros((8,10,3),np.uint8)).save(bad)
    with pytest.raises(ValueError): read_mask(bad)

def test_iou_metrics():
    cm=np.zeros((10,10),np.int64); cm[1,1]=5; cm[1,2]=5; cm[2,2]=5
    r=report(cm); assert r['miou']==.5 and r['per_class_iou']['background'] is None
